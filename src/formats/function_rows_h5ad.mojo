# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane hdf5 (2026-12-07; core/function_route.mojo THE ROUTE ROWS): one table.

  mojolearn.h5ad.functions.v1   core/h5ad_entry.mojo: read_h5ad, an AnnData .h5ad file's elements read in core
                                (core/h5ad_read.mojo over core/hdf5_*.mojo). File work only: the same entry on every
                                column and mode, no companion.

The wiring lane adds the dispatch lines to core/function_route.mojo `_rows_route` (WIRING of
~/mojolearn-evidence/briefs-20261207/hdf5-RESULT.md). No state; once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from formats.h5ad_entry import h5ad_fn_entry_v1, H5AD_FN_ABI, H5AD_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_H5AD_ROUTE_TABLES = "mojolearn.h5ad.functions.v1"


def fn_h5ad_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == H5AD_FN_ABI


def fn_h5ad_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == H5AD_FN_ABI:
        return FunctionRoute(EntryRef(h5ad_fn_entry_v1, entry_ref_word(m, v, H5AD_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no h5ad row for table '" + table + "'")
