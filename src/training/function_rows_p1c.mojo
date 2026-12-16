# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P1c CROSS-VENDOR (pass 3 wave 2, 2026-12-07; core/function_route.mojo THE ROUTE
ROWS): the entry table `mojolearn.cross_vendor.functions.v1` (core/cross_vendor_fn_entry.mojo), which answers the
public functions `cross_vendor.ordered_fold`, `cross_vendor.fold_pair` and `cross_vendor.state_hash`. ONE entry on every
column and mode: the entry chooses the column's fold body itself (`comptime if MEMBER_ROUTE_COLUMN_HOST`), so the row
has no companion (the form of core/function_rows_p3gbdt.mojo). The wiring lane adds the two dispatch lines to
core/function_route.mojo `_rows_route` (WIRING of ~/mojolearn-evidence/briefs-20261207/p1c-RESULT.md). No state (a
plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from training.cross_vendor_fn_entry import cross_vendor_fn_entry_v1, CV_FN_ABI, CV_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_P1C_ROUTE_TABLES = "mojolearn.cross_vendor.functions.v1"


def fn_p1c_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == CV_FN_ABI


def fn_p1c_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.cross_vendor.functions.v1` on this library's column (once per function per process, at
    its plan)."""
    if table != CV_FN_ABI:
        raise Error("RuntimeError: mojolearn core: no cross_vendor function row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(cross_vendor_fn_entry_v1, entry_ref_word(m, v, CV_FN_OPERATION_COUNT)))
