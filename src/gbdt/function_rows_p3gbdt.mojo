# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane M-GBDT (pass 3 wave 1, 2026-12-06; core/function_route.mojo THE ROUTE ROWS): the
entry table `mojolearn.gbdt.autorate.v1` (gbdt/gbdt_autorate_entry.mojo), which answers the public function
`ensemble.catboost_auto_learning_rate`. The entry is host code with no kernel: the same entry on every column and
mode, so the row has no `comptime if` on the column and no companion (the form of core/function_rows_formats.mojo).
The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING LINES of
~/mojolearn-evidence/briefs-20261206/p3-m-gbdt-RESULT.md). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from gbdt.gbdt_autorate_entry import gbdt_autorate_entry_v1, GBDT_AUTORATE_ABI, GBDT_AUTORATE_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_P3GBDT_ROUTE_TABLES = "mojolearn.gbdt.autorate.v1"


def fn_p3gbdt_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == GBDT_AUTORATE_ABI


def fn_p3gbdt_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.gbdt.autorate.v1` on this library's column (once per function per process, at its
    plan)."""
    if table != GBDT_AUTORATE_ABI:
        raise Error("RuntimeError: mojolearn core: no gbdt autorate row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(gbdt_autorate_entry_v1, entry_ref_word(m, v, GBDT_AUTORATE_OPERATION_COUNT)))
