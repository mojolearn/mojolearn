# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane FORMATS (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.import.formats.v1` (core/import_formats_entry.mojo), which answers the public function
`supported_formats` (the manifest of what Mojolearn imports). The entry is host code with no kernel: the same entry
on every column and mode, so the row has no `comptime if` on the column and no companion. The wiring lane adds the
two dispatch lines to core/function_route.mojo `_rows_route` (SHARED NEEDS of ~/mojolearn-evidence/briefs-20261205/
p3-formats-RESULT.md). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from formats.import_formats_entry import import_formats_entry_v1, IMPORT_FORMATS_ABI, IMPORT_FORMATS_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_FORMATS_ROUTE_TABLES = "mojolearn.import.formats.v1"


def fn_formats_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == IMPORT_FORMATS_ABI


def fn_formats_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.import.formats.v1` on this library's column (once per function per process, at its
    plan)."""
    if table != IMPORT_FORMATS_ABI:
        raise Error("RuntimeError: mojolearn core: no import formats row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(import_formats_entry_v1, entry_ref_word(m, v, IMPORT_FORMATS_OPERATION_COUNT)))
