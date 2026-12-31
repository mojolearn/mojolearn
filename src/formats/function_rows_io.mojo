# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of scipy.io's files (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.io.functions.v1`
(formats/io_entry.mojo). ONE host entry on every column: a file is host bytes. Wired in core/function_route_rows.mojo and in the split
library's unit fileio (tools/ops/capi_units.json; capi/split/unit_fileio.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from formats.io_entry import IO_ABI, IO_OPERATION_COUNT, io_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_IO_ROUTE_TABLES = "mojolearn.io.functions.v1"


def fn_io_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == IO_ABI


def fn_io_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.io.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == IO_ABI:
        return FunctionRoute(EntryRef(io_fn_entry_v1, entry_ref_word(m, v, IO_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no io row for table '" + table + "'")
