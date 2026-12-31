# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of scipy.io's files (core/function_route.mojo THE ROUTE ROWS): the entry tables `mojolearn.io.functions.v1`
(formats/io_entry.mojo) and `mojolearn.io.records.v1` (formats/io_records_entry.mojo: IDL's and Fortran's files of records). ONE host
entry each on every column: a file is host bytes. Wired in core/function_route_rows.mojo and in the split library's unit fileio
(tools/ops/capi_units.json; capi/split/unit_fileio.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from formats.io_entry import IO_ABI, IO_OPERATION_COUNT, io_fn_entry_v1
from formats.io_records_entry import IO_REC_ABI, IO_REC_OPERATION_COUNT, io_records_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_IO_ROUTE_TABLES = "mojolearn.io.functions.v1, mojolearn.io.records.v1"


def fn_io_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == IO_ABI or table == IO_REC_ABI


def fn_io_route(table: String) raises -> FunctionRoute:
    """The row of `table` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == IO_ABI:
        return FunctionRoute(EntryRef(io_fn_entry_v1, entry_ref_word(m, v, IO_OPERATION_COUNT)))
    if table == IO_REC_ABI:
        return FunctionRoute(EntryRef(io_records_entry_v1, entry_ref_word(m, v, IO_REC_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no io row for table '" + table + "'")
