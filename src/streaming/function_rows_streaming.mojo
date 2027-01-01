# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.streaming (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.streaming.functions.v1`
(streaming/streaming_fn_entry.mojo; core/schema/functions/streaming.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit streaming (tools/ops/capi_units.json; capi/split/unit_streaming.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from streaming.streaming_fn_entry import ST_FN_ABI, ST_FN_OPERATION_COUNT, streaming_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_STREAMING_ROUTE_TABLES = "mojolearn.streaming.functions.v1"


def fn_streaming_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == ST_FN_ABI


def fn_streaming_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.streaming.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == ST_FN_ABI:
        return FunctionRoute(EntryRef(streaming_fn_entry_v1, entry_ref_word(m, v, ST_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no streaming row for table '" + table + "'")
