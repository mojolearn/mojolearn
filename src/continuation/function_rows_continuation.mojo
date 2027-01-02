# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of integrate's continuation (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.integrate.continuation.v1` (continuation/continuation_entry.mojo). The entry runs its own kernels on the column it is named for at compile
time, so the row has no companion. Wired in core/function_route_rows.mojo and in the split library's unit continuation (tools/ops/capi_units.json;
capi/split/unit_continuation.mojo). No state (a plan holds the row it returns)."""
from continuation.continuation_entry import CONT_FN_ABI, CONT_FN_OPERATION_COUNT, continuation_fn_v1
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CONTINUATION_ROUTE_TABLES = "mojolearn.integrate.continuation.v1"


def fn_continuation_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == CONT_FN_ABI


def fn_continuation_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    if table != CONT_FN_ABI:
        raise Error("RuntimeError: mojolearn core: no continuation row for table '" + table + "'")
    var word = entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, CONT_FN_OPERATION_COUNT)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return FunctionRoute(EntryRef(continuation_fn_v1[False], word))
    else:
        return FunctionRoute(EntryRef(continuation_fn_v1[True], word))
