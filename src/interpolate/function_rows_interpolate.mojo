# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w764 (2026-12-23; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.interpolate.functions.v1` (interpolate/fn_entry.mojo), which answers scipy.interpolate's functions
(core/schema/functions/interpolate_functions.json). (interpolate.ppoly is the integrate table's, optimize/.)

The entry runs its own kernels on the column it is named for at compile time, so the row has no companion. Wired in
core/function_route_rows.mojo and in the split library's interpolate unit (tools/ops/capi_units.json;
capi/split/unit_interpolate.mojo: a unit of its own since lane w981, 2026-12-28; it compiles the banded solver's run
pieces the fits call, leaves of decomposition/). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from interpolate.admit import INTERPOLATE_FN_ABI
from interpolate.fn_entry import INTERPOLATE_FN_OPERATION_COUNT, interpolate_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_INTERPOLATE_ROUTE_TABLES = "mojolearn.interpolate.functions.v1"


def fn_interpolate_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == INTERPOLATE_FN_ABI


def fn_interpolate_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == INTERPOLATE_FN_ABI:
        var word = entry_ref_word(m, v, INTERPOLATE_FN_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(interpolate_fn_entry_v1[False], word))
        else:
            return FunctionRoute(EntryRef(interpolate_fn_entry_v1[True], word))
    raise Error("RuntimeError: mojolearn core: no interpolate row for table '" + table + "'")
