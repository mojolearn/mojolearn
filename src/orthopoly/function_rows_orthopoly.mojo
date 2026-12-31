# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the polynomials as values (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.special.orthopoly.v1` (orthopoly/orthopoly_fn_entry.mojo; core/schema/functions/special_orthopoly.json). The entry
runs its own kernels on the column it is named for at compile time, so the row has no companion. Wired in
core/function_route_rows.mojo and in the split library's unit orthopoly (tools/ops/capi_units.json;
capi/split/unit_orthopoly.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from orthopoly.orthopoly_fn_entry import OF_ABI, OF_OPERATION_COUNT, orthopoly_fn_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ORTHOPOLY_ROUTE_TABLES = "mojolearn.special.orthopoly.v1"


def fn_orthopoly_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == OF_ABI


def fn_orthopoly_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == OF_ABI:
        var word = entry_ref_word(m, v, OF_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(orthopoly_fn_v1[False], word))
        else:
            return FunctionRoute(EntryRef(orthopoly_fn_v1[True], word))
    raise Error("RuntimeError: mojolearn core: no polynomial row for table '" + table + "'")
