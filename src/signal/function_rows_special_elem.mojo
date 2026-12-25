# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w744 (2026-12-23; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.special.elementwise.v1` (core/special_elem_entry.mojo), which answers the functions of
core/schema/functions/special_elementwise.json (scipy.special's gamma, error-function, integral, elementary and Bessel
functions beyond core/special_fn_entry.mojo's).

The entry runs on its column, named at compile time (`special_elem_entry_v1[DEVICE]`), so the row has no companion: the
CPU column's instance on the host library, the device one on a GPU library (`comptime if MEMBER_ROUTE_COLUMN_HOST`: a
host build never elaborates the device instance). Wired in core/function_route_rows.mojo and in the split library's
special unit (tools/ops/capi_units.json; capi/split/unit_special.mojo). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.special_elem_entry import special_elem_entry_v1, SPECIAL_ELEM_ABI, SPECIAL_ELEM_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPECIAL_ELEM_ROUTE_TABLES = "mojolearn.special.elementwise.v1"


def fn_special_elem_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SPECIAL_ELEM_ABI


def fn_special_elem_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.special.elementwise.v1` on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SPECIAL_ELEM_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(special_elem_entry_v1[False],
                                          entry_ref_word(m, v, SPECIAL_ELEM_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(special_elem_entry_v1[True],
                                          entry_ref_word(m, v, SPECIAL_ELEM_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no special elementwise row for table '" + table + "'")
