# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of scipy.constants' functions (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.constants.functions.v1` (constants/constants_entry.mojo; core/schema/functions/constants.json). The entry runs its own
kernel on the column it is named for at compile time, so the row has no companion. Wired in core/function_route_rows.mojo and in the
split library's unit constants (tools/ops/capi_units.json; capi/split/unit_constants.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from constants.constants_entry import CF_ABI, CF_OPERATION_COUNT, constants_fn_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CONSTANTS_ROUTE_TABLES = "mojolearn.constants.functions.v1"


def fn_constants_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == CF_ABI


def fn_constants_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CF_ABI:
        var word = entry_ref_word(m, v, CF_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(constants_fn_v1[False], word))
        else:
            return FunctionRoute(EntryRef(constants_fn_v1[True], word))
    raise Error("RuntimeError: mojolearn core: no constants row for table '" + table + "'")
