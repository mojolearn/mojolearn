# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.sensitivity (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.sensitivity.functions.v1` (sensitivity/entry.mojo). The entry runs its own kernels on the column it is named for at compile
time, so the row has no companion. Wired in core/function_route_rows.mojo and in the split library's unit sensitivity
(tools/ops/capi_units.json; capi/split/unit_sensitivity.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from sensitivity.entry import SENS_FN_ABI, SENS_FN_OPERATION_COUNT, sensitivity_fn_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SENSITIVITY_ROUTE_TABLES = "mojolearn.sensitivity.functions.v1"


def fn_sensitivity_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SENS_FN_ABI


def fn_sensitivity_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SENS_FN_ABI:
        var word = entry_ref_word(m, v, SENS_FN_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(sensitivity_fn_v1[False], word))
        else:
            return FunctionRoute(EntryRef(sensitivity_fn_v1[True], word))
    raise Error("RuntimeError: mojolearn core: no sensitivity row for table '" + table + "'")
