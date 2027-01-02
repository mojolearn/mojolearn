# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of mojolearn.sensitivity (core/function_route.mojo THE ROUTE ROWS): the entry tables
`mojolearn.sensitivity.functions.v1` (sensitivity/entry.mojo), `mojolearn.sensitivity.identify.v1` (sensitivity/identify_entry.mojo),
`mojolearn.sensitivity.design.v1` (sensitivity/design_entry.mojo) and `mojolearn.sensitivity.drift.v1` (sensitivity/drift.mojo:
integrate.invariant_drift).
Each entry runs its own kernels on the column it is named for at compile time, so the rows have no companion. Wired in
core/function_route_rows.mojo and in the split library's unit sensitivity (tools/ops/capi_units.json; capi/split/unit_sensitivity.mojo).
No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from sensitivity.design_entry import SENS_DS_ABI, SENS_DS_OPERATION_COUNT, sensitivity_design_v1
from sensitivity.drift import SENS_DR_ABI, SENS_DR_OPERATION_COUNT, sensitivity_drift_v1
from sensitivity.entry import SENS_FN_ABI, SENS_FN_OPERATION_COUNT, sensitivity_fn_v1
from sensitivity.identify_entry import SENS_ID_ABI, SENS_ID_OPERATION_COUNT, sensitivity_identify_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SENSITIVITY_ROUTE_TABLES = "mojolearn.sensitivity.functions.v1, mojolearn.sensitivity.identify.v1, mojolearn.sensitivity.design.v1, mojolearn.sensitivity.drift.v1"


def fn_sensitivity_route_serves(table: String) -> Bool:
    """A compare a table; no state."""
    return table == SENS_FN_ABI or table == SENS_ID_ABI or table == SENS_DS_ABI or table == SENS_DR_ABI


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
    if table == SENS_ID_ABI:
        var word = entry_ref_word(m, v, SENS_ID_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(sensitivity_identify_v1[False], word))
        else:
            return FunctionRoute(EntryRef(sensitivity_identify_v1[True], word))
    if table == SENS_DS_ABI:
        var word = entry_ref_word(m, v, SENS_DS_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(sensitivity_design_v1[False], word))
        else:
            return FunctionRoute(EntryRef(sensitivity_design_v1[True], word))
    if table == SENS_DR_ABI:
        var word = entry_ref_word(m, v, SENS_DR_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(sensitivity_drift_v1[False], word))
        else:
            return FunctionRoute(EntryRef(sensitivity_drift_v1[True], word))
    raise Error("RuntimeError: mojolearn core: no sensitivity row for table '" + table + "'")
