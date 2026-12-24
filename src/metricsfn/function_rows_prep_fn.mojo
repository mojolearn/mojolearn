# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the preprocessing functions' typed entry `mojolearn.preprocessing.functions.v1`
(x_prep/prep_fn_entry.mojo), out of metricsfn/function_rows_f2a.mojo unchanged (lane w822, 2026-12-24: the metricsfn unit
holds it, the statistics' rows are other units'). ONE core entry for both columns: its programs and its Select member run on
this library's x_prep route (x_prep/fn_prog_run.mojo `fn_select_plan`). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_prep.prep_fn_entry import prep_fn_entry_v1, PREP_FN_ABI, PREP_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_PREP_FN_ROUTE_TABLES = "mojolearn.preprocessing.functions.v1"


def fn_prep_fn_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == PREP_FN_ABI


def fn_prep_fn_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PREP_FN_ABI:
        return FunctionRoute(EntryRef(prep_fn_entry_v1, entry_ref_word(m, v, PREP_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no preprocessing function row for table '" + table + "'")
