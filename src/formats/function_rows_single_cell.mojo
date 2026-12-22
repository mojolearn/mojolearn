# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane extras-into-core (2026-12-09; core/function_route.mojo THE ROUTE ROWS): three tables.

  mojolearn.single_cell.plan.v1         formats/single_cell_entry.mojo: single_cell_plan, every single-cell front-end's
                                        decisions, any container (formats/single_cell_plan.mojo)
  mojolearn.single_cell.functions.v1    formats/single_cell_entry.mojo: name_positions, intersect_names, long_frame,
                                        category_codes
                                        (formats/single_cell_names.mojo)
  mojolearn.single_cell.run.v1          formats/single_cell_exec.mojo: run, the workflow step executed in the core on a
                                        SingleCellData (lane w657, task L9)

Host work only: the same entry on every column and mode, no companion. No state; once per function per process, at its
plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from formats.single_cell_entry import (
    single_cell_plan_entry_v1, single_cell_fn_entry_v1, SC_PLAN_ABI, SC_PLAN_OPERATION_COUNT, SC_FN_ABI,
    SC_FN_OPERATION_COUNT,
)
from formats.single_cell_exec import single_cell_run_entry_v1, SC_RUN_ABI, SC_RUN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SINGLE_CELL_ROUTE_TABLES = "mojolearn.single_cell.plan.v1, mojolearn.single_cell.functions.v1, mojolearn.single_cell.run.v1"


def fn_single_cell_route_serves(table: String) -> Bool:
    """Three compares per table; no state."""
    return table == SC_PLAN_ABI or table == SC_FN_ABI or table == SC_RUN_ABI


def fn_single_cell_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SC_PLAN_ABI:
        return FunctionRoute(EntryRef(single_cell_plan_entry_v1, entry_ref_word(m, v, SC_PLAN_OPERATION_COUNT)))
    if table == SC_FN_ABI:
        return FunctionRoute(EntryRef(single_cell_fn_entry_v1, entry_ref_word(m, v, SC_FN_OPERATION_COUNT)))
    if table == SC_RUN_ABI:
        return FunctionRoute(EntryRef(single_cell_run_entry_v1, entry_ref_word(m, v, SC_RUN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no single-cell row for table '" + table + "'")
