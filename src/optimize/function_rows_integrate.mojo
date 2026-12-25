# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of integrate and of a distribution given by its density, out of optimize/function_rows_optimize.mojo
unchanged (lane w860, 2026-12-25: the split library's `integrate` unit holds them; core/function_route.mojo THE ROUTE ROWS).
Each entry is the column's own instance and has no companion. (scipy.integrate's differential equations are the optimize
table's operations.) No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
# integrate (lane w751: optimize/quad_fn_entry.mojo; no family table: the entry is the column's own instance)
from optimize.density_fn_entry import density_fn_entry_v1, DENSITY_FN_ABI, DENSITY_FN_OPERATION_COUNT
from optimize.quad_fn_entry import integrate_fn_entry_v1, INTEGRATE_FN_ABI, INTEGRATE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_INTEGRATE_ROUTE_TABLES = "mojolearn.integrate.functions.v1, mojolearn.stats.density.v1"


def fn_integrate_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == INTEGRATE_FN_ABI or table == DENSITY_FN_ABI


def fn_integrate_route(table: String) raises -> FunctionRoute:
    """The row of one of the two tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == INTEGRATE_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(
                EntryRef(integrate_fn_entry_v1[False], entry_ref_word(m, v, INTEGRATE_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(
                EntryRef(integrate_fn_entry_v1[True], entry_ref_word(m, v, INTEGRATE_FN_OPERATION_COUNT)))
    if table == DENSITY_FN_ABI:  # lane w805: a distribution given by its density, on the quadrature functions' columns
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(
                EntryRef(density_fn_entry_v1[False], entry_ref_word(m, v, DENSITY_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(
                EntryRef(density_fn_entry_v1[True], entry_ref_word(m, v, DENSITY_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no integrate family row for table '" + table + "'")
