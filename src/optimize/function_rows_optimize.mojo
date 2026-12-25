# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of optimize, integrate, the density's distribution and portfolio, out of
pkpd/function_rows_f5.mojo unchanged (lane w860, 2026-12-25: the split library's `optimize` unit holds them, the portfolio's
bodies being the optimizers' own; core/function_route.mojo THE ROUTE ROWS). The optimize and portfolio entries are ONE entry
for every column, and the row names the column's family table as the entry's COMPANION (address slot `_*_TABLE_SLOT`): the
host table on the CPU column, the device table on a GPU column (`comptime if MEMBER_ROUTE_COLUMN_HOST`). The other two name
their column's instance. (mojolearn.optimize.search.v1 is optimize/function_rows_search.mojo's.) No state (a plan holds the
row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
# portfolio (portfolio/portfolio_fn_entry.mojo; the family tables portfolio/host/native.mojo and portfolio/native.mojo)
from portfolio.portfolio_fn_entry import portfolio_fn_entry_v1, PORTFOLIO_FN_ABI, PORTFOLIO_FN_OPERATION_COUNT
from portfolio.host.native import portfolio_native_v1 as portfolio_table_host_v1
from portfolio.native import portfolio_native_v1 as portfolio_table_device_v1
# optimize (optimize/optimize_fn_entry.mojo; the family tables optimize/host/native.mojo and optimize/native.mojo)
from optimize.optimize_fn_entry import optimize_fn_entry_v1, OPTIMIZE_FN_ABI, OPTIMIZE_FN_OPERATION_COUNT
from optimize.host.native import optimize_native_v1 as optimize_table_host_v1
from optimize.native import optimize_native_v1 as optimize_table_device_v1
# integrate (lane w751: optimize/quad_fn_entry.mojo; no family table: the entry is the column's own instance)
from optimize.density_fn_entry import density_fn_entry_v1, DENSITY_FN_ABI, DENSITY_FN_OPERATION_COUNT
from optimize.quad_fn_entry import integrate_fn_entry_v1, INTEGRATE_FN_ABI, INTEGRATE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_OPTIMIZE_ROUTE_TABLES = "mojolearn.portfolio.functions.v1, mojolearn.optimize.functions.v1, mojolearn.integrate.functions.v1, mojolearn.stats.density.v1"

#: the companion slot of each typed entry (its request's address of the column's family table)
comptime _PORTFOLIO_TABLE_SLOT = 5  # audit-p3-f5: outputs entry-minted
comptime _OPTIMIZE_TABLE_SLOT = 11  # audit-p3-f5


def fn_optimize_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return (table == PORTFOLIO_FN_ABI or table == OPTIMIZE_FN_ABI or table == INTEGRATE_FN_ABI
            or table == DENSITY_FN_ABI)


def fn_optimize_route(table: String) raises -> FunctionRoute:
    """The row of one of the four tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PORTFOLIO_FN_ABI:
        var route = FunctionRoute(EntryRef(portfolio_fn_entry_v1,
                                           entry_ref_word(m, v, PORTFOLIO_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_PORTFOLIO_TABLE_SLOT, portfolio_table_host_v1)
        else:
            route.companion(_PORTFOLIO_TABLE_SLOT, portfolio_table_device_v1)
        return route^
    if table == OPTIMIZE_FN_ABI:
        var route = FunctionRoute(EntryRef(optimize_fn_entry_v1, entry_ref_word(m, v, OPTIMIZE_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_OPTIMIZE_TABLE_SLOT, optimize_table_host_v1)
        else:
            route.companion(_OPTIMIZE_TABLE_SLOT, optimize_table_device_v1)
        return route^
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
    raise Error("RuntimeError: mojolearn core: no optimize family row for table '" + table + "'")
