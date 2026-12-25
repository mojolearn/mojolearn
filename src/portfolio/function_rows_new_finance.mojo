# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the minimum-CVaR functions (lane new-finance, 2026-12-06; core/function_route.mojo THE ROUTE
ROWS): the entry table `mojolearn.portfolio.cvar.v1` (portfolio/cvar_fn_entry.mojo), which answers min_cvar,
cvar_efficient_return, cvar_efficient_risk and cvar_efficient_frontier (the last a batch of targets in one call;
audit-new-finance) (core/schema/functions/portfolio_cvar.json). The entry expands the bounds and runs operation 3 of the
portfolio family's table on its column, named at compile time (`portfolio_cvar_fn_v1[DEVICE]`), so the row has no companion:
the CPU column's instance on the host library, the device one on a GPU library (`comptime if MEMBER_ROUTE_COLUMN_HOST`; a
host build never elaborates the device instance). (The lane's other table, `mojolearn.covariance.v1`, is
covariance/function_rows_covariance.mojo's since lane w860.) No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from portfolio.cvar_fn_entry import portfolio_cvar_fn_v1, PORTFOLIO_CVAR_ABI, PORTFOLIO_CVAR_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_NEW_FINANCE_ROUTE_TABLES = "mojolearn.portfolio.cvar.v1"


def fn_new_finance_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == PORTFOLIO_CVAR_ABI


def fn_new_finance_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.portfolio.cvar.v1` on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PORTFOLIO_CVAR_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(portfolio_cvar_fn_v1[False],
                                          entry_ref_word(m, v, PORTFOLIO_CVAR_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(portfolio_cvar_fn_v1[True],
                                          entry_ref_word(m, v, PORTFOLIO_CVAR_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no new-finance row for table '" + table + "'")
