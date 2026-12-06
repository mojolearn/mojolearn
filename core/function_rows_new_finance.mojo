# SPDX-License-Identifier: Apache-2.0
"""The function route rows of lane new-finance (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.covariance.v1` (covariance/fn_entry.mojo), which answers the public functions empirical_covariance,
shrunk_covariance, ledoit_wolf, ledoit_wolf_shrinkage, oas and log_likelihood (core/schema/functions/covariance.json).

The entry runs x_prep programs on the transport of its column, named at compile time inside the entry
(`covariance_fn_v1[DEVICE]`), so the row has no companion: the CPU column's instance on the host library, the
device one on a GPU library (`comptime if MEMBER_ROUTE_COLUMN_HOST`; a host build never elaborates the device
instance). The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` and this file's
import line (WIRING LINES of ~/mojolearn-evidence/briefs-20261206/new-finance-RESULT.md). No state (a plan holds the
row it returns).

The minimum-CVaR portfolio operation is an operation of the portfolio family's table `mojolearn.portfolio.v1`
(portfolio/words.mojo PF_OP_CVAR), routed by that table's row (lane F5's core/function_rows_f5.mojo); it needs no
row here."""
from core.function_call import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from covariance.fn_entry import covariance_fn_v1
from covariance.words import COVARIANCE_FN_ABI, COVARIANCE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_NEW_FINANCE_ROUTE_TABLES = "mojolearn.covariance.v1"


def fn_new_finance_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == COVARIANCE_FN_ABI


def fn_new_finance_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.covariance.v1` on this library's column (once per function per process, at its
    plan)."""
    if table != COVARIANCE_FN_ABI:
        raise Error("RuntimeError: mojolearn core: no covariance row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return FunctionRoute(EntryRef(covariance_fn_v1[False], entry_ref_word(m, v, COVARIANCE_FN_OPERATION_COUNT)))
    else:
        return FunctionRoute(EntryRef(covariance_fn_v1[True], entry_ref_word(m, v, COVARIANCE_FN_OPERATION_COUNT)))
