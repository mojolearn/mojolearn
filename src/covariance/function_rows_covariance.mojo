# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the covariance functions, out of portfolio/function_rows_new_finance.mojo unchanged (lane w860,
2026-12-25: the split library's `stats` unit holds it, beside the covariance estimators; core/function_route.mojo THE ROUTE
ROWS): the entry table `mojolearn.covariance.v1` (covariance/fn_entry.mojo), which answers the public functions
empirical_covariance, shrunk_covariance, ledoit_wolf, ledoit_wolf_shrinkage, oas and log_likelihood
(core/schema/functions/covariance.json).

The entry runs x_prep programs on the transport of its column, named at compile time inside the entry
(`covariance_fn_v1[DEVICE]`), so the row has no companion: the CPU column's instance on the host library, the
device one on a GPU library (`comptime if MEMBER_ROUTE_COLUMN_HOST`; a host build never elaborates the device
instance). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from covariance.fn_entry import covariance_fn_v1
from covariance.words import COVARIANCE_FN_ABI, COVARIANCE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_COVARIANCE_ROUTE_TABLES = "mojolearn.covariance.v1"


def fn_covariance_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == COVARIANCE_FN_ABI


def fn_covariance_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.covariance.v1` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == COVARIANCE_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(covariance_fn_v1[False], entry_ref_word(m, v, COVARIANCE_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(covariance_fn_v1[True], entry_ref_word(m, v, COVARIANCE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no covariance row for table '" + table + "'")
