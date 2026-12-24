# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the distributions' fits, `mojolearn.stats.fit.v1` (x_prep/stats_fit_entry.mojo:
scipy.stats.<distribution>.fit and nnlf, lane w745), out of metricsfn/function_rows_f2a.mojo unchanged (lane w822,
2026-12-24: a unit of its own, statfit, because the entry instantiates every continuous law). ONE core entry for both columns.
No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_prep.stats_fit_entry import stats_fit_fn_v1, SF_FN_ABI, SF_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_STATS_FIT_ROUTE_TABLES = "mojolearn.stats.fit.v1"


def fn_stats_fit_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SF_FN_ABI


def fn_stats_fit_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SF_FN_ABI:
        # lane w745: the fits' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_fit_fn_v1, entry_ref_word(m, v, SF_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no distribution fit row for table '" + table + "'")
