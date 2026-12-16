# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P1b MULTI-GPU-REST (2026-12-07; core/function_route.mojo THE ROUTE ROWS): one entry
table.

  mojolearn.parallel.functions.v1   core/parallel_fn_entry.mojo: the 17 multi-GPU functions of parallel_ensemble,
                                    parallel_forecasting, parallel_gaussian_process, parallel_graph,
                                    parallel_preprocessing and parallel_model_selection. Host code driving the
                                    estimators' own member entries (their routes are the states' own, resolved at their
                                    construction): the same entry on every column and mode, no companion. The CPU
                                    column refuses the cooperative drivers in the entry, in the old pool's words.

The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING of
~/mojolearn-evidence/briefs-20261207/p1b-RESULT.md). No state (a plan holds the row it returns); once per function
per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from parallel.parallel_fn_entry import parallel_fn_entry_v1, PAR_FN_ABI, PAR_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_P1B_ROUTE_TABLES = "mojolearn.parallel.functions.v1"


def fn_p1b_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == PAR_FN_ABI


def fn_p1b_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PAR_FN_ABI:
        return FunctionRoute(EntryRef(parallel_fn_entry_v1, entry_ref_word(m, v, PAR_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no P1b row for table '" + table + "'")
