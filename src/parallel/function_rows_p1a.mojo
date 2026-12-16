# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P1a MULTI-GPU-CLASSICAL (2026-12-07; core/function_route.mojo THE ROUTE ROWS): the
typed entries of `mojolearn.parallel_classical` (core/parallel_classical_fn_entry.mojo), one core entry for both
columns each (host code: the drivers' sequence around the members' own routes):
  table                              entry                                                  companion slot
  mojolearn.parallel.classical.v1    parallel_classical_fn_entry_v1 (19 drivers)             none (the estimator's
                                                                                            state names its route)
  mojolearn.parallel.resample.v1     parallel_resample_fn_entry_v1 (bootstrap,               11: the column's resample
                                     permutation_test, monte_carlo_integrate)               table, as lane F6a's row:
                                                                                            resample/host/resample_native.mojo
                                                                                            on the CPU column,
                                                                                            resample/resample_native.mojo
                                                                                            on a GPU column
The GPU-only estimator drivers (their schema's "devices": ["gpu"]) are refused on the CPU column by the column rule
before any row is asked; the resample table's three functions are served on both columns (lane core-owed-c). The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING of
~/mojolearn-evidence/briefs-20261207/p1a-RESULT.md). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from parallel.parallel_classical_fn_entry import (
    parallel_classical_fn_entry_v1, parallel_resample_fn_entry_v1, PC_FN_ABI, PC_FN_OPERATION_COUNT, PR_FN_ABI,
    PR_FN_OPERATION_COUNT, PR_FN_TABLE_SLOT,
)
from resample.host.resample_native import resample_native_v1 as resample_host_native_v1
from resample.resample_native import resample_native_v1 as resample_device_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_P1A_ROUTE_TABLES = "mojolearn.parallel.classical.v1, mojolearn.parallel.resample.v1"


def fn_p1a_route_serves(table: String) -> Bool:
    """Two compares at most; no state."""
    return table == PC_FN_ABI or table == PR_FN_ABI


def fn_p1a_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PC_FN_ABI:
        return FunctionRoute(EntryRef(parallel_classical_fn_entry_v1, entry_ref_word(m, v, PC_FN_OPERATION_COUNT)))
    if table == PR_FN_ABI:
        var route = FunctionRoute(EntryRef(parallel_resample_fn_entry_v1, entry_ref_word(m, v, PR_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(PR_FN_TABLE_SLOT, resample_host_native_v1)
        else:
            route.companion(PR_FN_TABLE_SLOT, resample_device_native_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no P1a function row for table '" + table + "'")
