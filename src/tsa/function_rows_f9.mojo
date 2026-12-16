# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F9 (2026-12-06; core/function_route.mojo THE ROUTE ROWS): two entry tables.

  mojolearn.runtime.v1              core/runtime_fn_entry.mojo: the runtime functions (numeric_mode, vendor, gpu_arch,
                                    gpu_arch_how, runtime_report, the four numeric profile functions, digest). Host
                                    code with no kernel: the same entry on every column and mode, no companion.
  mojolearn.tsa.stationarity.v1     tsa/fn_entry.mojo: kpss_test and select_d, with the tsa operations entry of THIS
                                    column as its companion at address 4 (the host operations entry on the CPU column,
                                    the device one on a GPU column: the entries the Python door's tier resolves).

The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING LINES of
~/mojolearn-evidence/briefs-20261206/p3-f9-RESULT.md). No state (a plan holds the row it returns); once per function
per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.runtime_fn_entry import runtime_entry_v1, RUNTIME_ABI, RUNTIME_OPERATION_COUNT
from tsa.fn_entry import tsa_fn_entry_v1, TSA_FN_ABI, TSA_FN_OPERATION_COUNT
from tsa.tsa_ops_host import tsa_hw_ops_host_v1
from tsa.tsa_ops_device import tsa_hw_ops_device_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F9_ROUTE_TABLES = "mojolearn.runtime.v1, mojolearn.tsa.stationarity.v1"


def fn_f9_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == RUNTIME_ABI or table == TSA_FN_ABI


def fn_f9_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == RUNTIME_ABI:
        return FunctionRoute(EntryRef(runtime_entry_v1, entry_ref_word(m, v, RUNTIME_OPERATION_COUNT)))
    if table == TSA_FN_ABI:
        var route = FunctionRoute(EntryRef(tsa_fn_entry_v1, entry_ref_word(m, v, TSA_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(4, tsa_hw_ops_host_v1)
        else:
            route.companion(4, tsa_hw_ops_device_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no F9 row for table '" + table + "'")
