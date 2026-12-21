# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of the estimator's `devices` (lane w520-d2, 2026-12-20; core/function_route.mojo THE ROUTE
ROWS; replaces parallel/function_rows_p1a.mojo and parallel/function_rows_p1b.mojo with their deleted tables
`mojolearn.parallel.classical.v1`, `mojolearn.parallel.resample.v1` and `mojolearn.parallel.functions.v1`):
  table                              entry (one for both columns: host code around the members' own routes)
  mojolearn.parallel.devices.v1      parallel_devices_entry_v1: an estimator's fit or method with `devices` given, asked
                                     by the C library's named call (core/member_devices.mojo), never by a function row
  mojolearn.parallel.plan_log.v1     parallel_plan_log_entry_v1: the top-level `device_plan_log`
                                     (core/schema/functions/runtime.json)
No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from parallel.parallel_devices_entry import (
    parallel_devices_entry_v1, parallel_plan_log_entry_v1, PAR_DEVICES_ABI, PAR_DEVICES_OPERATION_COUNT,
    PAR_PLAN_LOG_ABI, PAR_PLAN_LOG_OPERATION_COUNT,
)

#: the tables this file routes, for the refusal's words (one line)
comptime FN_DEVICES_ROUTE_TABLES = "mojolearn.parallel.devices.v1, mojolearn.parallel.plan_log.v1"


def fn_devices_route_serves(table: String) -> Bool:
    """Two compares at most; no state."""
    return table == PAR_DEVICES_ABI or table == PAR_PLAN_LOG_ABI


def fn_devices_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process at its plan; once per call of an
    estimator with `devices`, from the named call)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PAR_DEVICES_ABI:
        return FunctionRoute(EntryRef(parallel_devices_entry_v1, entry_ref_word(m, v, PAR_DEVICES_OPERATION_COUNT)))
    if table == PAR_PLAN_LOG_ABI:
        return FunctionRoute(EntryRef(parallel_plan_log_entry_v1, entry_ref_word(m, v, PAR_PLAN_LOG_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no parallel devices row for table '" + table + "'")
