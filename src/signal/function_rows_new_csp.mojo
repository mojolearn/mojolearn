# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane NEW-CSP (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.signal.cross.v1` (signal/cross_entry.mojo: csd_array_multitaper, coherence_multitaper,
tfr_array_multitaper, multitaper_jackknife, covariances). The CPU column compiles the host entry
(signal/host/cross_entry_host.mojo), a GPU column the device entry (signal/device/cross_entry_device.mojo): `comptime
if MEMBER_ROUTE_COLUMN_HOST`, so a host build never elaborates the device file. No companion entry and no OR words.
The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING LINES of
~/mojolearn-evidence/briefs-20261206/new-csp-RESULT.md). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from signal.cross_entry import SIGNAL_CROSS_ABI, SIGNAL_CROSS_OPERATION_COUNT
from signal.host.cross_entry_host import signal_cross_host_v1
from signal.device.cross_entry_device import signal_cross_device_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_NEW_CSP_ROUTE_TABLES = "mojolearn.signal.cross.v1"


def fn_new_csp_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == SIGNAL_CROSS_ABI


def fn_new_csp_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.signal.cross.v1` on this library's column (once per function per process, at its
    plan)."""
    if table != SIGNAL_CROSS_ABI:
        raise Error("RuntimeError: mojolearn core: no signal cross row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return FunctionRoute(EntryRef(signal_cross_host_v1, entry_ref_word(m, v, SIGNAL_CROSS_OPERATION_COUNT)))
    else:
        return FunctionRoute(EntryRef(signal_cross_device_v1, entry_ref_word(m, v, SIGNAL_CROSS_OPERATION_COUNT)))
