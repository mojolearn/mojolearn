# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the signal functions (lane P3-F4 FN-SIGNAL, 2026-12-06; core/function_route.mojo THE ROUTE
ROWS): the typed function entry `mojolearn.signal.functions.v1`, ONE core entry for both columns (signal/fn_entry.mojo
`signal_fn_entry_v1`), which runs its work on its FAMILY'S OWN TABLE of this library's column, "mojolearn.signal.v1"
(signal/host/native_entry.mojo `signal_host_native_v1` on the CPU column, signal/native_entry.mojo `signal_native_v1` on a
GPU column). The row lends that table by address (slot 2 of the request: a `NativeDescriptorCall` the plan keeps), as
metricsfn/function_rows_f1.mojo lends the metrics program entry. The lane's other tables (image, medimg, neuralops, the
patches and ndimage) are image/function_rows_image.mojo's since lane w860. No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from signal.fn_entry import signal_fn_entry_v1, SIGNAL_FN_ABI, SIGNAL_FN_OPERATION_COUNT
from signal.host.native_entry import signal_host_native_v1
from signal.native_entry import signal_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F4_ROUTE_TABLES = "mojolearn.signal.functions.v1"

#: The address slot of the request that receives the family table of the column.
comptime _TABLE_SLOT = 2


def fn_f4_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SIGNAL_FN_ABI


def fn_f4_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.signal.functions.v1` on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SIGNAL_FN_ABI:
        var route = FunctionRoute(EntryRef(signal_fn_entry_v1, entry_ref_word(m, v, SIGNAL_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_TABLE_SLOT, signal_host_native_v1)
        else:
            route.companion(_TABLE_SLOT, signal_native_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no P3-F4 function row for table '" + table + "'")
