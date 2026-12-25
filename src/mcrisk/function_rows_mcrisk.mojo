# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the Monte Carlo risk functions, `mojolearn.mcrisk.functions.v1`, out of
pkpd/function_rows_f5.mojo unchanged (lane w860, 2026-12-25: the split library's `random` unit holds it, beside the streams it
draws from; core/function_route.mojo THE ROUTE ROWS). ONE entry for every column (mcrisk/mcrisk_fn_entry.mojo); the row names
the column's family table (mcrisk/host.mojo, mcrisk/device.mojo) as its COMPANION. No state (a plan holds the row it
returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from mcrisk.mcrisk_fn_entry import mcrisk_fn_entry_v1, MCRISK_FN_ABI, MCRISK_FN_OPERATION_COUNT
from mcrisk.host import mcrisk_host_v1
from mcrisk.device import mcrisk_device_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MCRISK_ROUTE_TABLES = "mojolearn.mcrisk.functions.v1"

#: the companion slot of the typed entry (its request's address of the column's family table)
comptime _MCRISK_TABLE_SLOT = 9  # audit-p3-f5: outputs entry-minted


def fn_mcrisk_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == MCRISK_FN_ABI


def fn_mcrisk_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MCRISK_FN_ABI:
        var route = FunctionRoute(EntryRef(mcrisk_fn_entry_v1, entry_ref_word(m, v, MCRISK_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_MCRISK_TABLE_SLOT, mcrisk_host_v1)
        else:
            route.companion(_MCRISK_TABLE_SLOT, mcrisk_device_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no Monte Carlo risk row for table '" + table + "'")
