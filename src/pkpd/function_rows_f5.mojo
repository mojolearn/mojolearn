# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of pharmadev and pharmacometrics (lane P3-F5 FN-SCI, 2026-12-06; core/function_route.mojo THE
ROUTE ROWS). Each typed entry is ONE core entry for every column (<family>/<family>_fn_entry.mojo: the door's RUN,
Python-free); the row names the column's family table as the entry's COMPANION (address slot `_*_SLOT`): the host image's
table on the CPU column, the device table on a GPU column (`comptime if MEMBER_ROUTE_COLUMN_HOST`), exactly the table the
Python door's provider selects for device="cpu" / the GPU. The lane's other tables moved unchanged to rows files of their
own units (lane w860): optimize/function_rows_optimize.mojo (portfolio, optimize, integrate, the density's distribution),
mcrisk/function_rows_mcrisk.mojo and astro/function_rows_astro.mojo (astro, pde). No state (a plan holds the row it
returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
# pharmadev (pharmadev/pharmadev_fn_entry.mojo; the family tables pharmadev/pharmadev_host.mojo and
# pharmadev/pharmadev_device.mojo, the door's `pharmadev_native_api_v1`)
from pharmadev.pharmadev_fn_entry import pharmadev_fn_entry_v1, PHARMADEV_FN_ABI, PHARMADEV_FN_OPERATION_COUNT
from pharmadev.pharmadev_host import pharmadev_host_v1
from pharmadev.pharmadev_device import pharmadev_device_v1
# pharmacometrics (pmx/pmx_fn_entry.mojo; TWO companions: the pkpd tables pkpd/pkpd_host.mojo and
# pkpd/pkpd_device.mojo, and the pmx tables pmx/native_host.mojo and pmx/native_device.mojo)
from pmx.pmx_fn_entry import pmx_fn_entry_v1, PMX_FN_ABI, PMX_FN_OPERATION_COUNT
from pkpd.pkpd_host import pkpd_host_v1
from pkpd.pkpd_device import pkpd_device_v1
from pmx.native_host import pmx_host_native_v1
from pmx.native_device import pmx_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F5_ROUTE_TABLES = "mojolearn.pharmadev.functions.v1, mojolearn.pharmacometrics.functions.v1"

#: the companion slot of each typed entry (its request's address of the column's family table)
comptime _PHARMADEV_TABLE_SLOT = 22
comptime _PMX_PKPD_SLOT = 30  # audit-p3-f5: pmx/pmx_fn_entry.mojo _A_PKPD (expm / expm_multiply route to linalg ops 17 / 18)
comptime _PMX_PMX_SLOT = 31   # pmx/pmx_fn_entry.mojo _A_PMX


def fn_f5_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == PHARMADEV_FN_ABI or table == PMX_FN_ABI


def fn_f5_route(table: String) raises -> FunctionRoute:
    """The row of one of the two tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PHARMADEV_FN_ABI:
        var route = FunctionRoute(EntryRef(pharmadev_fn_entry_v1,
                                           entry_ref_word(m, v, PHARMADEV_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_PHARMADEV_TABLE_SLOT, pharmadev_host_v1)
        else:
            route.companion(_PHARMADEV_TABLE_SLOT, pharmadev_device_v1)
        return route^
    if table == PMX_FN_ABI:
        var route = FunctionRoute(EntryRef(pmx_fn_entry_v1, entry_ref_word(m, v, PMX_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_PMX_PKPD_SLOT, pkpd_host_v1)
            route.companion(_PMX_PMX_SLOT, pmx_host_native_v1)
        else:
            route.companion(_PMX_PKPD_SLOT, pkpd_device_v1)
            route.companion(_PMX_PMX_SLOT, pmx_native_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no P3-F5 row for table '" + table + "'")
