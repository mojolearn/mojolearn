# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of astro and pde, out of pkpd/function_rows_f5.mojo unchanged (lane w860, 2026-12-25: the split
library's `stats` unit holds them; core/function_route.mojo THE ROUTE ROWS). ONE entry for every column each; the row names
the column's family table as the entry's COMPANION (address slot `_*_TABLE_SLOT`): the host table on the CPU column, the
device table on a GPU column. No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
# astro (astro/astro_fn_entry.mojo; the family tables astro/host/native.mojo and astro/native.mojo)
from astro.astro_fn_entry import astro_fn_entry_v1, ASTRO_FN_ABI, ASTRO_FN_OPERATION_COUNT
from astro.host.native import astro_native_v1 as astro_table_host_v1
from astro.native import astro_native_v1 as astro_table_device_v1
# pde (pde/pde_fn_entry.mojo; the family tables pde/host/native_entry.mojo and pde/native_entry.mojo)
from pde.pde_fn_entry import pde_fn_entry_v1, PDE_FN_ABI, PDE_FN_OPERATION_COUNT
from pde.host.native_entry import pde_host_native_v1
from pde.native_entry import pde_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ASTRO_ROUTE_TABLES = "mojolearn.astro.functions.v1, mojolearn.pde.functions.v1"

#: the companion slot of each typed entry (its request's address of the column's family table)
comptime _ASTRO_TABLE_SLOT = 6  # audit-p3-f5: inputs 0..5, table 6, texts 7 8 (outputs are entry-minted)
comptime _PDE_TABLE_SLOT = 3  # audit-p3-f5: fields 0..2, table 3 (outputs entry-minted)


def fn_astro_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == ASTRO_FN_ABI or table == PDE_FN_ABI


def fn_astro_route(table: String) raises -> FunctionRoute:
    """The row of one of the two tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == ASTRO_FN_ABI:
        var route = FunctionRoute(EntryRef(astro_fn_entry_v1, entry_ref_word(m, v, ASTRO_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_ASTRO_TABLE_SLOT, astro_table_host_v1)
        else:
            route.companion(_ASTRO_TABLE_SLOT, astro_table_device_v1)
        return route^
    if table == PDE_FN_ABI:
        var route = FunctionRoute(EntryRef(pde_fn_entry_v1, entry_ref_word(m, v, PDE_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_PDE_TABLE_SLOT, pde_host_native_v1)
        else:
            route.companion(_PDE_TABLE_SLOT, pde_native_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no astro or pde row for table '" + table + "'")
