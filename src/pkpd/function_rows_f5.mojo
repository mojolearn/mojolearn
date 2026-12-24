# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F5 FN-SCI (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the typed
function entries of astro, pde, portfolio, optimize, mcrisk, pharmadev and pharmacometrics. Each typed entry is ONE
core entry for every column (core/<family>_fn_entry.mojo: the door's RUN, Python-free); the row names the column's
family table as the entry's COMPANION (address slot `_*_TABLE_SLOT`): the host image's table on the CPU column, the
device table on a GPU column (`comptime if MEMBER_ROUTE_COLUMN_HOST`), exactly the table the Python door's provider
selects for device="cpu" / the GPU. The wiring lane adds the two dispatch lines to `_rows_route` (p3-f5-RESULT.md
WIRING LINES). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
# astro (core/astro_fn_entry.mojo; the family tables astro/host/native.mojo and astro/native.mojo)
from astro.astro_fn_entry import astro_fn_entry_v1, ASTRO_FN_ABI, ASTRO_FN_OPERATION_COUNT
from astro.host.native import astro_native_v1 as astro_table_host_v1
from astro.native import astro_native_v1 as astro_table_device_v1
# pde (core/pde_fn_entry.mojo; the family tables pde/host/native_entry.mojo and pde/native_entry.mojo)
from pde.pde_fn_entry import pde_fn_entry_v1, PDE_FN_ABI, PDE_FN_OPERATION_COUNT
from pde.host.native_entry import pde_host_native_v1
from pde.native_entry import pde_native_v1
# portfolio (core/portfolio_fn_entry.mojo; the family tables portfolio/host/native.mojo and portfolio/native.mojo)
from portfolio.portfolio_fn_entry import portfolio_fn_entry_v1, PORTFOLIO_FN_ABI, PORTFOLIO_FN_OPERATION_COUNT
from portfolio.host.native import portfolio_native_v1 as portfolio_table_host_v1
from portfolio.native import portfolio_native_v1 as portfolio_table_device_v1
# pharmadev (core/pharmadev_fn_entry.mojo; the family tables pharmadev/pharmadev_host.mojo and
# pharmadev/pharmadev_device.mojo, the door's `pharmadev_native_api_v1`)
from pharmadev.pharmadev_fn_entry import pharmadev_fn_entry_v1, PHARMADEV_FN_ABI, PHARMADEV_FN_OPERATION_COUNT
from pharmadev.pharmadev_host import pharmadev_host_v1
from pharmadev.pharmadev_device import pharmadev_device_v1
# mcrisk (core/mcrisk_fn_entry.mojo; the family tables mcrisk/host.mojo and mcrisk/device.mojo, the door's
# `mcrisk_native_api_v1`)
from mcrisk.mcrisk_fn_entry import mcrisk_fn_entry_v1, MCRISK_FN_ABI, MCRISK_FN_OPERATION_COUNT
from mcrisk.host import mcrisk_host_v1
from mcrisk.device import mcrisk_device_v1
# optimize (core/optimize_fn_entry.mojo; the family tables optimize/host/native.mojo and optimize/native.mojo)
from optimize.optimize_fn_entry import optimize_fn_entry_v1, OPTIMIZE_FN_ABI, OPTIMIZE_FN_OPERATION_COUNT
from optimize.host.native import optimize_native_v1 as optimize_table_host_v1
from optimize.native import optimize_native_v1 as optimize_table_device_v1
# integrate (lane w751: optimize/quad_fn_entry.mojo; no family table: the entry is the column's own instance)
from optimize.density_fn_entry import density_fn_entry_v1, DENSITY_FN_ABI, DENSITY_FN_OPERATION_COUNT
from optimize.quad_fn_entry import integrate_fn_entry_v1, INTEGRATE_FN_ABI, INTEGRATE_FN_OPERATION_COUNT
# pharmacometrics (core/pmx_fn_entry.mojo; TWO companions: the pkpd tables pkpd/pkpd_host.mojo and
# pkpd/pkpd_device.mojo, and the pmx tables pmx/native_host.mojo and pmx/native_device.mojo)
from pmx.pmx_fn_entry import pmx_fn_entry_v1, PMX_FN_ABI, PMX_FN_OPERATION_COUNT
from pkpd.pkpd_host import pkpd_host_v1
from pkpd.pkpd_device import pkpd_device_v1
from pmx.native_host import pmx_host_native_v1
from pmx.native_device import pmx_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F5_ROUTE_TABLES = "mojolearn.astro.functions.v1, mojolearn.pde.functions.v1, mojolearn.portfolio.functions.v1, mojolearn.pharmadev.functions.v1, mojolearn.mcrisk.functions.v1, mojolearn.optimize.functions.v1, mojolearn.integrate.functions.v1, mojolearn.stats.density.v1, mojolearn.pharmacometrics.functions.v1"

#: the companion slot of each typed entry (its request's address of the column's family table)
comptime _ASTRO_TABLE_SLOT = 6  # audit-p3-f5: inputs 0..5, table 6, texts 7 8 (outputs are entry-minted)
comptime _PDE_TABLE_SLOT = 3  # audit-p3-f5: fields 0..2, table 3 (outputs entry-minted)
comptime _PORTFOLIO_TABLE_SLOT = 5  # audit-p3-f5: outputs entry-minted
comptime _PHARMADEV_TABLE_SLOT = 22
comptime _MCRISK_TABLE_SLOT = 9  # audit-p3-f5: outputs entry-minted
comptime _OPTIMIZE_TABLE_SLOT = 11  # audit-p3-f5
comptime _PMX_PKPD_SLOT = 30  # audit-p3-f5: core/pmx_fn_entry.mojo _A_PKPD (expm / expm_multiply route to linalg ops 17 / 18)
comptime _PMX_PMX_SLOT = 31   # core/pmx_fn_entry.mojo _A_PMX


def fn_f5_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return (table == ASTRO_FN_ABI or table == PDE_FN_ABI or table == PORTFOLIO_FN_ABI
            or table == PHARMADEV_FN_ABI or table == MCRISK_FN_ABI or table == OPTIMIZE_FN_ABI
            or table == PMX_FN_ABI or table == INTEGRATE_FN_ABI or table == DENSITY_FN_ABI)


def fn_f5_route(table: String) raises -> FunctionRoute:
    """The row of one of this lane's tables on this library's column (once per function per process, at its
    plan)."""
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
    if table == PORTFOLIO_FN_ABI:
        var route = FunctionRoute(EntryRef(portfolio_fn_entry_v1,
                                           entry_ref_word(m, v, PORTFOLIO_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_PORTFOLIO_TABLE_SLOT, portfolio_table_host_v1)
        else:
            route.companion(_PORTFOLIO_TABLE_SLOT, portfolio_table_device_v1)
        return route^
    if table == PHARMADEV_FN_ABI:
        var route = FunctionRoute(EntryRef(pharmadev_fn_entry_v1,
                                           entry_ref_word(m, v, PHARMADEV_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_PHARMADEV_TABLE_SLOT, pharmadev_host_v1)
        else:
            route.companion(_PHARMADEV_TABLE_SLOT, pharmadev_device_v1)
        return route^
    if table == MCRISK_FN_ABI:
        var route = FunctionRoute(EntryRef(mcrisk_fn_entry_v1, entry_ref_word(m, v, MCRISK_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_MCRISK_TABLE_SLOT, mcrisk_host_v1)
        else:
            route.companion(_MCRISK_TABLE_SLOT, mcrisk_device_v1)
        return route^
    if table == OPTIMIZE_FN_ABI:
        var route = FunctionRoute(EntryRef(optimize_fn_entry_v1, entry_ref_word(m, v, OPTIMIZE_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_OPTIMIZE_TABLE_SLOT, optimize_table_host_v1)
        else:
            route.companion(_OPTIMIZE_TABLE_SLOT, optimize_table_device_v1)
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
    if table == INTEGRATE_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(
                EntryRef(integrate_fn_entry_v1[False], entry_ref_word(m, v, INTEGRATE_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(
                EntryRef(integrate_fn_entry_v1[True], entry_ref_word(m, v, INTEGRATE_FN_OPERATION_COUNT)))
    if table == DENSITY_FN_ABI:  # lane w805: a distribution given by its density, on the quadrature functions' columns
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(
                EntryRef(density_fn_entry_v1[False], entry_ref_word(m, v, DENSITY_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(
                EntryRef(density_fn_entry_v1[True], entry_ref_word(m, v, DENSITY_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no P3-F5 row for table '" + table + "'")
