# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route rows of the distributions (lane w530-t2, 2026-12-20; core/function_route.mojo THE ROUTE ROWS): two
entry tables.

  mojolearn.special.tails.v1          core/special_tails_entry.mojo: scipy.special's distribution tails and
                                      scipy.stats.norm / t / chi2 / f / beta / gamma's densities, tails and quantiles
                                      (lane w731: seven discrete ones', lane w745: 36 further continuous ones'),
                                      with THIS column's compute entry as its companion at address 6
                                      (core/special_tails_host.mojo `special_tails_host_v1` on the CPU column,
                                      core/special_tails_device.mojo `special_tails_device_v1` on a GPU column)
  mojolearn.stats.distributions.v1    core/stats_dist_entry.mojo (lane w705b): the same distributions' mean, var, std,
                                      median, support, interval, stats, moment, entropy, expect and rvs, the companion
                                      at address 7 (core/stats_dist_host.mojo, core/stats_dist_device.mojo)
  mojolearn.stats.objects.v1          core/dist_law_entry.mojo (lane w805): the distribution objects (Normal, Mixture,
                                      truncate, rv_histogram ..), the companion at address 7 (core/dist_law_host.mojo,
                                      core/dist_law_device.mojo)

No state (a plan holds the row it returns); once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.special_tails_entry import special_tails_fn_entry_v1, SPECIAL_TAILS_ABI, SPECIAL_TAILS_OPERATION_COUNT
from core.special_tails_host import special_tails_host_v1
from core.special_tails_device import special_tails_device_v1
from core.stats_dist_entry import stats_dist_fn_entry_v1, STATS_DIST_ABI, STATS_DIST_OPERATION_COUNT
from core.stats_dist_host import stats_dist_host_v1
from core.stats_dist_device import stats_dist_device_v1
from core.dist_law_entry import dist_law_fn_entry_v1, LAW_FN_ABI, LAW_FN_OPERATION_COUNT
from core.dist_law_host import dist_law_host_v1
from core.dist_law_device import dist_law_device_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPECIAL_TAILS_ROUTE_TABLES = "mojolearn.special.tails.v1, mojolearn.stats.distributions.v1, mojolearn.stats.objects.v1"

#: the compute entry's address slot of each request (THE REQUEST of core/special_tails_entry.mojo and
#: core/stats_dist_entry.mojo)
comptime _COMPUTE_SLOT = 6
comptime _DIST_COMPUTE_SLOT = 7


def fn_special_tails_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == SPECIAL_TAILS_ABI or table == STATS_DIST_ABI or table == LAW_FN_ABI


def fn_special_tails_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SPECIAL_TAILS_ABI:
        var route = FunctionRoute(EntryRef(special_tails_fn_entry_v1, entry_ref_word(m, v, SPECIAL_TAILS_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_COMPUTE_SLOT, special_tails_host_v1)
        else:
            route.companion(_COMPUTE_SLOT, special_tails_device_v1)
        return route^
    if table == STATS_DIST_ABI:
        var route = FunctionRoute(EntryRef(stats_dist_fn_entry_v1, entry_ref_word(m, v, STATS_DIST_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_DIST_COMPUTE_SLOT, stats_dist_host_v1)
        else:
            route.companion(_DIST_COMPUTE_SLOT, stats_dist_device_v1)
        return route^
    if table == LAW_FN_ABI:
        var route = FunctionRoute(EntryRef(dist_law_fn_entry_v1, entry_ref_word(m, v, LAW_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_DIST_COMPUTE_SLOT, dist_law_host_v1)
        else:
            route.companion(_DIST_COMPUTE_SLOT, dist_law_device_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no special tails row for table '" + table + "'")
