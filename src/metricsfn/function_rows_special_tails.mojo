# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route row of the tail functions (lane w530-t2, 2026-12-20; core/function_route.mojo THE ROUTE ROWS): one
entry table (the distributions' summaries and objects: metricsfn/function_rows_stats_dist.mojo).

  mojolearn.special.tails.v1          core/special_tails_entry.mojo: scipy.special's distribution tails and
                                      scipy.stats.norm / t / chi2 / f / beta / gamma's densities, tails and quantiles
                                      (lane w731: seven discrete ones', lane w745: 36 further continuous ones'),
                                      with THIS column's compute entry as its companion at address 6
                                      (core/special_tails_host.mojo `special_tails_host_v1` on the CPU column,
                                      core/special_tails_device.mojo `special_tails_device_v1` on a GPU column)

No state (a plan holds the row it returns); once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.special_tails_entry import special_tails_fn_entry_v1, SPECIAL_TAILS_ABI, SPECIAL_TAILS_OPERATION_COUNT
from core.special_tails_host import special_tails_host_v1
from core.special_tails_device import special_tails_device_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPECIAL_TAILS_ROUTE_TABLES = "mojolearn.special.tails.v1"

#: the compute entry's address slot of the request (THE REQUEST of core/special_tails_entry.mojo)
comptime _COMPUTE_SLOT = 6


def fn_special_tails_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SPECIAL_TAILS_ABI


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
    raise Error("RuntimeError: mojolearn core: no special tails row for table '" + table + "'")
