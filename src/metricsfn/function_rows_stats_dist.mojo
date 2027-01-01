# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route row of the distributions' summaries (core/function_route.mojo THE ROUTE ROWS) of the first range of the laws
(lane w822, 2026-12-24; core/law_ranges.mojo, metricsfn/dist_row.mojo):

  mojolearn.stats.distributions.v1    core/stats_dist_entry.mojo (lane w705b): the distributions' mean, var, std,
                                      median, support, interval, stats, moment, entropy, expect and rvs, the companion
                                      at address 7 (core/stats_dist_host.mojo, core/stats_dist_device.mojo)

No state (a plan holds the row it returns); once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.law_further import FurtherLaws
from core.law_moments_further import FurtherMoments
from core.law_ranges import LAW_RANGE_FIRST
from core.law_six import SixLaws
from core.stats_dist_entry import STATS_DIST_ABI
from metricsfn.dist_row import dist_row

#: the tables this file routes, for the refusal's words (one line)
comptime FN_STATS_DIST_ROUTE_TABLES = "mojolearn.stats.distributions.v1"


def fn_stats_dist_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == STATS_DIST_ABI


def fn_stats_dist_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    if table == STATS_DIST_ABI:
        return dist_row[LAW_RANGE_FIRST, SixLaws, FurtherLaws, FurtherMoments, ""]()
    raise Error("RuntimeError: mojolearn core: no distribution row for table '" + table + "'")
