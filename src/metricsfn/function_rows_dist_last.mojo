# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route row of the distributions' summaries of the last range of the laws (lane w822, 2026-12-24;
core/law_ranges.mojo, metricsfn/dist_row.mojo): the discrete laws after the first seven, and the laws whose tails are an
integral. No state."""
from core.function_route_type import FunctionRoute
from core.law_last import LastLaws
from core.law_later import LATER_LAW_NAMES
from core.law_moments_last import LastMoments
from core.law_ranges import LAW_RANGE_LAST
from core.stats_dist_entry import STATS_DIST_LAST_ABI
from metricsfn.dist_row import dist_row

#: the tables this file routes, for the refusal's words (one line)
comptime FN_DIST_LAST_ROUTE_TABLES = "mojolearn.stats.distributions.last.v1"


def fn_dist_last_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == STATS_DIST_LAST_ABI


def fn_dist_last_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    if table == STATS_DIST_LAST_ABI:
        return dist_row[LAW_RANGE_LAST, LastLaws, LastLaws, LastMoments, LATER_LAW_NAMES]()
    raise Error("RuntimeError: mojolearn core: no distribution row for table '" + table + "'")
