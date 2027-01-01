# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route row of the tail functions (lane w530-t2, 2026-12-20; core/function_route.mojo THE ROUTE ROWS) of the first
range of the laws (core/law_ranges.mojo; metricsfn/tails_row.mojo):

  mojolearn.special.tails.v1          core/special_tails_entry.mojo: scipy.special's distribution tails and the densities,
                                      tails and quantiles of scipy.stats.norm .. gamma, the seven first discrete
                                      distributions and the 36 of core/contin_d64.mojo, with THIS column's compute entry
                                      as its companion at address 6 (core/special_tails_host.mojo on the CPU column,
                                      core/special_tails_device.mojo on a GPU column)

No state (a plan holds the row it returns); once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.dist_method_loop import NoTeam
from core.law_further import FurtherLaws
from core.law_ranges import LAW_RANGE_FIRST
from core.law_six import SixLaws
from core.special_tails_entry import SPECIAL_TAILS_ABI
from metricsfn.tails_row import tails_row

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPECIAL_TAILS_ROUTE_TABLES = "mojolearn.special.tails.v1"


def fn_special_tails_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SPECIAL_TAILS_ABI


def fn_special_tails_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    if table == SPECIAL_TAILS_ABI:
        return tails_row[LAW_RANGE_FIRST, SixLaws, FurtherLaws, NoTeam, ""]()
    raise Error("RuntimeError: mojolearn core: no special tails row for table '" + table + "'")
