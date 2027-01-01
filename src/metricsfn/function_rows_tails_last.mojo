# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route row of the tail functions of the last range of the laws (lane w822, 2026-12-24; core/law_ranges.mojo,
metricsfn/tails_row.mojo): the discrete laws after the first seven, and the laws whose tails are an integral. No state."""
from core.function_route_type import FunctionRoute
from core.law_last import LastLaws
from core.law_later import LATER_LAW_NAMES
from core.law_ranges import LAW_RANGE_LAST
from core.special_tails_entry import SPECIAL_TAILS_LAST_ABI
from core.special_tails_range import BlockRange
from metricsfn.tails_row import tails_row

#: the tables this file routes, for the refusal's words (one line)
comptime FN_TAILS_LAST_ROUTE_TABLES = "mojolearn.special.tails.last.v1"


def fn_tails_last_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SPECIAL_TAILS_LAST_ABI


def fn_tails_last_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    if table == SPECIAL_TAILS_LAST_ABI:
        return tails_row[LAW_RANGE_LAST, LastLaws, LastLaws, BlockRange, LATER_LAW_NAMES]()
    raise Error("RuntimeError: mojolearn core: no special tails row for table '" + table + "'")
