# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route row of the tail functions of the second range of the laws (lane w822, 2026-12-24; core/law_ranges.mojo,
metricsfn/tails_row.mojo): core/contin_laws.mojo's 56 from alpha to wrapcauchy. No state."""
from core.function_route_type import FunctionRoute
from core.dist_method_loop import NoTeam
from core.law_maps import MapsOf
from core.law_maps_first import FirstMaps
from core.law_maps_more import MoreMaps
from core.law_ranges import LAW_RANGE_FURTHER
from core.special_tails_entry import SPECIAL_TAILS_FURTHER_ABI
from metricsfn.tails_row import tails_row

#: the tables this file routes, for the refusal's words (one line)
comptime FN_TAILS_FURTHER_ROUTE_TABLES = "mojolearn.special.tails.further.v1"


def fn_tails_further_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SPECIAL_TAILS_FURTHER_ABI


def fn_tails_further_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    if table == SPECIAL_TAILS_FURTHER_ABI:
        return tails_row[LAW_RANGE_FURTHER, MapsOf[FirstMaps], MapsOf[MoreMaps], NoTeam, ""]()
    raise Error("RuntimeError: mojolearn core: no special tails row for table '" + table + "'")
