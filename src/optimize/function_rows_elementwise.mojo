# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route row of scipy.optimize.elementwise (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.optimize.elementwise.v1` (optimize/elementwise_entry.mojo; core/schema/functions/optimize_elementwise.json). One entry
on every column, which runs the elements on the column's own device. Wired in core/function_route_rows.mojo and in the split
library's unit elementwise (tools/ops/capi_units.json; capi/split/unit_elementwise.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from optimize.elementwise_entry import EW_FN_ABI, EW_FN_OPERATION_COUNT, elementwise_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ELEMENTWISE_ROUTE_TABLES = "mojolearn.optimize.elementwise.v1"


def fn_elementwise_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == EW_FN_ABI


def fn_elementwise_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.optimize.elementwise.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == EW_FN_ABI:
        return FunctionRoute(EntryRef(elementwise_fn_entry_v1, entry_ref_word(m, v, EW_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no elementwise search row for table '" + table + "'")
