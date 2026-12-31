# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.odr (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.odr.functions.v1`
(odr/odr_fn_entry.mojo; core/schema/functions/odr.json). One entry on every column, which runs the observations on the column's own device.
Wired in core/function_route_rows.mojo and in the split library's unit odr (tools/ops/capi_units.json; capi/split/unit_odr.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from odr.odr_fn_entry import ODR_FN_ABI, ODR_FN_OPERATION_COUNT, odr_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ODR_ROUTE_TABLES = "mojolearn.odr.functions.v1"


def fn_odr_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == ODR_FN_ABI


def fn_odr_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.odr.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == ODR_FN_ABI:
        return FunctionRoute(EntryRef(odr_fn_entry_v1, entry_ref_word(m, v, ODR_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no orthogonal distance regression row for table '" + table + "'")
