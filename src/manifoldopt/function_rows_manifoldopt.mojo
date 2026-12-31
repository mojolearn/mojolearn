# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.manifoldopt (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.manifoldopt.functions.v1` (manifoldopt/manifoldopt_entry.mojo; core/schema/functions/manifoldopt.json). One entry on every column,
which runs the units on the column's own device. Wired in core/function_route_rows.mojo and in the split library's unit
manifoldopt (tools/ops/capi_units.json; capi/split/unit_manifoldopt.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from manifoldopt.manifoldopt_entry import MO_FN_ABI, MO_FN_OPERATION_COUNT, manifoldopt_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MANIFOLDOPT_ROUTE_TABLES = "mojolearn.manifoldopt.functions.v1"


def fn_manifoldopt_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == MO_FN_ABI


def fn_manifoldopt_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.manifoldopt.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MO_FN_ABI:
        return FunctionRoute(EntryRef(manifoldopt_fn_entry_v1, entry_ref_word(m, v, MO_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no manifold optimization row for table '" + table + "'")
