# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.moo (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.moo.functions.v1`
(moo/moo_fn_entry.mojo; core/schema/functions/moo.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit moo (tools/ops/capi_units.json; capi/split/unit_moo.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from moo.moo_fn_entry import MOO_FN_ABI, MOO_FN_OPERATION_COUNT, moo_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MOO_ROUTE_TABLES = "mojolearn.moo.functions.v1"


def fn_moo_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == MOO_FN_ABI


def fn_moo_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.moo.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MOO_FN_ABI:
        return FunctionRoute(EntryRef(moo_fn_entry_v1, entry_ref_word(m, v, MOO_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no multi-objective optimization row for table '" + table + "'")
