# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.bandits (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.bandits.functions.v1`
(bandits/bandits_fn_entry.mojo; core/schema/functions/bandits.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit bandits (tools/ops/capi_units.json; capi/split/unit_bandits.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from bandits.bandits_fn_entry import BD_FN_ABI, BD_FN_OPERATION_COUNT, bandits_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_BANDITS_ROUTE_TABLES = "mojolearn.bandits.functions.v1"


def fn_bandits_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == BD_FN_ABI


def fn_bandits_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.bandits.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == BD_FN_ABI:
        return FunctionRoute(EntryRef(bandits_fn_entry_v1, entry_ref_word(m, v, BD_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no bandits row for table '" + table + "'")
