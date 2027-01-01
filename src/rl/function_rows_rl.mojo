# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.rl (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.rl.functions.v1`
(rl/rl_fn_entry.mojo; core/schema/functions/rl.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit rl (tools/ops/capi_units.json; capi/split/unit_rl.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from rl.rl_fn_entry import RL_FN_ABI, RL_FN_OPERATION_COUNT, rl_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_RL_ROUTE_TABLES = "mojolearn.rl.functions.v1"


def fn_rl_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == RL_FN_ABI


def fn_rl_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.rl.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == RL_FN_ABI:
        return FunctionRoute(EntryRef(rl_fn_entry_v1, entry_ref_word(m, v, RL_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no rl row for table '" + table + "'")
