# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.bayesopt (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.bayesopt.functions.v1`
(bayesopt/bayesopt_fn_entry.mojo; core/schema/functions/bayesopt.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit bayesopt (tools/ops/capi_units.json; capi/split/unit_bayesopt.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from bayesopt.bayesopt_fn_entry import BO_FN_ABI, BO_FN_OPERATION_COUNT, bayesopt_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_BAYESOPT_ROUTE_TABLES = "mojolearn.bayesopt.functions.v1"


def fn_bayesopt_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == BO_FN_ABI


def fn_bayesopt_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.bayesopt.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == BO_FN_ABI:
        return FunctionRoute(EntryRef(bayesopt_fn_entry_v1, entry_ref_word(m, v, BO_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no Bayesian optimization row for table '" + table + "'")
