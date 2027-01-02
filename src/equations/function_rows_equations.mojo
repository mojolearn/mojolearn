# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of mojolearn.integrate's equation systems (core/function_route.mojo THE ROUTE ROWS): the entry tables
`mojolearn.integrate.equations.v1` (equations/equations_entry.mojo; core/schema/functions/integrate_equations.json) and
`mojolearn.integrate.estimate.v1` (equations/estimate_entry.mojo; core/schema/functions/integrate_estimate.json). One entry each on every column.
Wired in core/function_route_rows.mojo and in the split library's unit equations (tools/ops/capi_units.json; capi/split/unit_equations.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from equations.equations_entry import EQ_FN_ABI, EQ_FN_OPERATION_COUNT, equations_fn_entry_v1
from equations.estimate_entry import ES_FN_ABI, ES_FN_OPERATION_COUNT, estimate_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_EQUATIONS_ROUTE_TABLES = "mojolearn.integrate.equations.v1, mojolearn.integrate.estimate.v1"


def fn_equations_route_serves(table: String) -> Bool:
    """Two compares; no state."""
    return table == EQ_FN_ABI or table == ES_FN_ABI


def fn_equations_route(table: String) raises -> FunctionRoute:
    """The row of one of the two tables (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == EQ_FN_ABI:
        return FunctionRoute(EntryRef(equations_fn_entry_v1, entry_ref_word(m, v, EQ_FN_OPERATION_COUNT)))
    if table == ES_FN_ABI:
        return FunctionRoute(EntryRef(estimate_fn_entry_v1, entry_ref_word(m, v, ES_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no equation systems row for table '" + table + "'")
