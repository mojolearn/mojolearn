# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w818 (2026-12-24; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.utils.functions.v1` (x_prep/utils_fn_entry.mojo), scikit-learn's numerical utilities (core/schema/functions/
utils.json, utils_extmath.json, utils_sparsefuncs.json, metrics_reduced.json).

ONE core entry for both columns, as the plain-array quantiles' (x_prep/function_rows_order_stats.mojo): its programs run
on this library's x_prep route. Wired in core/function_route_rows.mojo and in the split library's metricsfn unit
(tools/ops/capi_units.json; capi/split/unit_metricsfn.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_prep.utils_fn_entry import utils_fn_entry_v1, UTILS_FN_ABI, UTILS_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_UTILS_ROUTE_TABLES = "mojolearn.utils.functions.v1"


def fn_utils_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == UTILS_FN_ABI


def fn_utils_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.utils.functions.v1` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == UTILS_FN_ABI:
        return FunctionRoute(EntryRef(utils_fn_entry_v1, entry_ref_word(m, v, UTILS_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no utilities row for table '" + table + "'")
