# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w530-t3 (2026-12-20; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.spatial.distance.v1` (spatial/distance_fn_entry.mojo), which answers SciPy's `spatial.distance.cdist`,
`pdist`, `squareform` and scikit-learn's `metrics.pairwise_distances` family (core/schema/functions/spatial.json,
metrics_pairwise.json).

The entry runs its own kernels on the column it is named for at compile time (`distance_fn_v1[DEVICE]`), so the row
has no companion: the CPU column's instance on the host library, the device one on a GPU library
(`comptime if MEMBER_ROUTE_COLUMN_HOST`; a host build never elaborates the device instance). Wired into
core/function_route_rows.mojo and the stats unit (capi/split/unit_stats.mojo; tools/ops/capi_units.json). No state (a
plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from spatial.distance_fn_entry import distance_fn_v1, DISTANCE_FN_ABI, DISTANCE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_DISTANCE_ROUTE_TABLES = "mojolearn.spatial.distance.v1"


def fn_distance_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == DISTANCE_FN_ABI


def fn_distance_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.spatial.distance.v1` on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == DISTANCE_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(distance_fn_v1[False], entry_ref_word(m, v, DISTANCE_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(distance_fn_v1[True], entry_ref_word(m, v, DISTANCE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no distance row for table '" + table + "'")
