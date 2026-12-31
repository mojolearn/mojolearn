# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.stats.sampling (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.stats.sampling.v1` (sampling/sampling_entry.mojo; core/schema/functions/stats_sampling.json). One entry on every column; the
companion is this column's compute entry of the distribution objects, asked of the unit that holds the laws (core/seam_law_objects.mojo).
Wired in core/function_route_rows.mojo and in the split library's unit sampling (tools/ops/capi_units.json;
capi/split/unit_sampling.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.seam_law_objects import seam_law_objects_device, seam_law_objects_host
from sampling.sampling_entry import SAMPLING_FN_ABI, SAMPLING_FN_LAW_SLOT, SAMPLING_FN_OPERATION_COUNT, sampling_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SAMPLING_ROUTE_TABLES = "mojolearn.stats.sampling.v1"


def fn_sampling_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SAMPLING_FN_ABI


def fn_sampling_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.stats.sampling.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SAMPLING_FN_ABI:
        var route = FunctionRoute(EntryRef(sampling_fn_entry_v1, entry_ref_word(m, v, SAMPLING_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(SAMPLING_FN_LAW_SLOT, seam_law_objects_host())
        else:
            route.companion(SAMPLING_FN_LAW_SLOT, seam_law_objects_device())
        return route^
    raise Error("RuntimeError: mojolearn core: no sampler row for table '" + table + "'")
