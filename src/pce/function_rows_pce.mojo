# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of polynomial chaos expansions (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.pce.functions.v1` (pce/pce_fn_entry.mojo; core/schema/functions/pce.json). The entry runs its own kernels on the column it
is named for at compile time; the companion is this column's compute entry of the distribution objects, asked of the unit that holds
the laws (core/seam_law_objects.mojo). Wired in core/function_route_rows.mojo and in the split library's unit pce
(tools/ops/capi_units.json; capi/split/unit_pce.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.seam_law_objects import seam_law_objects_device, seam_law_objects_host
from pce.pce_fn_entry import PF_ABI, PF_LAWS, PF_OPERATION_COUNT, pce_fn_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_PCE_ROUTE_TABLES = "mojolearn.pce.functions.v1"


def fn_pce_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == PF_ABI


def fn_pce_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PF_ABI:
        var word = entry_ref_word(m, v, PF_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var route = FunctionRoute(EntryRef(pce_fn_v1[False], word))
            route.companion(PF_LAWS, seam_law_objects_host())
            return route^
        else:
            var route = FunctionRoute(EntryRef(pce_fn_v1[True], word))
            route.companion(PF_LAWS, seam_law_objects_device())
            return route^
    raise Error("RuntimeError: mojolearn core: no polynomial chaos row for table '" + table + "'")
