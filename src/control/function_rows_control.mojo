# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of mojolearn.control (core/function_route.mojo THE ROUTE ROWS): the entry tables `mojolearn.control.linear.v1`
(control/linear_fn_entry.mojo; core/schema/functions/control.json), whose companion is the column's linear algebra table, and
`mojolearn.control.trajectory.v1` (control/traj_fn_entry.mojo; core/schema/functions/control_trajectory.json). One entry each on every column.
Wired in core/function_route_rows.mojo and in the split library's unit control (tools/ops/capi_units.json; capi/split/unit_control.mojo).
No state."""
from control.linear_fn_entry import LIN_FN_ABI, LIN_FN_OPERATION_COUNT, lin_fn_entry_v1
from control.traj_fn_entry import TRAJ_FN_ABI, TRAJ_FN_OPERATION_COUNT, traj_fn_entry_v1
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from gemm.linalg_fn_entry import LINALG_FN_XD
from x_decomp.seam_linalg import seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CONTROL_ROUTE_TABLES = "mojolearn.control.linear.v1, mojolearn.control.trajectory.v1"


def fn_control_route_serves(table: String) -> Bool:
    """Two compares; no state."""
    return table == LIN_FN_ABI or table == TRAJ_FN_ABI


def fn_control_route(table: String) raises -> FunctionRoute:
    """The row of `table` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == LIN_FN_ABI:
        var route = FunctionRoute(EntryRef(lin_fn_entry_v1, entry_ref_word(m, v, LIN_FN_OPERATION_COUNT)))
        route.companion(LINALG_FN_XD, seam_xd_table())
        return route^
    if table == TRAJ_FN_ABI:
        return FunctionRoute(EntryRef(traj_fn_entry_v1, entry_ref_word(m, v, TRAJ_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no control row for table '" + table + "'")
