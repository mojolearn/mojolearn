# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of scipy.spatial.transform (lane w1000, 2026-12-28; core/function_route.mojo THE ROUTE ROWS): the
entry table `mojolearn.rotation.functions.v1` (astro/rotation_entry.mojo; core/schema/functions/spatial_transform.json). One
entry on every column: its steps run on the column's device (astro/rotation_run.mojo). Wired in core/function_route_rows.mojo
and in the split library's unit rotations (tools/ops/capi_units.json; capi/split/unit_rotations.mojo), apart from the astro
table of the stats unit, whose float32 kernels this code does not read. No state."""
from astro.rotation_entry import rotation_fn_entry_v1, ROTATION_FN_ABI, ROTATION_FN_OPERATION_COUNT
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ROTATION_ROUTE_TABLES = "mojolearn.rotation.functions.v1"


def fn_rotation_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == ROTATION_FN_ABI


def fn_rotation_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.rotation.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == ROTATION_FN_ABI:
        return FunctionRoute(EntryRef(rotation_fn_entry_v1, entry_ref_word(m, v, ROTATION_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no rotation row for table '" + table + "'")
