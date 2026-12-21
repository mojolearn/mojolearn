# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w550-a4 (2026-12-20; core/function_route.mojo THE ROUTE ROWS): the orthogonal
matching pursuit functions' typed entry.

  mojolearn.linear_model.omp.v1  x_linear/linext_fn_entry.mojo `linext_fn_entry_v1[DEVICE]` (orthogonal_mp,
                                 orthogonal_mp_gram: 2 ops), the column's instance named at compile time (False on the
                                 CPU library, True on a GPU library), no companion: the entry's launches are its own
                                 (x_linear/linext_host.mojo, x_linear/linext_device.mojo)

Unit `linear` of tools/ops/capi_units.json holds this file (the x_linear family's unit), beside the LinearExt member's
rows (x_linear/member_route_rows_linext.mojo), whose fits the entry's drivers are. No state (a plan holds the row it
returns). Once per function per process (at its plan)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_linear.linext_fn_entry import linext_fn_entry_v1, OMPF_ABI, OMPF_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_LINEXT_ROUTE_TABLES = "mojolearn.linear_model.omp.v1"


def fn_linext_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == OMPF_ABI


def fn_linext_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == OMPF_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(linext_fn_entry_v1[False], entry_ref_word(m, v, OMPF_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(linext_fn_entry_v1[True], entry_ref_word(m, v, OMPF_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no orthogonal matching pursuit function row for table '" + table + "'")
