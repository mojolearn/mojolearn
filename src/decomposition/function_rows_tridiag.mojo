# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane w530-t8 (2026-12-20; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.linalg.tridiag.v1` (decomposition/tridiag_fn_entry.mojo), which answers the public functions
linalg.eigh_tridiagonal and linalg.eigvalsh_tridiagonal (core/schema/functions/linalg.json).

The entry runs on its column, named at compile time inside the entry (`linalg_tridiag_fn_v1[DEVICE]`), so the row has
no companion: the CPU column's instance on the host library, the device one on a GPU library (`comptime if
MEMBER_ROUTE_COLUMN_HOST`; a host build never elaborates the device instance). Wired in core/function_route_rows.mojo
and in the split library's linalgfn unit (tools/ops/capi_units.json; capi/split/unit_linalgfn.mojo, since lane w981), a
unit that holds the bodies it runs (x_decomp/eigh_tridiag_cells.mojo, x_decomp/eigh_ops*.mojo). No state (a plan
holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from decomposition.tridiag_fn_entry import linalg_tridiag_fn_v1, TD_FN_ABI, TD_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_TRIDIAG_ROUTE_TABLES = "mojolearn.linalg.tridiag.v1"


def fn_tridiag_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == TD_FN_ABI


def fn_tridiag_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.linalg.tridiag.v1` on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == TD_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(linalg_tridiag_fn_v1[False], entry_ref_word(m, v, TD_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(linalg_tridiag_fn_v1[True], entry_ref_word(m, v, TD_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no linalg.tridiag row for table '" + table + "'")
