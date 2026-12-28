# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane w729 (2026-12-23; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.linalg.eig.v1` (decomposition/eig_general_fn_entry.mojo), which answers the public functions linalg.eig,
eigvals, schur and hessenberg (core/schema/functions/linalg.json).

The entry runs on its column, named at compile time inside the entry (`linalg_eig_fn_v1[DEVICE]`), so the row has no
companion, as linalg.eigh_tridiagonal's (decomposition/function_rows_tridiag.mojo). Wired in
core/function_route_rows.mojo and in the split library's linalgfn unit (tools/ops/capi_units.json;
capi/split/unit_linalgfn.mojo, since lane w981). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from decomposition.eig_general_fn_entry import linalg_eig_fn_v1, GE_FN_ABI, GE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_EIG_GENERAL_ROUTE_TABLES = "mojolearn.linalg.eig.v1"


def fn_eig_general_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == GE_FN_ABI


def fn_eig_general_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.linalg.eig.v1` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == GE_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(linalg_eig_fn_v1[False], entry_ref_word(m, v, GE_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(linalg_eig_fn_v1[True], entry_ref_word(m, v, GE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no linalg.eig row for table '" + table + "'")
