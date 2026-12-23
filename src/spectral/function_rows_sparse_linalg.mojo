# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane w740 (2026-12-23; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.sparse.linalg.v1` (spectral/sparse_linalg_fn_entry.mojo), which answers the public functions
sparse.linalg.cg, bicgstab, bicg, cgs, tfqmr, qmr, gmres, lgmres, gcrotmk, minres, lsqr, lsmr, eigsh, eigs and svds
(core/schema/functions/sparse_linalg_solvers.json).

The entry runs on its column, named at compile time inside the entry (`sparse_linalg_fn_v1[DEVICE]`); its one companion
is the column's x_decomp table (x_decomp/seam_linalg.mojo, once per function plan), on which eigsh and svds take their
dense steps. Wired in core/function_route_rows.mojo and in the split library's cluster unit, which compiles the Lanczos
and the LOBPCG (tools/ops/capi_units.json; capi/split/unit_cluster.mojo). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from spectral.sparse_linalg_fn_entry import sparse_linalg_fn_v1, SL_FN_ABI, SL_FN_OPERATION_COUNT, SL_FN_XD
from x_decomp.seam_linalg import seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPARSE_LINALG_ROUTE_TABLES = "mojolearn.sparse.linalg.v1"


def fn_sparse_linalg_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SL_FN_ABI


def fn_sparse_linalg_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.sparse.linalg.v1` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SL_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var route = FunctionRoute(EntryRef(sparse_linalg_fn_v1[False], entry_ref_word(m, v, SL_FN_OPERATION_COUNT)))
            route.companion(SL_FN_XD, seam_xd_table())
            return route^
        else:
            var route = FunctionRoute(EntryRef(sparse_linalg_fn_v1[True], entry_ref_word(m, v, SL_FN_OPERATION_COUNT)))
            route.companion(SL_FN_XD, seam_xd_table())
            return route^
    raise Error("RuntimeError: mojolearn core: no sparse.linalg row for table '" + table + "'")
