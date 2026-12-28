# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The function route row of lane w786 (2026-12-23; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.sparse.direct.v1` (decomposition/sparse_direct_fn_entry.mojo), which answers the public functions
sparse.linalg.spsolve, splu, spilu, factorized, splu_solve, spsolve_triangular, inv, expm, norm, onenormest,
is_sptriangular, spbandwidth and matrix_power (core/schema/functions/sparse_linalg_direct.json).

The entry runs on its column, named at compile time inside the entry (`sparse_direct_fn_v1[DEVICE]`); its companions are
the column's linalg, x_decomp and pkpd tables, on which expm of a dense array runs linalg.expm's body (once per function
plan). Wired in core/function_route_rows.mojo and in the split library's linalgfn unit, which
holds the words and the context it runs on (tools/ops/capi_units.json; capi/split/unit_linalgfn.mojo, since lane w981). No state (a
plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from decomposition.sparse_direct_fn_entry import (
    SD_ABI, SD_LIN, SD_OPERATION_COUNT, SD_PKPD, SD_XD, sparse_direct_fn_v1,
)
from pkpd.seam_pkpd import seam_pkpd_entry
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPARSE_DIRECT_ROUTE_TABLES = "mojolearn.sparse.direct.v1"


def fn_sparse_direct_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SD_ABI


def fn_sparse_direct_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.sparse.direct.v1` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SD_ABI:
        var word = entry_ref_word(m, v, SD_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _with_tables(FunctionRoute(EntryRef(sparse_direct_fn_v1[False], word)))
        else:
            return _with_tables(FunctionRoute(EntryRef(sparse_direct_fn_v1[True], word)))
    raise Error("RuntimeError: mojolearn core: no sparse direct row for table '" + table + "'")


def _with_tables(var route: FunctionRoute) raises -> FunctionRoute:
    """The column's own linalg, x_decomp and pkpd tables."""
    route.companion(SD_LIN, seam_linalg_native())
    route.companion(SD_XD, seam_xd_table())
    route.companion(SD_PKPD, seam_pkpd_entry())
    return route^
