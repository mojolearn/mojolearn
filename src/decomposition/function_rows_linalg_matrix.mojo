# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane w746 (2026-12-23; core/function_route.mojo THE ROUTE ROWS): two entry tables of
`mojolearn.linalg`.

  mojolearn.linalg.matrix.v1      decomposition/matrix_fn_entry.mojo `linalg_matrix_fn_v1[DEVICE]`: the matrix functions,
                                  the matrix equations, the generalized Schur form and the composed factorizations. Its
                                  request is the linalg table's, with the same three companions (function_rows_f3a.mojo)
  mojolearn.linalg.structured.v1  decomposition/structured_fn_entry.mojo `linalg_structured_fn_v1[DEVICE]`: the structured
                                  solves, the QR updates, the special matrices and the structure tests; no companion

Wired in core/function_route_rows.mojo and in the split library's linalgfn unit (tools/ops/capi_units.json;
capi/split/unit_linalgfn.mojo, since lane w981). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from decomposition.matrix_fn_entry import linalg_matrix_fn_v1, MX_ABI, MX_OPERATION_COUNT
from decomposition.structured_fn_entry import linalg_structured_fn_v1, SF_ABI, SF_OPERATION_COUNT
from gemm.linalg_fn_entry import LINALG_FN_LIN, LINALG_FN_PKPD, LINALG_FN_XD
from pkpd.seam_pkpd import seam_pkpd_entry
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_LINALG_MATRIX_ROUTE_TABLES = "mojolearn.linalg.matrix.v1, mojolearn.linalg.structured.v1"


def fn_linalg_matrix_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == MX_ABI or table == SF_ABI


def fn_linalg_matrix_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SF_ABI:
        var word = entry_ref_word(m, v, SF_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(linalg_structured_fn_v1[False], word))
        else:
            return FunctionRoute(EntryRef(linalg_structured_fn_v1[True], word))
    if table == MX_ABI:
        var word = entry_ref_word(m, v, MX_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _with_tables(FunctionRoute(EntryRef(linalg_matrix_fn_v1[False], word)))
        else:
            return _with_tables(FunctionRoute(EntryRef(linalg_matrix_fn_v1[True], word)))
    raise Error("RuntimeError: mojolearn core: no linalg matrix row for table '" + table + "'")


def _with_tables(var route: FunctionRoute) raises -> FunctionRoute:
    """The column's own linalg, x_decomp and pkpd tables, as the linalg row names them."""
    route.companion(LINALG_FN_LIN, seam_linalg_native())
    route.companion(LINALG_FN_XD, seam_xd_table())
    route.companion(LINALG_FN_PKPD, seam_pkpd_entry())
    return route^
