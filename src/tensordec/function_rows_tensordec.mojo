# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.tensor (lane w1362, 2026-12-31; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.tensor.functions.v1` (tensordec/tensordec_fn_entry.mojo; core/schema/functions/tensor.json). Its request begins as the linalg
table's, with the same three companions (decomposition/function_rows_linalg_matrix.mojo), which decide the column. Wired in
core/function_route_rows.mojo and in the split library's unit tensordec (tools/ops/capi_units.json; capi/split/unit_tensordec.mojo). No
state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from gemm.linalg_fn_entry import LINALG_FN_LIN, LINALG_FN_PKPD, LINALG_FN_XD
from pkpd.seam_pkpd import seam_pkpd_entry
from tensordec.tensordec_fn_entry import TF_ABI, TF_OPERATION_COUNT, tensor_fn_v1
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_TENSOR_ROUTE_TABLES = "mojolearn.tensor.functions.v1"


def fn_tensor_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == TF_ABI


def fn_tensor_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == TF_ABI:
        var route = FunctionRoute(EntryRef(tensor_fn_v1, entry_ref_word(m, v, TF_OPERATION_COUNT)))
        route.companion(LINALG_FN_LIN, seam_linalg_native())
        route.companion(LINALG_FN_XD, seam_xd_table())
        route.companion(LINALG_FN_PKPD, seam_pkpd_entry())
        return route^
    raise Error("RuntimeError: mojolearn core: no tensor row for table '" + table + "'")
