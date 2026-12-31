# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the FP8 and FP4 formats (lane w950, 2026-12-26; core/function_route.mojo THE ROUTE ROWS): the
entry table `mojolearn.fp8.functions.v1` (gemm/operand_fn_entry.mojo; core/schema/functions/linalg_fp8.json: linalg.matmul_fp8,
matmul_fp16, matmul_fp4, to_fp8, from_fp8, to_mxfp8, from_mxfp8, to_mxfp4, from_mxfp4, quantize_int4, dequantize_int4,
matmul_int4, matmul_mxfp8, matmul_mxfp4, to_fp16, from_fp16, to_fp4 and from_fp4). ONE entry on every column, with
no companion: the entry calls its column's run directly. Wired in core/function_route_rows.mojo and in the split library's
`operands` unit, which holds nothing else (tools/ops/capi_units.json; capi/split/unit_operands.mojo): an edit of an operand
format rebuilds that unit and the reduced-format models' and no other. No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from gemm.operand_fn_entry import fp8_fn_entry_v1, FP8_FN_ABI, FP8_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_FP8_ROUTE_TABLES = "mojolearn.fp8.functions.v1"


def fn_fp8_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == FP8_FN_ABI


def fn_fp8_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.fp8.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == FP8_FN_ABI:
        return FunctionRoute(EntryRef(fp8_fn_entry_v1, entry_ref_word(m, v, FP8_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no fp8 row for table '" + table + "'")
