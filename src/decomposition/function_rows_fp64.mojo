# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the binary64 product (lane w970, 2026-12-27; core/function_route.mojo THE ROUTE ROWS): the
entry table `mojolearn.fp64.functions.v1` (gemm/fp64_fn_entry.mojo; core/schema/functions/linalg_fp64.json:
linalg.matmul_fp64). ONE entry on every column, with no companion: the entry calls its column's run directly. Wired in
core/function_route_rows.mojo and in the split library's fpsixfour unit, which holds nothing else
(tools/ops/capi_units.json; capi/split/unit_fpsixfour.mojo: a unit name holds letters only): an edit of the float64
words or of their software arithmetic rebuilds that unit and no unit of the float32 product or of the reduced operand
formats. No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from gemm.fp64_fn_entry import fp64_fn_entry_v1, FP64_FN_ABI, FP64_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_FP64_ROUTE_TABLES = "mojolearn.fp64.functions.v1"


def fn_fp64_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == FP64_FN_ABI


def fn_fp64_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.fp64.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == FP64_FN_ABI:
        return FunctionRoute(EntryRef(fp64_fn_entry_v1, entry_ref_word(m, v, FP64_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no fp64 row for table '" + table + "'")
