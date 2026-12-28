# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the sparse constructors (lane w1000, 2026-12-28; core/function_route.mojo THE ROUTE ROWS): the
entry table `mojolearn.sparse_make.functions.v1` (formats/sparse_make_entry.mojo; core/schema/functions/
sparse_construct.json). One entry on every column: its steps run on the column's device (formats/sparse_make_run.mojo).
Wired in core/function_route_rows.mojo and in the split library's unit sparsemake (tools/ops/capi_units.json;
capi/split/unit_sparsemake.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from formats.sparse_make_entry import sparse_make_fn_entry_v1, SPARSE_MAKE_FN_ABI, SPARSE_MAKE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPARSE_MAKE_ROUTE_TABLES = "mojolearn.sparse_make.functions.v1"


def fn_sparse_make_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SPARSE_MAKE_FN_ABI


def fn_sparse_make_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.sparse_make.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SPARSE_MAKE_FN_ABI:
        return FunctionRoute(EntryRef(sparse_make_fn_entry_v1, entry_ref_word(m, v, SPARSE_MAKE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no sparse constructors' row for table '" + table + "'")
