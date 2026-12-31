# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the sparse matrix types (lane w1238, 2026-12-31; core/function_route.mojo THE ROUTE ROWS): the entry
table `mojolearn.sparse.arrays.v1` (sparse/array_entry.mojo; core/schema/functions/sparse_arrays.json). The entry runs its own steps
on the column it is named for at compile time, so the row has no companion. Wired in core/function_route_rows.mojo and in the
split library's unit sparsearrays (tools/ops/capi_units.json; capi/split/unit_sparsearrays.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from sparse.array_entry import AF_ABI, AF_OPERATION_COUNT, sparse_arrays_fn_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SPARSE_ARRAYS_ROUTE_TABLES = "mojolearn.sparse.arrays.v1"


def fn_sparse_arrays_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == AF_ABI


def fn_sparse_arrays_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == AF_ABI:
        var word = entry_ref_word(m, v, AF_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(sparse_arrays_fn_v1[False], word))
        else:
            return FunctionRoute(EntryRef(sparse_arrays_fn_v1[True], word))
    raise Error("RuntimeError: mojolearn core: no sparse matrix types' row for table '" + table + "'")
