# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of time series machine learning (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.tsml.functions.v1` (tsml/tsml_entry.mojo). The entry's steps run on the library's one column (tsml/run.mojo), so the row has
no companion. Wired in core/function_route_rows.mojo and in the split library's unit tsml (tools/ops/capi_units.json;
capi/split/unit_tsml.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from tsml.tsml_entry import TSML_ABI, TSML_OPERATION_COUNT, tsml_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_TSML_ROUTE_TABLES = "mojolearn.tsml.functions.v1"


def fn_tsml_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == TSML_ABI


def fn_tsml_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == TSML_ABI:
        return FunctionRoute(EntryRef(tsml_fn_entry_v1, entry_ref_word(m, v, TSML_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no tsml row for table '" + table + "'")
