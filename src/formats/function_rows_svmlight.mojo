# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the svmlight reader and writer (lane w818, 2026-12-24; core/function_route.mojo THE ROUTE
ROWS): the entry table `mojolearn.svmlight.functions.v1` (formats/svmlight_entry.mojo; core/schema/functions/
datasets_svmlight.json). ONE host entry on every column: a file is host bytes. Wired in core/function_route_rows.mojo and
in the split library's formats unit (tools/ops/capi_units.json; capi/split/unit_formats.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from formats.svmlight_entry import svmlight_fn_entry_v1, SVMLIGHT_FN_ABI, SVMLIGHT_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SVMLIGHT_ROUTE_TABLES = "mojolearn.svmlight.functions.v1"


def fn_svmlight_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SVMLIGHT_FN_ABI


def fn_svmlight_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.svmlight.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SVMLIGHT_FN_ABI:
        return FunctionRoute(EntryRef(svmlight_fn_entry_v1, entry_ref_word(m, v, SVMLIGHT_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no svmlight row for table '" + table + "'")
