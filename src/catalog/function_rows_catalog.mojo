# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.catalog (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.catalog.functions.v1` (catalog/catalog_entry.mojo; core/schema/functions/catalog.json). One entry on every column: it reads
data files. Wired in core/function_route_rows.mojo and in the split library's unit catalog (tools/ops/capi_units.json;
capi/split/unit_catalog.mojo). No state."""
from catalog.catalog_entry import CATALOG_FN_ABI, CATALOG_FN_OPERATION_COUNT, catalog_fn_entry_v1
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CATALOG_ROUTE_TABLES = "mojolearn.catalog.functions.v1"


def fn_catalog_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == CATALOG_FN_ABI


def fn_catalog_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.catalog.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CATALOG_FN_ABI:
        return FunctionRoute(EntryRef(catalog_fn_entry_v1, entry_ref_word(m, v, CATALOG_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no catalog row for table '" + table + "'")
