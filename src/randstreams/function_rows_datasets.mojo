# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w743 (2026-12-23; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.datasets.functions.v1` (randstreams/datasets_fn_entry.mojo), which answers scikit-learn's
`sklearn.datasets.make_*` generators (core/schema/functions/datasets.json).

THE COLUMN'S OWN INSTANCE (audit w743a): `datasets_fn_entry_v1[False]` on the CPU library, `[True]` on a GPU library,
whose launches run on that GPU. Wired into core/function_route_rows.mojo and the random unit (capi/split/unit_random.mojo;
tools/ops/capi_units.json). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from randstreams.datasets_fn_entry import datasets_fn_entry_v1, DATASETS_FN_ABI, DATASETS_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_DATASETS_ROUTE_TABLES = "mojolearn.datasets.functions.v1"


def fn_datasets_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == DATASETS_FN_ABI


def fn_datasets_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.datasets.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == DATASETS_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(
                EntryRef(datasets_fn_entry_v1[False], entry_ref_word(m, v, DATASETS_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(
                EntryRef(datasets_fn_entry_v1[True], entry_ref_word(m, v, DATASETS_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no datasets row for table '" + table + "'")
