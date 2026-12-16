# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F8 FN-MSEL (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the
model-selection typed function entry `mojolearn.msel.functions.v1` (core/msel_fn_entry.mojo: default_folds,
train_test_split, check_cv, get_scorer, get_scorer_names, split_descriptor). ONE core entry for both columns: it reads
the column's split route itself (lane E0's core/member_route_rows_meta.mojo `meta_route_entries().split`: the
model-selection helper table and the x_metrics program runner this library compiles, the entries the Python door's
`msel_split_route` resolves on that column), so the row names no companion and no OR word. The wiring lane adds the
two dispatch lines to core/function_route.mojo `_rows_route` (p3-f8-RESULT.md WIRING LINES). No state."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from model_selection.msel_fn_entry import msel_fn_entry_v1, MSEL_FN_ABI, MSEL_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F8_ROUTE_TABLES = "mojolearn.msel.functions.v1"


def fn_f8_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == MSEL_FN_ABI


def fn_f8_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.msel.functions.v1` on this library's column (once per function per process, at its
    plan)."""
    if table != MSEL_FN_ABI:
        raise Error("RuntimeError: mojolearn core: no model-selection function row for table '" + table + "'")
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    return FunctionRoute(EntryRef(msel_fn_entry_v1, entry_ref_word(m, v, MSEL_FN_OPERATION_COUNT)))
