# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane recipe-core (2026-12-07; core/function_route.mojo THE ROUTE ROWS): one table.

  mojolearn.verify_recipe.v1        core/recipe_run_entry.mojo: verify_recipe (the old package's `verify --recipe`:
                                    a recipe made, fitted from scratch and answered on this library's column through
                                    the C calls' own core entries, compared with the other column's run and with
                                    another machine's record). Host driver over the column's own member entries: the
                                    same entry on every column and mode, no companion.

The wiring lane adds the dispatch lines to core/function_route.mojo `_rows_route` (WIRING of
~/mojolearn-evidence/briefs-20261207/recipe-core-RESULT.md). No state; once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from recipe.recipe_run_entry import verify_recipe_fn_entry_v1, VERIFY_RECIPE_ABI, VERIFY_RECIPE_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_RECIPE_ROUTE_TABLES = "mojolearn.verify_recipe.v1"


def fn_recipe_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == VERIFY_RECIPE_ABI


def fn_recipe_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == VERIFY_RECIPE_ABI:
        return FunctionRoute(EntryRef(verify_recipe_fn_entry_v1, entry_ref_word(m, v, VERIFY_RECIPE_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no recipe row for table '" + table + "'")
