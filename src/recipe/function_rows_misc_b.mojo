# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane misc-b (2026-12-07; core/function_route.mojo THE ROUTE ROWS): two entry tables.

  mojolearn.check.v1                core/check_entry.mojo: check (the old package's check() driver in core: this
                                    library's side, the other column's library loaded by its C ABI, the one verdict).
                                    Host code with no kernel of its own: the same entry on every column and mode, no
                                    companion (the sides' kernels are each library's own member calls).
  mojolearn.recipe.v1               core/recipe_entry.mojo: recipe (the old package's recipe writer, its estimator form).

The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route` (WIRING of
~/mojolearn-evidence/briefs-20261207/misc-b-RESULT.md). No state; once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from recipe.check_entry import check_fn_entry_v1, CHECK_ABI, CHECK_OPERATION_COUNT
from recipe.recipe_entry import recipe_fn_entry_v1, RECIPE_ABI, RECIPE_OPERATION_COUNT
# audit deleted-api-audit P1: verify --check MODEL (recipe/check_model_entry.mojo), the check body over a loaded file
from recipe.check_model_entry import check_model_fn_entry_v1, CHECK_MODEL_ABI, CHECK_MODEL_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MISC_B_ROUTE_TABLES = "mojolearn.check.v1, mojolearn.recipe.v1, mojolearn.check_model.v1"


def fn_misc_b_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == CHECK_ABI or table == RECIPE_ABI or table == CHECK_MODEL_ABI


def fn_misc_b_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CHECK_ABI:
        return FunctionRoute(EntryRef(check_fn_entry_v1, entry_ref_word(m, v, CHECK_OPERATION_COUNT)))
    if table == RECIPE_ABI:
        return FunctionRoute(EntryRef(recipe_fn_entry_v1, entry_ref_word(m, v, RECIPE_OPERATION_COUNT)))
    if table == CHECK_MODEL_ABI:
        return FunctionRoute(EntryRef(check_model_fn_entry_v1, entry_ref_word(m, v, CHECK_MODEL_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no misc-b row for table '" + table + "'")
