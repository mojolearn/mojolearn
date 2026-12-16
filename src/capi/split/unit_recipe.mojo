# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CHECK / RECIPE FUNCTION UNIT of the split C library (lane split-build round 3, 2026-12-08: from the tools unit,
split by rows file; core/split_unit.mojo): the check, recipe (misc_b) and verify_recipe function tables, with
core/function_route_rows.mojo's statements for them. Exports `mjunit_recipe_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_RECIPE
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_recipe import verify_recipe_answer
from core.split_unit_fn import split_put_function_route
from recipe.function_rows_misc_b import fn_misc_b_route_serves, fn_misc_b_route
from recipe.function_rows_recipe import fn_recipe_route_serves, fn_recipe_route
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_recipe.mojo, generated), answered twice per function per process (its plan's build)
from core.split_unit import SPLIT_OP_SEAM
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_recipe import function_schema_rows_recipe


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_VERIFY:
        verify_recipe_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_recipe.mojo)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_RECIPE, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if fn_misc_b_route_serves(table[]):
            split_put_function_route(split_int(aa, na, 1), fn_misc_b_route(table[]))
        elif fn_recipe_route_serves(table[]):
            split_put_function_route(split_int(aa, na, 1), fn_recipe_route(table[]))
        else:
            raise split_not_here("recipe", "the function entry table '" + table[] + "'")
        split_put_result(result, 1)
    elif operation == SPLIT_OP_SEAM:
        var seam = split_int(pp, np, 0)
        if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
            schema_rows_put(function_schema_rows_recipe(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
            return
        raise split_not_here("recipe", "seam " + String(seam))
    else:
        raise split_not_here("recipe", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_recipe_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
