# SPDX-License-Identifier: Apache-2.0
"""THE TOOLS UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form of
capi/split/unit_neural.mojo): function tables only: check, recipe (misc_b), verify_recipe, model_verify
(custom_evidence), import formats, medimage and h5ad, with core/function_route_rows.mojo's statements for them. No member
family. Exports `mjunit_tools_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, split_int, split_unit_hello, split_put_function_route, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_TOOLS
from core.function_rows_misc_b import fn_misc_b_route_serves, fn_misc_b_route
from core.function_rows_recipe import fn_recipe_route_serves, fn_recipe_route
from core.function_rows_custom_evidence import fn_custom_evidence_route_serves, fn_custom_evidence_route
from core.function_rows_formats import fn_formats_route_serves, fn_formats_route
from core.function_rows_medimage import fn_medimage_route_serves, fn_medimage_route
from core.function_rows_h5ad import fn_h5ad_route_serves, fn_h5ad_route


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_formats_route_serves(table[]):
        split_put_function_route(route_at, fn_formats_route(table[]))
    elif fn_custom_evidence_route_serves(table[]):
        split_put_function_route(route_at, fn_custom_evidence_route(table[]))
    elif fn_misc_b_route_serves(table[]):
        split_put_function_route(route_at, fn_misc_b_route(table[]))
    elif fn_recipe_route_serves(table[]):
        split_put_function_route(route_at, fn_recipe_route(table[]))
    elif fn_medimage_route_serves(table[]):
        split_put_function_route(route_at, fn_medimage_route(table[]))
    elif fn_h5ad_route_serves(table[]):
        split_put_function_route(route_at, fn_h5ad_route(table[]))
    else:
        raise split_not_here("tools", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_TOOLS, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("tools", "operation " + String(operation) + " (it holds no member family)")


@export
def mjunit_tools_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
