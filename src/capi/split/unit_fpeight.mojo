# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FP8 OPERANDS' UNIT of the split C library (lane w950, 2026-12-26; core/split_unit.mojo): the function table
mojolearn.fp8.functions.v1 (linalg.matmul_fp8, to_fp8, from_fp8 and the block-scaled to_mxfp8, from_mxfp8, to_mxfp4,
from_mxfp4: gemm/fp8_fn_entry.mojo) and nothing else. Its closure is the floor, the FP8 files (gemm/fp8_cells.mojo,
gemm/fp8_device.mojo, gemm/host/fp8_host.mojo, gemm/mx_cells.mojo, gemm/mx_device.mojo, gemm/host/mx_host.mojo) and the
float32 product's fold and seams, which it reads; it holds no kernel, table or entry of the float32 product, so an edit of
an FP8 file rebuilds this library alone and makes only its own verify tests stale. It asks no other unit and answers
none. No member family. Exports `mjunit_fpeight_v1` only."""
from core.function_schema_rows_fpeight import function_schema_rows_fpeight
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_FPEIGHT
from decomposition.function_rows_fp8 import fn_fp8_route_serves, fn_fp8_route


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """The one call of the front (core/split_unit.mojo SPLIT_OP_SEAM): a function's packed rows, twice per function per
    process (its plan's build)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_fpeight(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("fpeight", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_fp8_route_serves(table[]):
        split_put_function_route(route_at, fn_fp8_route(table[]))
    else:
        raise split_not_here("fpeight", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_FPEIGHT, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("fpeight", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_fpeight_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
