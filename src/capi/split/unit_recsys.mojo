# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECSYS UNIT of the split C library (core/split_unit.mojo): the function table mojolearn.recsys.functions.v1 (recsys/recsys_entry.mojo)
and the derivative rules of its functions. Beside recsys/ it compiles the float32 column of the controlled equations (cde/column.mojo,
column_device.mojo, request.mojo, run.mojo), the sparse admission (core/sparse_admit.mojo) with the device's transpose (operators/held.mojo),
the small Cholesky solve (optimize/linalg_body.mojo) and Adam's element (sequence/opt_torch_body.mojo), so an edit of those rebuilds it with
their own units, and an edit under recsys/ rebuilds this library alone. Its matrix products are the x_decomp table's, which its route row's
companion hands it. It answers AlternatingLeastSquares' fit of a sparse matrix and of ratings (SEAM_ALS_LISTED). No member family. Exports `mjunit_recsys_v1` only."""
from autograd.rule_door import rule_ask_at, rule_made_at
from core.function_schema_rows_recsys import function_schema_rows_recsys
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from std.memory import bitcast
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.seam_ids_u3 import SEAM_ALS_LISTED
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_RULE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_RECSYS
from recsys.als_estimator import AlsListed, als_estimator_fit
from recsys.function_rows_recsys import fn_recsys_route_serves, fn_recsys_route
from recsys.rule_rows_recsys import rule_rows_recsys


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_recsys(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    if seam == SEAM_ALS_LISTED:  # once per fit of a sparse matrix or of ratings, or rows made again (recsys/seam_als.mojo)
        als_estimator_fit(AlsListed(
            split_int(aa, na, 0), split_int(pp, np, 8), split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3), split_int(aa, na, 1),
            split_int(aa, na, 2), split_int(aa, na, 3), split_int(aa, na, 4), split_int(aa, na, 5), split_int(pp, np, 4), split_int(pp, np, 5),
            split_int(pp, np, 6), split_int(pp, np, 7) != 0, bitcast[DType.float64](Int64(split_int(pp, np, 11))),
            bitcast[DType.float64](Int64(split_int(pp, np, 12))), split_int(pp, np, 9), split_int(pp, np, 10)))
        return
    raise split_not_here("recsys", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_recsys_route_serves(table[]):
        split_put_function_route(route_at, fn_recsys_route(table[]))
    else:
        raise split_not_here("recsys", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_RECSYS, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_recsys(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("recsys", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK


@export
def mjunit_recsys_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
