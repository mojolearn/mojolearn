# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR OPERATOR UNIT of the split C library (lane w1188, 2026-12-30; core/split_unit.mojo): sparse.linalg's LinearOperator,
the function table of operators/operator_fn_entry.mojo, with core/function_route_rows.mojo's statements for it. No member
family; it asks no unit and answers no seam but its functions' schema rows. Exports `mjunit_operators_v1` only.

WHY A UNIT. The functions that make and combine operators, and the product of one asked for by itself, are read by no solver:
the Krylov solvers and the eigensolvers (the spectral unit) import the leaves an operator is run by (operators/words.mojo,
steps.mojo, cells.mojo, device.mojo, host_run.mojo, measure.mojo), so an edit of a function here rebuilds this library alone,
and an edit of a solver does not rebuild it."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_OPERATORS
# this unit's functions' packed layout and params rows (core/function_schema_rows_operators.mojo, generated), answered twice
# per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_operators import function_schema_rows_operators
from core.split_unit_fn import split_put_function_route
from operators.function_rows_operators import fn_operators_route_serves, fn_operators_route


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_operators(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("operators", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_operators_route_serves(table[]):
        split_put_function_route(route_at, fn_operators_route(table[]))
    else:
        raise split_not_here("operators", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_OPERATORS, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("operators", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_operators_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
