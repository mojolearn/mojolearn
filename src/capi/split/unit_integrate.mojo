# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE QUADRATURE UNIT of the split C library (lane w860, 2026-12-25: out of the optimize unit; core/split_unit.mojo): the function
tables of integrate (quadrature, cubature, boundary value problems) and of a distribution given by its density. It answers the
statistics' calls into them (a Sobol' sequence's points, a user program's values at points) and ndimage's run of one over an
array. (The differential equations are
the optimize table's operations and stay in that unit.) No member family. Exports `mjunit_integrate_v1` only."""
from std.memory import bitcast
from core.function_schema_rows_integrate import function_schema_rows_integrate
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
# lane w816: sobol_indices' points and a UserObjective's values at them (optimize/seam_program_points.mojo)
from core.seam_ids_u3 import SEAM_ENGINE_POINTS, SEAM_PROGRAM_OVER, SEAM_PROGRAM_VALUES, SEAM_SOBOL_POINTS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_INTEGRATE
from optimize.function_rows_integrate import fn_integrate_route_serves, fn_integrate_route
from optimize.program_over import program_over  # lane w864: ndimage's functions of a caller's function
from optimize.program_points import engine_points, program_values, sobol_points
from optimize.program_request import ProgramRequest


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and
    addresses."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SOBOL_POINTS:  # lane w816: once per sobol_indices call of a function, and the next one
        sobol_points(split_int(aa, na, 0), split_int(pp, np, 1), split_int(pp, np, 2),
                     bitcast[DType.uint64](Int64(split_int(pp, np, 3))))
        return
    if seam == SEAM_ENGINE_POINTS:  # lane w1237: once per quasi-random call of stats.sampling
        engine_points(split_int(aa, na, 0), split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3),
                      bitcast[DType.uint64](Int64(split_int(pp, np, 4))))
        return
    if seam == SEAM_PROGRAM_VALUES:
        var where = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var values = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = program_values(
            split_int(pp, np, 1), split_int(aa, na, 0), split_int(pp, np, 2), split_int(pp, np, 3), where[], values[])
        return
    if seam == SEAM_PROGRAM_OVER:  # lane w864: once per call of an ndimage function of a caller's function
        var request = MutPointer[ProgramRequest, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        program_over(request[])
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # last: twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_integrate(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("integrate", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_integrate_route_serves(table[]):
        split_put_function_route(route_at, fn_integrate_route(table[]))
    else:
        raise split_not_here("integrate", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_INTEGRATE, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_integrate(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("integrate", "operation " + String(operation) + " (it holds no member family)")


# lane w1110b: what a refusal of a gradient says of this unit's functions (optimize/rule_rows_integrate.mojo;
# core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from optimize.rule_rows_integrate import rule_rows_integrate


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_integrate_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
