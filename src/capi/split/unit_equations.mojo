# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EQUATION SYSTEMS' UNIT of the split C library (core/split_unit.mojo): the function table mojolearn.integrate.equations.v1
(equations/equations_entry.mojo) and nothing else. Beside equations/ it compiles the writer of a saved program
(usermodel/record_save.mojo, training/checkpoint.mojo), a program's words (usermodel/lower.mojo, packing.mojo) and the rule kit's leaves with the
pass that computes a repeated value once (autograd/rule_duplicates.mojo). An edit under equations/ rebuilds this library alone. It calls
sparse.csgraph's functions, linalg.qr, optimize.root and kinetics.network_structure by name through the C interface; no kernel is compiled here. It asks no other unit but so and answers none. No member
family, no derivative rule: a model's equations are text and structure, and the program they become is differentiated by the solver that takes it.
Exports `mjunit_equations_v1` only (capi/split/unit_catalog.mojo's form)."""
from core.function_schema_rows_equations import function_schema_rows_equations
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_EQUATIONS
from equations.function_rows_equations import fn_equations_route, fn_equations_route_serves


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """The one call of the front (core/split_unit.mojo SPLIT_OP_SEAM): a function's packed rows, twice per function per
    process (its plan's build)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_equations(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("equations", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_equations_route_serves(table[]):
        split_put_function_route(route_at, fn_equations_route(table[]))
    else:
        raise split_not_here("equations", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_EQUATIONS, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("equations", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_equations_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
