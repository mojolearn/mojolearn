# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COUPLED PROBLEMS' UNIT of the split C library (core/split_unit.mojo): the function table mojolearn.coupling.functions.v2
(coupling/coupling_entry.mojo) and the derivative rules of its functions. Beside coupling/ it compiles the column, the cells, the program and the
iteration matrix of a spread integration (stiff/column.mojo, cells.mojo, program.mojo, structure.mojo, iteration_matrix.mojo; no integrator), the writer of a program (mol/record.mojo), the program form of a caller's function
(usermodel/, optimize/fn_shared.mojo, optimize/record_slopes.mojo) and the sparse constructors' steps (formats/), so an edit of those rebuilds it with their
own units, and an edit under coupling/ rebuilds this library alone. It asks the linalgfn unit for the sparse factorizations of a participant with matrices
(decomposition/seam_iteration_factor.mojo), any other through the rule door alone, and answers none. No member family.
Exports `mjunit_coupling_v1` only."""
from core.function_schema_rows_coupling import function_schema_rows_coupling
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_RULE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_COUPLING
from autograd.rule_door import rule_ask_at, rule_made_at
from coupling.function_rows_coupling import fn_coupling_route_serves, fn_coupling_route
from coupling.rules_coupling import rule_rows_coupling


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        var seam = split_int(pp, np, 0)
        if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
            schema_rows_put(function_schema_rows_coupling(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
            return
        raise split_not_here("coupling", "seam " + String(seam))
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_COUPLING, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if not fn_coupling_route_serves(table[]):
            raise split_not_here("coupling", "the function entry table '" + table[] + "'")
        split_put_function_route(split_int(aa, na, 1), fn_coupling_route(table[]))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_coupling(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("coupling", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_coupling_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
