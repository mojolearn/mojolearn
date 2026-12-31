# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE POLYNOMIALS' UNIT of the split C library (core/split_unit.mojo): the function table mojolearn.special.orthopoly.v1
(orthopoly/orthopoly_fn_entry.mojo) and the derivative rules of its functions. Beside orthopoly/ it compiles the bodies of the
orthogonal polynomials' values and of their Gauss rules (core/special_orth_d64.mojo, special_poly_d64.mojo,
special_orth_rule.mojo), so an edit of those rebuilds it with the special functions' units, and an edit under orthopoly/ rebuilds
this library alone. It asks no other unit but through the rule door and answers none. No member family. Exports
`mjunit_orthopoly_v1` only (capi/split/unit_rotations.mojo's form)."""
from core.function_schema_rows_orthopoly import function_schema_rows_orthopoly
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_RULE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_ORTHOPOLY
from autograd.rule_door import rule_ask_at, rule_made_at
from orthopoly.function_rows_orthopoly import fn_orthopoly_route_serves, fn_orthopoly_route
from orthopoly.rules_orthopoly import rule_rows_orthopoly


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """The one call of the front (core/split_unit.mojo SPLIT_OP_SEAM): a function's packed rows, twice per function per
    process (its plan's build)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_orthopoly(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("orthopoly", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_orthopoly_route_serves(table[]):
        split_put_function_route(route_at, fn_orthopoly_route(table[]))
    else:
        raise split_not_here("orthopoly", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_ORTHOPOLY, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_orthopoly(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("orthopoly", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_orthopoly_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
