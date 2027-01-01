# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TIME SERIES LEARNING UNIT of the split C library (core/split_unit.mojo): the function table mojolearn.tsml.functions.v1
(tsml/tsml_entry.mojo), the member family TimeSeries (84, tsml/tsml_member.mojo) and the derivative rules of both. Its closure is the
floor, tsml/, the arena of lists and matrices and its steps (formats/list_arena.mojo, list_cells.mojo, list_words.mojo: leaves), the
sparse constructors' arena and steps (formats/sparse_make_run.mojo, sparse_make_body.mojo: leaves), the random streams' leaf and the rule
interface, so an edit under tsml/ rebuilds this library alone. It asks no other unit but through the rule door and answers none. Exports
`mjunit_tsml_v1` only (capi/split/unit_image.mojo's form)."""
from autograd.rule_door import rule_ask_at, rule_made_at
from core.function_schema_rows_tsml import function_schema_rows_tsml
from core.member_families import member_family_name
from core.member_schema_rows_tsml import schema_rows_tsml
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_RULE, SPLIT_OP_SEAM, SPLIT_OP_WORDS,
    split_int, split_not_here, split_put_plan, split_put_result, split_put_text, split_table_at, split_unit_fail, split_unit_hello,
    split_with_kind,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_TSML
from tsml.function_rows_tsml import fn_tsml_route, fn_tsml_route_serves
from tsml.member_route_rows_tsml import tsml_route, tsml_route_serves
from tsml.rule_rows_series import rule_rows_series
from tsml.rules_tsml import rule_rows_tsml


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """The calls of the front (core/split_unit.mojo SPLIT_OP_SEAM): an estimator's packed rows, once per estimator per asking binary, and a
    function's, twice per function per process (its plan's build)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_tsml(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    if seam == SEAM_SCHEMA_ROWS:
        schema_rows_put(schema_rows_tsml(split_int(pp, np, 1)), aa, na)
        return
    raise split_not_here("tsml", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_tsml_route_serves(table[]):
        split_put_function_route(route_at, fn_tsml_route(table[]))
    else:
        raise split_not_here("tsml", "the function entry table '" + table[] + "'")


def _member(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """TimeSeries as core/member_route_resolve.mojo answers it: no rule of its own beyond its row's, no kind-dependent route, no words.
    Once per route question or construction."""
    var family = split_int(pp, np, 0)
    if not tsml_route_serves(family):
        raise split_not_here("tsml", "the " + member_family_name(family) + " member family")
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), split_with_kind(tsml_route(family, split_int(pp, np, 2), split_int(pp, np, 3),
                                                                        split_int(pp, np, 4)), split_int(pp, np, 1)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation != SPLIT_OP_WORDS:
        raise split_not_here("tsml", "operation " + String(operation))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_TSML, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_tsml(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # the estimators'
            handled = rule_rows_series(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        _member(operation, aa, na, pp, np, result)


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_tsml_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                   context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
