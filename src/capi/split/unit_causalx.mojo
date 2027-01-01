# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSALX UNIT of the split C library (lane w1363, 2026-12-31; core/split_unit.mojo): the function table
mojolearn.causalx.functions.v1 (causalx/causalx_fn_entry.mojo) and the derivative rules of its functions. Its factorizations are the
operations of the linalg and x_decomp tables, which its route row's companions hand it (x_decomp/seam_linalg.mojo); its nuisance models
and its trees are fitted by the units that hold them, through the meta unit's late entry (core/nested_start.mojo). It answers its
functions' schema rows. No member family. Exports `mjunit_causalx_v1` only.

WHY A UNIT. An edit of an estimate or of a rule rebuilds this library alone, not the stats unit, which holds causal/'s learners."""
from autograd.rule_door import rule_ask_at, rule_made_at
from core.function_schema_rows_causalx import function_schema_rows_causalx
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_RULE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_CAUSALX
from causalx.function_rows_causalx import fn_causalx_route_serves, fn_causalx_route
from causalx.rules_causalx import rule_rows_causalx


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_causalx(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("causalx", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_causalx_route_serves(table[]):
        split_put_function_route(route_at, fn_causalx_route(table[]))
    else:
        raise split_not_here("causalx", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_CAUSALX, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_causalx(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("causalx", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_causalx_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
