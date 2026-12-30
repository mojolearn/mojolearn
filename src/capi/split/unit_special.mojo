# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPECIAL FUNCTIONS' UNIT of the split C library (lane w860, 2026-12-25: out of the series unit; core/split_unit.mojo): the
tables mojolearn.special.functions.v1, .elementwise.v1 and .lse.v1 (scipy.special's ufuncs, logsumexp and the softmaxes) and
mojolearn.array.cumulative.v1 (cumsum, cumprod). The elementwise table's families of kernels are compiled by the units
specialmore and speciallast (core/seam_special_groups.mojo); the distributions' tails are the units tails, tailsmore and
tailslast. No member family. Exports `mjunit_special_v1` only."""
from autograd.function_rows_array_cum import fn_array_cum_route_serves, fn_array_cum_route  # lane w530-t20
from core.function_schema_rows_special import function_schema_rows_special
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_SPECIAL
from signal.function_rows_special import fn_special_route_serves, fn_special_route  # lane w530-t1: mojolearn.special
from signal.function_rows_special_elem import fn_special_elem_route_serves, fn_special_elem_route  # lane w744
from signal.function_rows_special_lse import fn_special_lse_route_serves, fn_special_lse_route  # lane w530-t5


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """A function's schema row (twice per function per process)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_special(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
    else:
        raise split_not_here("special", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_special_lse_route_serves(table[]):
        split_put_function_route(route_at, fn_special_lse_route(table[]))
    elif fn_special_elem_route_serves(table[]):
        split_put_function_route(route_at, fn_special_elem_route(table[]))
    elif fn_array_cum_route_serves(table[]):
        split_put_function_route(route_at, fn_array_cum_route(table[]))
    elif fn_special_route_serves(table[]):
        split_put_function_route(route_at, fn_special_route(table[]))
    else:
        raise split_not_here("special", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_SPECIAL, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_special(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("special", "operation " + String(operation) + " (it holds no member family)")


# lane w1110b: the derivative rules of the special functions live with them (signal/rule_rows_special.mojo) and are answered
# here (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from signal.rule_rows_special import rule_rows_special


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_special_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
