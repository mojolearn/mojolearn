# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTIONS' SUMMARIES' UNIT, LAST RANGE OF THE LAWS, of the split C library (lane w822, 2026-12-24;
core/split_unit.mojo, core/law_ranges.mojo): the table mojolearn.stats.distributions.last.v1 (the summaries of the discrete laws
after the first seven and of the laws whose tails are an integral). A quantile and a draw run the tailslast unit's compiled loops
and kernels (core/seam_tails.mojo); the laws unit runs this one's summaries (core/seam_dists.mojo). No member family. Exports
`mjunit_distslast_v1` only."""
from core.dist_unit_entries import dists_entry_address
from core.function_schema_rows_distslast import function_schema_rows_distslast
from core.law_ranges import LAW_RANGE_LAST
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.seam_ids_tails import SEAM_LAW_ENTRY
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_DISTSLAST
from metricsfn.function_rows_dist_last import fn_dist_last_route_serves, fn_dist_last_route


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """An entry's address (once per entry per process) or a function's schema row (twice per function per process)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_LAW_ENTRY:
        split_put_result(result, dists_entry_address[LAW_RANGE_LAST]("distslast", split_int(pp, np, 1)))
    elif seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_distslast(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
    else:
        raise split_not_here("distslast", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_dist_last_route_serves(table[]):
        split_put_function_route(route_at, fn_dist_last_route(table[]))
    else:
        raise split_not_here("distslast", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_DISTSLAST, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_laws(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("distslast", "operation " + String(operation) + " (it holds no member family)")


# lane w1110b: the derivative rules of the laws' functions live with them (metricsfn/rule_rows_laws.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from metricsfn.rule_rows_laws import rule_rows_laws


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_distslast_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
