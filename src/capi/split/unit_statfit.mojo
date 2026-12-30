# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTIONS' FITS' UNIT of the split C library (lane w822, 2026-12-24: out of the metricsfn unit;
core/split_unit.mojo): the table mojolearn.stats.fit.v1 (scipy.stats.<distribution>.fit and nnlf). The laws' formulas its host
steps read are compiled in (core/contin_laws.mojo and beside it: scalar bodies); its programs run in the prep unit. It answers
goodness_of_fit's fit of its data (x_prep/seam_law_fit.mojo). No member family. Exports `mjunit_statfit_v1` only."""
from core.function_schema_rows_statfit import function_schema_rows_statfit
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.seam_ids_series import SEAM_LAW_FIT
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_not_here, split_put_result, split_table_at,
    split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_STATFIT
from metricsfn.function_rows_stats_fit import fn_stats_fit_route_serves, fn_stats_fit_route
from x_prep.stats_fit_entry import law_fit_row


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_LAW_FIT:  # x_prep/seam_law_fit.mojo: once per goodness_of_fit call that fits its data
        law_fit_row(split_int(pp, np, 1), split_int(aa, na, 0), split_int(pp, np, 2), split_int(aa, na, 1), split_int(aa, na, 2))
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process
        schema_rows_put(function_schema_rows_statfit(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("statfit", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_stats_fit_route_serves(table[]):
        split_put_function_route(route_at, fn_stats_fit_route(table[]))
    else:
        raise split_not_here("statfit", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_STATFIT, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_laws(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("statfit", "operation " + String(operation) + " (it holds no member family)")


# lane w1110b: the derivative rules of the laws' functions live with them (metricsfn/rule_rows_laws.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from metricsfn.rule_rows_laws import rule_rows_laws


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_statfit_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
