# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREPROCESSING FUNCTION UNIT of the split C library (lane w981, 2026-12-28: cut out of the metrics function
unit, whose host compile took 190 s; core/split_unit.mojo): the function tables of the preprocessing functions
(x_prep/prep_fn_entry.mojo), the plain-array order statistics (x_prep/order_stats_entry.mojo, lane w530-t20) and
scikit-learn's numerical utilities (x_prep/utils_fn_entry.mojo, lane w818), with core/function_route_rows.mojo's
statements for them. No member family; it answers no seam but its functions' schema rows. Exports `mjunit_prepfn_v1`
only.

WHY A UNIT. The three entries are x_prep's; the tables left in the metrics function unit are the metrics' (metrics/)
and the splitters' and scorers' (model_selection/msel_fn_entry.mojo). No rows file of either unit imports an entry of
the other, so neither instantiates what the other does: an edit of a preprocessing function or a utility rebuilds
this library and not the metrics', and the reverse. The prep programs both run stay in the prep stack unit and its
stage and launch units, asked as before (x_prep/seam_prep.mojo).

WHAT A CALL PAYS. Nothing new: a function's route is asked of this unit once per function per process (its plan), as
it was asked of the metrics function unit; every seam an entry crosses (a prep program's stages, the sparse product of
safe_sparse_dot) is the one it crossed there."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_PREPFN
# this unit's functions' packed layout and params rows (core/function_schema_rows_prepfn.mojo, generated), answered
# twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_prepfn import function_schema_rows_prepfn
from core.split_unit_fn import split_put_function_route
from metricsfn.function_rows_prep_fn import fn_prep_fn_route_serves, fn_prep_fn_route  # lane w822: out of f2a
from x_prep.function_rows_order_stats import fn_order_stats_route_serves, fn_order_stats_route  # lane w530-t20
from x_prep.function_rows_utils import fn_utils_route_serves, fn_utils_route  # lane w818


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_prepfn(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("prepfn", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_prep_fn_route_serves(table[]):
        split_put_function_route(route_at, fn_prep_fn_route(table[]))
    elif fn_order_stats_route_serves(table[]):
        split_put_function_route(route_at, fn_order_stats_route(table[]))
    elif fn_utils_route_serves(table[]):
        split_put_function_route(route_at, fn_utils_route(table[]))
    else:
        raise split_not_here("prepfn", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_PREPFN, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_utils(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: RobustScaler.fit_transform, whose formula is preprocessing.robust_scale's
            handled = rule_rows_robust(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("prepfn", "operation " + String(operation) + " (it holds no member family)")


# lanes w1110b, w1110c: the derivative rules of utils (extmath, sparsefuncs) live with it (x_prep/rule_rows_utils.mojo) and are
# answered here (core/split_unit.mojo SPLIT_OP_RULE); those of this unit's order statistics and power_transform by the unit statfn, and of
# metrics.dist_to_rdist and back by stats (capi/split/front/autograd/rule_rows.mojo `_beside`)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from x_prep.rule_rows_robust import rule_rows_robust
from x_prep.rule_rows_utils import rule_rows_utils


# the experiment-define refusals of this unit's families (the front root asserts all): the metrics function unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK
from core.experiment_guards_prep import PREP_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_prepfn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    comptime assert PREP_GUARDS_OK, "invalid integrated experiment configuration (prep guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
