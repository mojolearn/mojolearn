# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRICS / STATS FUNCTION UNIT of the split C library (lane split-build round 3, 2026-12-08: from the classical
unit, split by rows file; core/split_unit.mojo): the function tables of the metrics rows, f1 (metrics functions), f2a
(stats, preprocessing functions), the plain-array order statistics (lane w530-t20), f8 (model selection) and misca
(host models, CV tools), with
core/function_route_rows.mojo's statements for them. No member family. Exports `mjunit_metricsfn_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_METRICSFN
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_metricsfn.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_metricsfn import function_schema_rows_metricsfn
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_metricsfn import verify_metricsfn_answer
from core.split_unit_fn import split_put_function_route
from metricsfn.function_rows_metrics import fn_metrics_route_serves, fn_metrics_route
from metricsfn.function_rows_f1 import fn_f1_route_serves, fn_f1_route
from metricsfn.function_rows_f2a import fn_f2a_route_serves, fn_f2a_route
from x_prep.function_rows_order_stats import fn_order_stats_route_serves, fn_order_stats_route  # lane w530-t20
from metricsfn.function_rows_special_tails import fn_special_tails_route_serves, fn_special_tails_route  # lane w530-t2
from model_selection.function_rows_f8 import fn_f8_route_serves, fn_f8_route
from model_selection.function_rows_misca import fn_misca_route_serves, fn_misca_route
# the host door's composed score (core/seam_metrics.mojo, seams-a: SPLIT_OP_SEAM ids 33-36), answered directly
from core.split_unit import SPLIT_OP_SEAM
from core.seam_ids_a import SEAM_SCORE_ACCURACY, SEAM_SCORE_ACCURACY_WEIGHTED, SEAM_SCORE_R2, SEAM_SCORE_R2_WEIGHTED
from metricsfn.member_score import (
    member_score_accuracy, member_score_accuracy_weighted, member_score_r2, member_score_r2_weighted,
)
# lane seams (2026-12-10): one search scorer's value (core/seam_scorer.mojo's split form, id 641), answered with the
# single form's direct call
from core.seam_ids_w3 import SEAM_MSEL_SCORER_VALUE
from core.arena_prog_run import MetricRoute
from core.entry_table import EntryRef
from core.msel_scorer_words import MselScorer
from metrics.msel_scorer_run import msel_scorer_value


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One score of the host door (once per score call; the metric's own loop runs inside it); lane seams: one search
    scorer's value on one fold side (once per scored side), first, as the more frequent."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_MSEL_SCORER_VALUE:
        var route = MutPointer[MetricRoute, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var cluster = MutPointer[EntryRef, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var words = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        var row = MutPointer[MselScorer, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
        var notices = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))[] = msel_scorer_value(
            route[], cluster[], words[], row[], split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4), split_int(pp, np, 5), split_int(pp, np, 6), notices[])
        return
    var value = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
    if seam == SEAM_SCORE_ACCURACY:
        value[] = member_score_accuracy(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
    elif seam == SEAM_SCORE_ACCURACY_WEIGHTED:
        value[] = member_score_accuracy_weighted(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4), split_int(pp, np, 5))
    elif seam == SEAM_SCORE_R2:
        value[] = member_score_r2(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
    elif seam == SEAM_SCORE_R2_WEIGHTED:
        value[] = member_score_r2_weighted(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4), split_int(pp, np, 5))
    else:
        if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # last: twice per function per process, after every score seam
            schema_rows_put(function_schema_rows_metricsfn(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
            return
        raise split_not_here("metricsfn", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_metrics_route_serves(table[]):
        split_put_function_route(route_at, fn_metrics_route(table[]))
    elif fn_f1_route_serves(table[]):
        split_put_function_route(route_at, fn_f1_route(table[]))
    elif fn_special_tails_route_serves(table[]):
        split_put_function_route(route_at, fn_special_tails_route(table[]))
    elif fn_f2a_route_serves(table[]):
        split_put_function_route(route_at, fn_f2a_route(table[]))
    elif fn_order_stats_route_serves(table[]):
        split_put_function_route(route_at, fn_order_stats_route(table[]))
    elif fn_f8_route_serves(table[]):
        split_put_function_route(route_at, fn_f8_route(table[]))
    elif fn_misca_route_serves(table[]):
        split_put_function_route(route_at, fn_misca_route(table[]))
    else:
        raise split_not_here("metricsfn", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first (every score call), before VERIFY, HELLO and FN_ROUTE
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_VERIFY:
        verify_metricsfn_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_metricsfn.mojo)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_METRICSFN, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("metricsfn", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_metricsfn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
