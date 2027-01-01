# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRICS FUNCTION UNIT of the split C library (lane split-build round 3, 2026-12-08: from the classical
unit, split by rows file; core/split_unit.mojo): the function tables of the metrics rows, f1 (metrics functions) and
f8 (model selection: the splitters and the scorers), with core/function_route_rows.mojo's statements for them, and the
host door's composed scores and a search scorer's value (the seams below). No member family. Exports
`mjunit_metricsfn_v1` only.

CUT ON 2026-12-28 (lane w981; its host compile took 190 s; the statistics and the distributions are units of their own
since lane w822). The preprocessing functions, the plain-array order statistics and scikit-learn's numerical utilities
are the unit prepfn (capi/split/unit_prepfn.mojo: x_prep's three entries); the cross-validation tools' table (misca)
is the unit mselcv (capi/split/unit_mselcv.mojo: its entry read the meta unit's files into this one, 464 of 654). No
rows file left here imports an entry of either, so this unit instantiates the metrics' entries and the splitters' and
scorers' and nothing the two others do."""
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
from core.split_unit_fn import split_put_function_route
from metricsfn.function_rows_metrics import fn_metrics_route_serves, fn_metrics_route
from metricsfn.function_rows_f1 import fn_f1_route_serves, fn_f1_route
from model_selection.function_rows_f8 import fn_f8_route_serves, fn_f8_route
# the host door's composed score (core/seam_metrics.mojo, seams-a: SPLIT_OP_SEAM ids 33-36), answered directly
from core.split_unit import SPLIT_OP_SEAM
from core.seam_ids_a import SEAM_SCORE_ACCURACY, SEAM_SCORE_ACCURACY_WEIGHTED, SEAM_SCORE_R2_WEIGHTED
from metricsfn.member_score import (
    member_score_accuracy, member_score_accuracy_weighted, member_score_r2_weighted,
)
# lane seams (2026-12-10): one search scorer's value (core/seam_scorer.mojo's split form, id 641), answered with the
# single form's direct call
from core.seam_ids_w3 import SEAM_MSEL_SCORER_VALUE
from core.arena_prog_run import MetricRoute
from core.entry_table import EntryRef
from core.msel_scorer_words import MselScorer
from metrics.msel_scorer_other import msel_scorer_side_value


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
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))[] = msel_scorer_side_value(
            route[], cluster[], words[], row[], split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4), split_int(pp, np, 5), split_int(pp, np, 6), notices[])
        return
    var value = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
    if seam == SEAM_SCORE_ACCURACY:
        if split_int(pp, np, 4) != 0:
            value[] = member_score_accuracy[DType.int64](split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
        else:
            value[] = member_score_accuracy(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
    elif seam == SEAM_SCORE_ACCURACY_WEIGHTED:
        value[] = member_score_accuracy_weighted(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4), split_int(pp, np, 5), split_int(pp, np, 6))
    elif seam == SEAM_SCORE_R2_WEIGHTED:
        value[] = member_score_r2_weighted(split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4), split_int(pp, np, 5), split_int(pp, np, 6) != 0, split_int(pp, np, 7))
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
    elif fn_f8_route_serves(table[]):
        split_put_function_route(route_at, fn_f8_route(table[]))
    else:
        raise split_not_here("metricsfn", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first (every score call), before VERIFY, HELLO and FN_ROUTE
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_METRICSFN, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_metrics(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("metricsfn", "operation " + String(operation) + " (it holds no member family)")


# lane w1110c: the derivative rules of the metrics live with them (metricsfn/rule_rows_metrics.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE); an edit of one rebuilds this unit alone
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from metricsfn.rule_rows_metrics import rule_rows_metrics


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK
from core.experiment_guards_metrics import METRICS_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_metricsfn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    comptime assert METRICS_GUARDS_OK, "invalid integrated experiment configuration (metrics guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
