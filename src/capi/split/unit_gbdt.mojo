# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT BOOSTING UNIT of the split C library (lane w981, 2026-12-28: cut out of the trees unit, whose host
compile took 221 s; capi/split/unit_trees.mojo CUT ON 2026-12-28; core/split_unit.mojo): Gbdt
(gbdt/member_route_rows_p3gbdt.mojo: its own request rule, the kind in its plan) and the catboost auto-rate function
table, with core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them. Exports
`mjunit_gbdt_v1` only.

WHAT IT HOLDS. The booster's host and device entries (gbdt/gbdt_host_native_entry.mojo,
gbdt/gbdt_gpu_native_entry.mojo), its member and the auto-rate entry: gbdt/'s own code, which no forest, tree, DART or
explain row names (DART's members fit in the forest entries and stay with them). So an edit of the booster rebuilds
this library and not the forests', and the reverse.

WHAT A CALL PAYS. Nothing new: the route is asked of this unit once per construction and a function's route once
per function per process, as they were asked of the trees unit; a save or load of a booster asks this unit for the
model file body (gbdt/archive_unit_gbdt.mojo, this unit's alone: lane w1083), with fewer compares before it than the
trees root had."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK, split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_GBDT
# this unit's estimators' packed schema rows (core/member_schema_rows_gbdt.mojo, generated), answered to
# SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_gbdt import schema_rows_gbdt
# this unit's functions' packed layout and params rows (core/function_schema_rows_gbdt.mojo, generated), answered
# twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_gbdt import function_schema_rows_gbdt
from core.split_unit_fn import split_put_function_route
from gbdt.member_route_rows_p3gbdt import p3gbdt_route_serves, p3gbdt_route, p3gbdt_route_refusal
from gbdt.function_rows_p3gbdt import fn_p3gbdt_route_serves, fn_p3gbdt_route
# the front's model file call (split-seams-b: core/seam_ids_b.mojo; core/seam_family_map.mojo names this module for
# Gbdt), answered with the direct call the single library's seam module makes
from gbdt.archive_unit_gbdt import archive_unit_gbdt_answer
# this unit's schema hooks (SEAM_SCHEMA_HOOK, core/split_hooks_gbdt.mojo, generated into the split stage by
# tools/ops/capi_split.py from the map's hook_modules: gbdt.gbdt_schema)
from core.split_hooks_gbdt import split_hooks_answer
# lane w1249: the derivative rules of the boosters' answers through their fit live with them (gbdt/rule_rows_boosters.mojo) and are
# answered here (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from gbdt.rule_rows_boosters import rule_rows_boosters


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): ints [seam id, words...], addresses as
    core/seam_ids_a.mojo lays them out. The trees root's order for these seams."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:  # per param admission of a construction
        split_hooks_answer(aa, na, pp, np)
        return
    if archive_unit_gbdt_answer(seam, aa, na, pp, np):  # per save / load
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_gbdt(split_int(pp, np, 1)), aa, na)
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_gbdt(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("gbdt", "seam " + String(seam))


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if p3gbdt_route_serves(family):
        return p3gbdt_route(family, kind, device, mode, vendor)  # sets plan.kind itself
    raise split_not_here("gbdt", "the " + member_family_name(family) + " member family")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first (asked per construction, save or load), before the per-process operations
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_GBDT, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        # the trees root's `_refusal`: Gbdt's own rule, "" for a family these rows do not route (the route then refuses)
        var family = split_int(pp, np, 0)
        if p3gbdt_route_serves(family):
            split_put_text(split_int(aa, na, 0), p3gbdt_route_refusal(family, split_int(pp, np, 1),
                split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
        else:
            split_put_text(split_int(aa, na, 0), String(""))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if not fn_p3gbdt_route_serves(table[]):
            raise split_not_here("gbdt", "the function entry table '" + table[] + "'")
        split_put_function_route(split_int(aa, na, 1), fn_p3gbdt_route(table[]))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_boosters(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("gbdt", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all): the trees unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_trees import TREES_GUARDS_OK


@export
def mjunit_gbdt_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                   context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
