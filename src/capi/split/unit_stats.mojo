# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATISTICS FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo): the route
rows of MixedModels and Bayes (p3mixbayes), Geostat (p3geo), Covariance (new_finance) and Causal, and the function tables of
f6c (F6a's causal table), f6b (bayes, chem, geostat), astro and pde, covariance, and distance (lane w530-t3:
spatial/function_rows_distance.mojo), with every member and kernel they import. Cut on 2026-12-25 (lane w860: this unit took
1,550 s of a round's compile): Survival, Survx and Biomed are the unit survival, Nlme and the pharmacometric tables the unit
pharma, RandStream, Copula, the sample generators and the Monte Carlo risk functions the unit random, and the optimize,
integrate and portfolio tables the unit optimize. (Graph, whose code is x_neighbors/ of the cluster family, is the cluster
unit's since lane untangle2-meta, 2026-12-09, O5.) Built as its own `mojo build --emit shared-lib -j 1`
(libmojolearn_unit_stats<suffix>) by `tools/ops/capi_build.sh --split`; it exports ONE symbol, `mjunit_stats_v1`, and no
mojolearn_* symbol.

THE STATEMENTS ARE THE SINGLE LIBRARY'S: for this unit's families exactly the dispatch of
core/member_route_resolve.mojo (`member_route_refusal`'s family rules, `_member_route_rows`) and of
core/function_route_rows.mojo (`function_rows_route`), in the same order and calling the same rows functions
(capi/split/unit_neural.mojo's note). No family here depends on a kind, writes route words or is late-bound.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_STATS
# lanes w1110b to w1110d: the derivative rules of this unit's functions live with them (astro/rule_rows_astro.mojo, bayes/
# rule_rows_bayes.mojo, covariance/rule_rows_covariance.mojo, pde/rule_rows_pde.mojo, spatial/rule_rows_spatial.mojo) and are answered here (core/split_unit.mojo SPLIT_OP_RULE); an edit of
# one rebuilds this unit alone
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from astro.rule_rows_astro import rule_rows_astro
from bayes.rule_rows_bayes import rule_rows_bayes
from causal.rule_rows_causal import rule_rows_causal
from covariance.rule_rows_covariance import rule_rows_covariance
from covariance.rule_rows_estimators import rule_rows_estimators
from pde.rule_rows_pde import rule_rows_pde
from spatial.rule_rows_spatial import rule_rows_spatial
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_stats.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_stats import schema_rows_stats
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_stats.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_stats import function_schema_rows_stats
from core.split_unit_fn import split_put_function_route
from core.split_unit import SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK
from core.split_hooks_stats import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from mixedmodels.member_route_rows_p3mixbayes import p3mixbayes_route_serves, p3mixbayes_route
from geostat.member_route_rows_p3geo import p3geo_route_serves, p3geo_route
from covariance.member_route_rows_new_finance import finance_route_serves, finance_route
from causal.member_route_rows_causal import causal_route_serves, causal_route, causal_route_refusal
from causal.function_rows_f6c import fn_f6c_route_serves, fn_f6c_route  # lane untangle2-meta O6: F6a's causal table
from bayes.function_rows_f6b import fn_f6b_route_serves, fn_f6b_route
from astro.function_rows_astro import fn_astro_route_serves, fn_astro_route
from covariance.function_rows_covariance import fn_covariance_route_serves, fn_covariance_route
from spatial.function_rows_distance import fn_distance_route_serves, fn_distance_route  # lane w530-t3
# lane w780: linkage's distances by a metric's name (spatial/seam_condensed.mojo), by pdist's own run
from core.seam_ids_u3 import SEAM_CONDENSED_DISTANCES
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from spatial.distance_fn_entry import distance_condensed
# lane w1050: an estimator's distances by a metric's name (spatial/seam_pairwise.mojo), by pairwise_distances' own run
from core.seam_ids_u3 import SEAM_PAIRWISE_ROWS
from core.pairwise_ask import pairwise_ask_of_ints
from spatial.distance_fn_entry import distance_rows


def _refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """`member_route_refusal`'s family rules for this unit's families, in the resolver's order; the families with no
    rule of their own (MixedModels, Bayes, Geostat, Covariance) answer "" there too."""
    if causal_route_serves(family):
        return causal_route_refusal(family, device, mode, vendor)
    return String("")


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`_member_route_rows` for this unit's families, in the resolver's order."""
    if p3mixbayes_route_serves(family):
        return split_with_kind(p3mixbayes_route(family, device, mode, vendor), kind)
    if p3geo_route_serves(family):
        return split_with_kind(p3geo_route(family, device, mode, vendor), kind)
    if finance_route_serves(family):
        return split_with_kind(finance_route(family, device, mode, vendor), kind)
    if causal_route_serves(family):
        return split_with_kind(causal_route(family, device, mode, vendor), kind)
    raise split_not_here("stats", "the " + member_family_name(family) + " member family (" + String(family) + ")")


def _function_route(table_at: Int, route_at: Int) raises:
    """`function_rows_route` for this unit's tables, in the dispatch's order."""
    var table = split_table_at(table_at)
    if fn_astro_route_serves(table[]):
        split_put_function_route(route_at, fn_astro_route(table[]))
    elif fn_f6c_route_serves(table[]):
        split_put_function_route(route_at, fn_f6c_route(table[]))
    elif fn_f6b_route_serves(table[]):
        split_put_function_route(route_at, fn_f6b_route(table[]))
    elif fn_distance_route_serves(table[]):  # lane w530-t3
        split_put_function_route(route_at, fn_distance_route(table[]))
    elif fn_covariance_route_serves(table[]):
        split_put_function_route(route_at, fn_covariance_route(table[]))
    else:
        raise split_not_here("stats", "the function entry table '" + table[] + "'")


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and
    addresses."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_stats.mojo)
        return
    if seam == SEAM_CONDENSED_DISTANCES:  # lane w780: once per linkage / optimal_leaf_ordering call that needs it
        distance_condensed[not MEMBER_ROUTE_COLUMN_HOST](split_int(aa, na, 0), split_int(pp, np, 1),
                                                         split_int(pp, np, 2), split_int(pp, np, 3),
                                                         split_int(aa, na, 1), split_int(pp, np, 4) != 0)
        return
    if seam == SEAM_PAIRWISE_ROWS:  # lane w1050: once per fit, or per block of rows, by a metric without a kernel there
        var ints = List[Int](capacity=np)
        for k in range(np):  # small-loop(the request's words: the metric's own values)
            ints.append(split_int(pp, np, k))
        distance_rows[not MEMBER_ROUTE_COLUMN_HOST](split_int(aa, na, 0), split_int(pp, np, 1), split_int(pp, np, 2),
                                                    split_int(pp, np, 3), split_int(pp, np, 4),
                                                    pairwise_ask_of_ints(ints, 6), split_int(aa, na, 1),
                                                    split_int(aa, na, 2), split_int(pp, np, 5))
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_stats(split_int(pp, np, 1)), aa, na)
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_stats(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("stats", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was last of eight)
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_STATS, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), _refusal(split_int(pp, np, 0), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)  # no kind-dependent family here
    elif operation == SPLIT_OP_WORDS:
        pass  # no family of this unit has route words
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_pde(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_spatial(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_astro(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_covariance(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_bayes(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_causal(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: this unit's classes
            handled = rule_rows_estimators(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("stats", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_stats_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The stats unit's entry (core/split_unit.mojo SPLIT_OP_*): 0, or 1 with the refusal in the caller's sink."""
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
