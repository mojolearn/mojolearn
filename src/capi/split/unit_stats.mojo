# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATISTICS FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo): the route
rows of Survival and Survx (surv), MixedModels and Bayes (p3mixbayes), Nlme (p3nlme), Geostat (p3geo), Copula and
RandStream (p3rand), Biomed, Covariance (new_finance) and Causal, and the function tables of f2b, f5, f6c (F6a's causal table), f6b,
p3nlme, new_finance, distance (lane w530-t3: spatial/function_rows_distance.mojo) and biomed, with every member and kernel they import. (Lane untangle2-meta, 2026-12-09, O5: Graph,
whose code is x_neighbors/ of the cluster family, moved to the cluster unit with its rows and its admission answer.) Built as its own
`mojo build --emit shared-lib -j 1` (libmojolearn_unit_stats<suffix>) by `tools/ops/capi_build.sh --split`; it exports
ONE symbol, `mjunit_stats_v1`, and no mojolearn_* symbol.

THE STATEMENTS ARE THE SINGLE LIBRARY'S: for this unit's families exactly the dispatch of
core/member_route_resolve.mojo (`member_route_refusal`'s family rules, `_member_route_rows`) and of
core/function_route_rows.mojo (`function_rows_route`), in the same order and calling the same rows functions
(capi/split/unit_neural.mojo's note). No family here depends on a kind, writes route words or is late-bound.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail,
)
from core.split_unit_names import SPLIT_UNIT_STATS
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
from survival.member_route_rows_surv import surv_route_serves, surv_route, surv_route_refusal
from mixedmodels.member_route_rows_p3mixbayes import p3mixbayes_route_serves, p3mixbayes_route
from nlme.member_route_rows_p3nlme import p3nlme_route_serves, p3nlme_route
from geostat.member_route_rows_p3geo import p3geo_route_serves, p3geo_route
from randstreams.member_route_rows_p3rand import p3rand_route_serves, p3rand_route, p3rand_route_refusal
from biomed.member_route_rows_biomed import biomed_route_serves, biomed_route, biomed_route_refusal
from covariance.member_route_rows_new_finance import finance_route_serves, finance_route
from causal.member_route_rows_causal import causal_route_serves, causal_route, causal_route_refusal
from survival.function_rows_f2b import fn_f2b_route_serves, fn_f2b_route
from pkpd.function_rows_f5 import fn_f5_route_serves, fn_f5_route
from causal.function_rows_f6c import fn_f6c_route_serves, fn_f6c_route  # lane untangle2-meta O6: F6a's causal table
from bayes.function_rows_f6b import fn_f6b_route_serves, fn_f6b_route
from nlme.function_rows_p3nlme import fn_p3nlme_route_serves, fn_p3nlme_route
from portfolio.function_rows_new_finance import fn_new_finance_route_serves, fn_new_finance_route
from spatial.function_rows_distance import fn_distance_route_serves, fn_distance_route  # lane w530-t3
from biomed.function_rows_biomed import fn_biomed_route_serves, fn_biomed_route
from randstreams.function_rows_datasets import fn_datasets_route_serves, fn_datasets_route  # lane w743
from optimize.function_rows_search import fn_optimize_search_route_serves, fn_optimize_search_route  # lane w750
# the front's calls into this unit (lane split-seams-b: core/seam_ids_b.mojo), answered by the family modules (Graph's
# admission answer, cluster/member_admit_stats.mojo, is the cluster unit's since lane untangle2-meta)
from nlme.state_ops_nlme import state_ops_nlme_answer
from pkpd.seam_pkpd_answer import pkpd_seam_answer  # lane untangle2-map: the pkpd table for the linalg row (501)
# audit w769: wasserstein_distance_nd's linear program (optimize/seam_transport.mojo), by linprog's own run
from core.seam_ids_u3 import SEAM_TRANSPORT_LP
from optimize.transport_lp import transport_optimum
# lane w780: linkage's distances by a metric's name (spatial/seam_condensed.mojo), by pdist's own run
from core.seam_ids_u3 import SEAM_CONDENSED_DISTANCES
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from spatial.distance_fn_entry import distance_condensed
# lane w816: sobol_indices' points and a UserObjective's values at them (optimize/seam_program_points.mojo)
from core.seam_ids_u3 import SEAM_PROGRAM_VALUES, SEAM_SOBOL_POINTS
from optimize.program_points import program_values, sobol_points

#: core/member_route_resolve.mojo MEMBER_ROUTE_KIND_NONE.
comptime _KIND_NONE = -1


@always_inline
def _with_kind(var plan: MemberPlan, kind: Int) -> MemberPlan:
    """core/member_route_resolve.mojo `_with_kind`."""
    if kind >= 0:
        plan.kind = kind
    return plan^


def _refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """`member_route_refusal`'s family rules for this unit's families, in the resolver's order; the families with no
    rule of their own (MixedModels, Bayes, Nlme, Geostat, Covariance) answer "" there too."""
    if surv_route_serves(family):
        return surv_route_refusal(family, device, mode, vendor)
    if p3rand_route_serves(family):
        return p3rand_route_refusal(family, device, mode, vendor)
    if biomed_route_serves(family):
        return biomed_route_refusal(family, device, mode, vendor)
    if causal_route_serves(family):
        return causal_route_refusal(family, device, mode, vendor)
    return String("")


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """`_member_route_rows` for this unit's families, in the resolver's order."""
    if surv_route_serves(family):
        return _with_kind(surv_route(family, device, mode, vendor), kind)
    if p3mixbayes_route_serves(family):
        return _with_kind(p3mixbayes_route(family, device, mode, vendor), kind)
    if p3nlme_route_serves(family):
        return _with_kind(p3nlme_route(family, device, mode, vendor), kind)
    if p3geo_route_serves(family):
        return _with_kind(p3geo_route(family, device, mode, vendor), kind)
    if p3rand_route_serves(family):
        return _with_kind(p3rand_route(family, device, mode, vendor), kind)
    if biomed_route_serves(family):
        return _with_kind(biomed_route(family, device, mode, vendor), kind)
    if finance_route_serves(family):
        return _with_kind(finance_route(family, device, mode, vendor), kind)
    if causal_route_serves(family):
        return _with_kind(causal_route(family, device, mode, vendor), kind)
    raise Error("RuntimeError: mojolearn core: the " + member_family_name(family) + " member family (" + String(family)
        + ") is not in the stats unit (an internal error: the tables of this build disagree; please report it)")


def _function_route(table_at: Int, route_at: Int) raises:
    """`function_rows_route` for this unit's tables, in the dispatch's order."""
    var table = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=table_at)
    if fn_f2b_route_serves(table[]):
        split_put_function_route(route_at, fn_f2b_route(table[]))
    elif fn_f5_route_serves(table[]):
        split_put_function_route(route_at, fn_f5_route(table[]))
    elif fn_f6c_route_serves(table[]):
        split_put_function_route(route_at, fn_f6c_route(table[]))
    elif fn_f6b_route_serves(table[]):
        split_put_function_route(route_at, fn_f6b_route(table[]))
    elif fn_p3nlme_route_serves(table[]):
        split_put_function_route(route_at, fn_p3nlme_route(table[]))
    elif fn_distance_route_serves(table[]):  # lane w530-t3
        split_put_function_route(route_at, fn_distance_route(table[]))
    elif fn_new_finance_route_serves(table[]):
        split_put_function_route(route_at, fn_new_finance_route(table[]))
    elif fn_biomed_route_serves(table[]):
        split_put_function_route(route_at, fn_biomed_route(table[]))
    elif fn_datasets_route_serves(table[]):  # lane w743
        split_put_function_route(route_at, fn_datasets_route(table[]))
    elif fn_optimize_search_route_serves(table[]):  # lane w750
        split_put_function_route(route_at, fn_optimize_search_route(table[]))
    else:
        raise Error("RuntimeError: mojolearn core: the function entry table '" + table[] + "' is not in the stats "
            + "unit (an internal error: the tables of this build disagree; please report it)")


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses; each family
    module answers its own seams (`*_answer`: True when the seam is its)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_stats.mojo)
        return
    if state_ops_nlme_answer(seam, aa, na, pp, np):
        return
    if pkpd_seam_answer(seam, aa, na, pp, np):  # lane untangle2-map: pkpd/seam_pkpd.mojo (501), once per function plan
        return
    if seam == SEAM_TRANSPORT_LP:  # audit w769: once per wasserstein_distance_nd call
        transport_optimum(split_int(aa, na, 0), split_int(aa, na, 1), split_int(pp, np, 1), split_int(pp, np, 2),
                          split_int(aa, na, 2))
        return
    if seam == SEAM_CONDENSED_DISTANCES:  # lane w780: once per linkage / optimal_leaf_ordering call that needs it
        distance_condensed[not MEMBER_ROUTE_COLUMN_HOST](split_int(aa, na, 0), split_int(pp, np, 1),
                                                         split_int(pp, np, 2), split_int(pp, np, 3),
                                                         split_int(aa, na, 1))
        return
    if seam == SEAM_SOBOL_POINTS:  # lane w816: once per sobol_indices call of a function, and the next one
        sobol_points(split_int(aa, na, 0), split_int(pp, np, 1), split_int(pp, np, 2),
                     MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[])
        return
    if seam == SEAM_PROGRAM_VALUES:
        var where = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var values = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = program_values(
            split_int(pp, np, 1), split_int(aa, na, 0), split_int(pp, np, 2), split_int(pp, np, 3), where[], values[])
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_stats(split_int(pp, np, 1)), aa, na)
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_stats(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise Error("RuntimeError: mojolearn core: the stats unit has no seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was last of eight)
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_STATS, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), _refusal(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, _KIND_NONE)  # no kind-dependent family here
    elif operation == SPLIT_OP_WORDS:
        pass  # no family of this unit has route words
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise Error("RuntimeError: mojolearn core: the stats unit has no operation " + String(operation))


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
