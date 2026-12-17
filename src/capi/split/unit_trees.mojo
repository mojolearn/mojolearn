# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREES FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form of
capi/split/unit_neural.mojo): Forest (core/member_route_rows_forest.mojo), Tree, ExtraTrees, Dart, IsolationForest
(fam2c), Gbdt (p3gbdt: its own kind rule), Explain (late-bound: published at HELLO), and the catboost auto-rate function
table. The statements of core/member_route_resolve.mojo and core/function_route_rows.mojo for them, in the same order.
Exports `mjunit_trees_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import MEMBER_FAMILY_EXPLAIN, member_family_name
from core.member_late_entry import member_late_publish
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_library_refusal, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_TREES
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_trees.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_trees import schema_rows_trees
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_trees.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_trees import function_schema_rows_trees
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_trees import verify_trees_answer
from xtrees.archive_unit_trees import archive_unit_trees_answer
from xtrees.member_admit_trees import member_admit_trees_answer
from ensemble.host_forest_admit import host_forest_admit_answer
from core.split_unit_fn import split_put_function_route
from ensemble.member_route_rows_forest import forest_route_serves, forest_route_row
from xtrees.member_route_rows_fam2c import fam2c_route_serves, fam2c_route
from gbdt.member_route_rows_p3gbdt import p3gbdt_route_serves, p3gbdt_route, p3gbdt_route_refusal
from xtrees.member_route_rows_explain import explain_route_serves, explain_route_kind
from gbdt.function_rows_p3gbdt import fn_p3gbdt_route_serves, fn_p3gbdt_route
# Explain's member (late-bound: core/member_late_entry.mojo)
from xtrees.explain_member import explain_member_v1
# the front's calls into this unit (SPLIT_OP_SEAM, lane split-seams-a): this unit's schema hooks (SEAM_SCHEMA_HOOK,
# core/split_hooks_trees.mojo, generated into the split stage by tools/ops/capi_split.py from the map's hook_modules)
from core.split_unit import SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK
from core.split_hooks_trees import split_hooks_answer
# core/seam_dart.mojo (ids core/seam_ids_a.mojo), answered with the direct call it makes in the single library
from core.seam_ids_a import SEAM_DART_SCHEMA_FINISH
from gbdt.trees_dart_new_words import dart_schema_finish_words
from xtrees.front_seam_answer import front_seam_trees_answer  # lane untangle-front: DecisionTree's schema finish
# lane untangle2-meta: the trees glue handed to the META rows / model-selection store entries (xtrees/seam_trees_glue.mojo)
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_meta import SEAM_TREES_GLUE, SEAM_RSF_HOST_TABLE, SEAM_RSF_DEVICE_TABLE, SEAM_RSF_RELEASE
from xtrees.glue_runs import x_trees_glue_v1
# lane untangle2-meta (O1): the random survival forest's tables, now trees code, handed to the Survx route row
# (ensemble/seam_rsf.mojo)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from ensemble.rsf_host_native import rsf_native_v1 as rsf_host_native_v1
from ensemble.rsf_native import rsf_native_v1 as rsf_device_native_v1
from ensemble.rsf_release_entry import survx_rsf_release_v1
# lane untangle3 (O2 of untangle2-meta): one AdaBoost fit's rounds, asked by the META member once per fit
# (xtrees/seam_ada_fit.mojo), run here where the forest member's run is compiled
from core.seam_ids_u3 import SEAM_META_ADA_FIT
from xtrees.trees_ada_plan import AdaFitPlan, AdaFitResult
from xtrees.trees_ada_fit_run import ada_fit_run
from core.split_unit import split_code_of


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): ints [seam id, words...], addresses as
    core/seam_ids_a.mojo lays them out."""
    var seam = split_int(pp, np, 0)
    # audit2-seams (2026-12-09): the per-public-call admission first (x deferred, value, after_xy, weights: it was
    # behind the hook, DART and archive compares), then per param admission, per construction, per save / load
    if member_admit_trees_answer(seam, aa, na, pp, np):
        return
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)
        return
    if seam == SEAM_DART_SCHEMA_FINISH:
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        dart_schema_finish_words(split_int(pp, np, 1), words[])
        return
    # the front's archive and host-forest calls (split-seams-b: core/seam_ids_b.mojo)
    if archive_unit_trees_answer(seam, aa, na, pp, np):
        return
    if host_forest_admit_answer(seam, aa, na, pp, np):
        return
    if front_seam_trees_answer(seam, aa, na, pp, np):  # lane untangle-front: core/seam_schema_finish.mojo (436)
        return
    if seam == SEAM_META_ADA_FIT:
        # lane untangle3 (xtrees/seam_ada_fit.mojo, id 600): once per AdaBoost fit: after every per-call seam above,
        # before the per-process tables below (audit untangle3); the caller's plan and result by address, the single
        # form's statement
        var plan = MutPointer[AdaFitPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var fitted = MutPointer[AdaFitResult, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        fitted[] = ada_fit_run(plan[])
        return
    # lane untangle2-meta (audit, 2026-12-09): the per-process asks of seams 540-543 come LAST, so the per-call
    # admission and archive seams above pay no added compare
    if seam == SEAM_TREES_GLUE:
        # lane untangle2-meta (xtrees/seam_trees_glue.mojo, id 540): the glue's code address, asked once per process
        # and section by the META rows / model-selection store entries (SplitTreesGlue keeps it)
        split_put_result(result, split_code_of(x_trees_glue_v1))
        return
    if seam == SEAM_RSF_HOST_TABLE or seam == SEAM_RSF_DEVICE_TABLE or seam == SEAM_RSF_RELEASE:
        # lane untangle2-meta (ensemble/seam_rsf.mojo, ids 541-543): the RSF tables the Survx route row names, each on
        # the column where the single library's row names it (host table: CPU column; device table and release: GPU)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            if seam != SEAM_RSF_HOST_TABLE:
                raise split_not_here("trees", "the RSF device entries on the CPU column")
            split_put_result(result, split_code_of(rsf_host_native_v1))
        else:
            if seam == SEAM_RSF_HOST_TABLE:
                raise split_not_here("trees", "the RSF host table on a GPU column")
            if seam == SEAM_RSF_DEVICE_TABLE:
                split_put_result(result, split_code_of(rsf_device_native_v1))
            else:
                split_put_result(result, split_code_of(survx_rsf_release_v1))
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_trees(split_int(pp, np, 1)), aa, na)
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_trees(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("trees", "seam " + String(seam))


def _refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    if p3gbdt_route_serves(family):
        return p3gbdt_route_refusal(family, kind, device, mode, vendor)  # (the HostGBDT kind rule went with HostGBDT, 2026-12-17)
    return String("")


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if p3gbdt_route_serves(family):
        return p3gbdt_route(family, kind, device, mode, vendor)  # sets plan.kind itself
    if fam2c_route_serves(family):
        return split_with_kind(fam2c_route(family, device, mode, vendor), kind)
    if forest_route_serves(family):
        # core/member_route_resolve.mojo `_own_route`: the library's rules, then the row
        var refusal = split_library_refusal(device, mode, vendor)
        if refusal.byte_length() > 0:
            raise Error(refusal)
        return split_with_kind(forest_route_row(family, device, mode, vendor), kind)
    if explain_route_serves(family):
        return split_with_kind(explain_route_kind(family, kind, device, mode, vendor), kind)
    raise split_not_here("trees", "the " + member_family_name(family) + " member family")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    # audit2-seams (2026-12-09): SEAM first (asked per public call; it was tested after the seven operations asked once
    # per process, verify lane, route or function plan); the others after it in their order
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
        return
    if operation == SPLIT_OP_VERIFY:
        verify_trees_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_trees.mojo)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_TREES, aa, na)
        member_late_publish(MEMBER_FAMILY_EXPLAIN, explain_member_v1)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), _refusal(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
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
            raise split_not_here("trees", "the function entry table '" + table[] + "'")
        split_put_function_route(split_int(aa, na, 1), fn_p3gbdt_route(table[]))
        split_put_result(result, 1)
    else:
        raise split_not_here("trees", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_trees import TREES_GUARDS_OK


@export
def mjunit_trees_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
