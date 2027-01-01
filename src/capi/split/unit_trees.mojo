# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREES FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form of
capi/split/unit_neural.mojo): Forest (ensemble/member_route_rows_forest.mojo), Tree, ExtraTrees, Dart and
IsolationForest (fam2c). The statements of core/member_route_resolve.mojo for them, in the same order. Exports
`mjunit_trees_v1` only.

CUT ON 2026-12-28 (lane w981; its host compile took 221 s). The unit held seven families and instantiated every one's
entries. It is three units by what the entries instantiate, so that none compiles an entry another does:
  trees    (this root)                      the forest entries (RandomForest's and ExtraTrees', in which a tree and
                                            DART's members also fit), the DART and IsolationForest entries, their five
                                            members; AdaBoost's rounds and the random survival forest's tables, which
                                            run the forest member's run
  gbdt     (capi/split/unit_gbdt.mojo)      Gbdt and the catboost auto-rate table: gbdt/'s own entries
  explain  (capi/split/unit_explain.mojo)   Explain, and the x_trees glue entry its route runs on (TreeSHAP, the
                                            imported models, the forests' auxiliary queries)
The glue was compiled here because four rows named it by import. They name it through xtrees/seam_trees_glue.mojo now,
the seam the META rows already used: the single library inlines the same value; here the explain unit's address is
asked once per process and section and is one acquire load per route afterwards.

WHAT A CALL PAYS. A route is asked of the unit that holds the family, once per construction, as before; a route of a
Forest, Tree, ExtraTrees or Dart reads the glue's address with one acquire load (once per construction; a member's
calls of the glue go through the route's EntryRef as they did). The admission, model file and schema seams are
answered with fewer compares before them than the one root had; the booster's model files are the gbdt unit's own
module (gbdt/archive_unit_gbdt.mojo, lane w1083)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_library_refusal, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_TREES
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_trees.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_trees import schema_rows_trees
from xtrees.archive_unit_trees import archive_unit_trees_answer
from xtrees.member_admit_trees import member_admit_trees_answer
from ensemble.host_forest_admit import host_forest_admit_answer
from ensemble.member_route_rows_forest import forest_route_serves, forest_route_row
from xtrees.member_route_rows_fam2c import fam2c_route_serves, fam2c_route
# the front's calls into this unit (SPLIT_OP_SEAM, lane split-seams-a): this unit's schema hooks (SEAM_SCHEMA_HOOK,
# core/split_hooks_trees.mojo, generated into the split stage by tools/ops/capi_split.py from the map's hook_modules)
from core.split_unit import SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK
from core.split_hooks_trees import split_hooks_answer
# core/seam_dart.mojo (ids core/seam_ids_a.mojo), answered with the direct call it makes in the single library
from core.seam_ids_a import SEAM_DART_SCHEMA_FINISH
from gbdt.trees_dart_new_words import dart_schema_finish_words
from xtrees.front_seam_answer import front_seam_trees_answer  # lane untangle-front: DecisionTree's schema finish
# lane untangle2-meta (O1): the random survival forest's tables, trees code, handed to the Survx route row
# (ensemble/seam_rsf.mojo)
from core.seam_ids_meta import SEAM_RSF_HOST_TABLE, SEAM_RSF_DEVICE_TABLE, SEAM_RSF_RELEASE
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from ensemble.rsf_host_native import rsf_native_v1 as rsf_host_native_v1
from ensemble.rsf_native import rsf_native_v1 as rsf_device_native_v1
from ensemble.rsf_release_entry import survx_rsf_release_v1
# lane untangle3 (O2 of untangle2-meta): one AdaBoost fit's rounds, asked by the META member once per fit
# (xtrees/seam_ada_fit.mojo), run here where the forest member's run is compiled
from core.seam_ids_u3 import SEAM_META_ADA_FIT
from xtrees.trees_ada_plan import AdaFitPlan, AdaFitResult
from xtrees.trees_ada_fit_run import ada_fit_into
from core.split_unit import split_code_of
# lanes w1249 and w1250: the derivative rules of the trees' answers through their fit (ensemble/rule_rows_trees.mojo) and of DART's
# (gbdt/rule_rows_dart.mojo) live with them and are answered here (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from ensemble.rule_rows_trees import rule_rows_trees
from gbdt.rule_rows_dart import rule_rows_dart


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
        ada_fit_into(plan[], fitted[])
        return
    # lane untangle2-meta (audit, 2026-12-09): the per-process asks of seams 541-543 come LAST, so the per-call
    # admission and archive seams above pay no added compare (lane w981: the glue's address, 540, is the explain unit's)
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
    raise split_not_here("trees", "seam " + String(seam))


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if fam2c_route_serves(family):
        return split_with_kind(fam2c_route(family, device, mode, vendor), kind)
    if forest_route_serves(family):
        # core/member_route_resolve.mojo `_own_route`: the library's rules, then the row
        var refusal = split_library_refusal(device, mode, vendor)
        if refusal.byte_length() > 0:
            raise Error(refusal)
        return split_with_kind(forest_route_row(family, device, mode, vendor), kind)
    raise split_not_here("trees", "the " + member_family_name(family) + " member family")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    # audit2-seams (2026-12-09): SEAM first (asked per public call; it was tested after the operations asked once per
    # process, route or function plan); the others after it in their order
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_TREES, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # no rule of their own (the trees root's `_refusal` for them)
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var ask = rule_ask_at(split_int(aa, na, 0))
        var handled = rule_rows_trees(split_int(pp, np, 0), ask[], made[]) or rule_rows_dart(split_int(pp, np, 0), ask[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        # (lane w981: no function table is left here: the catboost auto-rate table is the gbdt unit's)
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
