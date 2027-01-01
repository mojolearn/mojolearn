# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form of
capi/split/unit_neural.mojo): Ensemble (meta), Split, Conformal (late-bound: published at HELLO), CrossVendor (p1c;
the front clears its device-work address, as the single resolver does), and the parallel and cross_vendor function
tables. core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them.
A META member's nested estimators are made through the resolver, which in a split build asks their own units.
(Lane w540-p4, NO_DUPLICATES P4: the PARALLEL member family, the holders the retired forest predictor holder, the retired parallel query holder,
the retired reference-sharded k-NN holder and the retired distributed IVF holder, is gone: the estimators' own `devices` reach the drivers' entry of
the parallel function table; its route rows, its member entry and its construction hook were deleted with it.)
Exports `mjunit_meta_v1` only."""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import MEMBER_FAMILY_CONFORMAL, member_family_name
from core.member_late_entry import member_late_publish
from core.nested_regressor import NESTED_REGRESSOR_LATE_KEY  # lane w849
from ensemble.nested_regressor_entry import nested_regressor_v1
from core.nested_start import NESTED_START_LATE_KEY  # lane w1072
from ensemble.nested_start_entry import nested_start_v1
from core.meta_fitted_copy import meta_walk_copy_v1
from core.meta_fitted_copy_late import META_WALK_COPY_LATE_KEY
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_META
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_meta.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_meta import schema_rows_meta
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_meta.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_meta import function_schema_rows_meta
from core.split_unit_fn import split_put_function_route
from ensemble.member_route_rows_meta import meta_route_serves, meta_route, meta_route_refusal
from model_selection.member_route_rows_split import split_route_serves, split_route, split_route_refusal
from conformal.member_route_rows_conformal import conformal_route_serves, conformal_route, conformal_route_refusal
from training.member_route_rows_p1c import p1c_route_serves, p1c_route, p1c_route_refusal
# lane w520-d2: the estimator's devices and the placement record (was the p1a / p1b rows of the parallel_* functions)
from parallel.function_rows_devices import fn_devices_route_serves, fn_devices_route
from training.function_rows_p1c import fn_p1c_route_serves, fn_p1c_route
# lane untangle2-meta (O6): the conformal and resample function tables (F6a without its causal table, now the stats
# unit's causal/function_rows_f6c.mojo)
from conformal.function_rows_f6a import fn_f6a_route_serves, fn_f6a_route
# the late-bound members (core/member_late_entry.mojo)
from conformal.conformal_member import conformal_member_v1
# the front's calls into this unit (core/seam_meta.mojo: SPLIT_OP_SEAM, ids core/seam_ids_a.mojo), answered with the
# direct calls that module makes in the single library (lane split-seams-a)
from core.split_unit import SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK
from model_selection.split_member import split_member_answer
from conformal.front_seam_answer import front_seam_meta_answer  # lane untangle-front: a conformal held model's read
# this unit's schema hooks (generated into the split stage by tools/ops/capi_split.py from the map's hook_modules)
from core.split_hooks_meta import split_hooks_answer
from core.seam_ids_a import (
    SEAM_CROSS_VENDOR_PORT_WORD, SEAM_META_ADMIT_NAMED, SEAM_META_ADMIT_RENEW, SEAM_META_ADMIT_RESULT,
    SEAM_META_ADMIT_RELEASE, SEAM_META_CAUSAL_RELEASE, SEAM_META_FITTED_CLONE, SEAM_META_STATE_VIEW,
    SEAM_META_STATE_NESTED_PLAN, SEAM_META_STATE_NESTED_WORDS, SEAM_META_SEARCH_NOTICES_KEEP,
    SEAM_PAR_TWIN_RELEASE, SEAM_META_SEARCH_LOAD_BEST,
)
# lane w540-p4 (NO_DUPLICATES P4): a LanguageModelTrainer(devices=)'s training cell, asked by the lmbyte unit
from core.seam_ids_w57 import SEAM_BYTE_PARALLEL
from training.byte_parallel_entry import byte_parallel_run
from core.abi.abi_core import MemberMatrix
from core.member_labels_types import MemberLabels
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SchemaEstimator
from core.member_state_entry import MemberStatePtr
from core.result_array import ResultArray
from core.meta_words import MetaNested, MetaAdmitFit, MetaStateView
from training.cross_vendor_member import cross_vendor_port_word
from ensemble.meta_admit_named import meta_admit_named, meta_admit_renew, meta_admit_result
from ensemble.meta_admit import meta_admit_release
from ensemble.meta_admit import meta_admit_carry  # lane w37-audit
from core.seam_ids_a import SEAM_META_ADMIT_CARRY  # lane w37-audit
from ensemble.meta_admit_causal import meta_admit_causal_release
from ensemble.meta_admit_result import meta_fitted_clone_shaped  # lane w62a-audit: SEAM_META_FITTED_CLONE's shape
from model_selection.meta_admit_search import meta_search_notices_keep, meta_search_load_best
from model_selection.meta_admit_search import meta_iterimp_renew_v1  # lane w42-compile-fix: published at HELLO
from core.meta_iterimp_words import II_RENEW_LATE_KEY  # lane w42-compile-fix
from ensemble.ensemble_member import meta_state_view, meta_state_nested_plan, meta_state_nested_words
from ensemble.ensemble_member import meta_plan_foreign  # lane meta-rest (core/seam_meta_foreign.mojo)
from core.seam_ids_foreign import SEAM_META_PLAN_FOREIGN
from core.seam_ids_a import SEAM_META_NAMES_OUT  # lane w28-compose
from ensemble.meta_names_run import meta_names_out
from parallel.parallel_drive import par_twin_release_handle
# audit verify-parts: core/seam_verify.mojo's socket call (ids core/seam_ids_verify.mojo). Lane seams (2026-12-10): its
# IterativeImputer calls (SEAM_META_ITERIMP_STEPS, and lane iterimp-save's SEAM_META_ITERIMP_NESTED_PLAN) are the
# prep unit's, which compiles the owner (rule b: this root imported x_prep/meta_iterimp_owner.mojo for them)
from core.seam_ids_verify import SEAM_CROSS_SOCKET_OPEN
# lane untangle3 (O6, ids 606-607): the IterativeImputer owner's uses of the META member (ensemble/seam_meta_iterimp.mojo),
# answered by the META member's own module (already this unit's import: no new edge)
from ensemble.seam_meta_iterimp_answer import meta_iterimp_seam_answer
from training.cross_vendor_socket_run import cross_socket_open
# lane w816: pearsonr's bootstrap interval (seam 614, resample/seam_pearson_ci.mojo), by this unit's resample table
from core.msel_split_words import StBootstrap
from core.seam_ids_u3 import SEAM_PEARSON_CI
from resample.pearson_ci import pearson_bootstrap_intervals


comptime _IntAt = MutPointer[Int, MutUntrackedOrigin]
comptime _PlanAt = MutPointer[MemberPlan, MutUntrackedOrigin]
comptime _KeysAt = MutPointer[List[String], MutUntrackedOrigin]
comptime _ValuesAt = MutPointer[List[SchemaValue], MutUntrackedOrigin]


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM; core/seam_meta.mojo's split form): ints [seam id, words...],
    addresses as core/seam_ids_a.mojo lays them out; each answered with the direct call the single form makes.
    ORDER (audit2-seams, 2026-12-09): by how often the front asks, so a frequent seam pays no compare per cold id
    before it: per public call first (a META fit's renew, an attribute read's result, a notice read, a META state's
    free), then per param admission (the schema hooks), then per construction, save, load, digest or verify lane."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_META_ADMIT_RENEW:
        var y = MutPointer[MemberMatrix, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var keys = _KeysAt(unsafe_from_address=split_int(aa, na, 1))
        var values = _ValuesAt(unsafe_from_address=split_int(aa, na, 2))
        MutPointer[MetaAdmitFit, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = meta_admit_renew(
            MemberStatePtr(unsafe_from_address=split_int(pp, np, 1)), y[], split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4), keys[], values[])
    elif seam == SEAM_META_ADMIT_RESULT:
        var name = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = (
            meta_admit_result(MemberStatePtr(unsafe_from_address=split_int(pp, np, 1)), name[]))
    elif seam == SEAM_META_SEARCH_NOTICES_KEEP:
        meta_search_notices_keep(MemberStatePtr(unsafe_from_address=split_int(pp, np, 1)))
    elif seam == SEAM_META_NAMES_OUT:
        # lane w28-compose: a composition's get_feature_names_out (ensemble/meta_names_run.mojo)
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var keys = _KeysAt(unsafe_from_address=split_int(aa, na, 2))
        var values = _ValuesAt(unsafe_from_address=split_int(aa, na, 3))
        MutPointer[ResultArray, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))[] = meta_names_out(
            _PlanAt(unsafe_from_address=split_int(aa, na, 0))[], record[], split_int(pp, np, 1), keys[], values[])
    elif seam == SEAM_META_ADMIT_RELEASE:
        meta_admit_release(_PlanAt(unsafe_from_address=split_int(aa, na, 0))[])
    elif seam == SEAM_META_CAUSAL_RELEASE:
        meta_admit_causal_release(_PlanAt(unsafe_from_address=split_int(aa, na, 0))[])
    elif seam == SEAM_META_ADMIT_CARRY:
        # lane w37-audit: once per carried set_params of a fitted META (ensemble/meta_admit.mojo `meta_admit_carry`)
        meta_admit_carry(_PlanAt(unsafe_from_address=split_int(aa, na, 0))[],
                         _PlanAt(unsafe_from_address=split_int(aa, na, 1))[])
    elif seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)
    elif seam == SEAM_META_ADMIT_NAMED:
        var e = MutPointer[SchemaEstimator, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var keys = _KeysAt(unsafe_from_address=split_int(aa, na, 1))
        var values = _ValuesAt(unsafe_from_address=split_int(aa, na, 2))
        var nested = MutPointer[List[MetaNested], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
        _PlanAt(unsafe_from_address=split_int(aa, na, 4))[] = meta_admit_named(e[], keys[], values[], nested[])
    elif seam == SEAM_CROSS_VENDOR_PORT_WORD:
        _IntAt(unsafe_from_address=split_int(aa, na, 0))[] = cross_vendor_port_word(split_int(pp, np, 1))
    elif seam == SEAM_META_FITTED_CLONE:
        var keys = _KeysAt(unsafe_from_address=split_int(aa, na, 0))
        var values = _ValuesAt(unsafe_from_address=split_int(aa, na, 1))
        var src = _PlanAt(unsafe_from_address=split_int(aa, na, 2))
        var labels = MutPointer[List[MemberLabels], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
        # lane w62a-audit: address 5 the source's fitted shape (core/seam_ids_a.mojo SEAM_META_FITTED_CLONE)
        var shape = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))
        _IntAt(unsafe_from_address=split_int(aa, na, 4))[] = meta_fitted_clone_shaped(split_int(pp, np, 1), keys[],
            values[], src[], split_int(pp, np, 2), labels[], shape[], split_int(pp, np, 3))
    elif seam == SEAM_META_STATE_VIEW:
        MutPointer[MetaStateView, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = meta_state_view(
            split_int(pp, np, 1))
    elif seam == SEAM_META_STATE_NESTED_PLAN:
        _PlanAt(unsafe_from_address=split_int(aa, na, 0))[] = meta_state_nested_plan(split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4))
    elif seam == SEAM_META_STATE_NESTED_WORDS:
        var words = MutPointer[List[List[Float64]], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        meta_state_nested_words(split_int(pp, np, 1), words[])
    elif seam == SEAM_META_SEARCH_LOAD_BEST:
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = meta_search_load_best(
            _PlanAt(unsafe_from_address=split_int(aa, na, 0))[], split_int(pp, np, 1), split_int(pp, np, 2), record[],
            words[])
    elif seam == SEAM_PAR_TWIN_RELEASE:
        par_twin_release_handle(split_int(pp, np, 1))
    elif seam == SEAM_BYTE_PARALLEL:
        # lane w540-p4: a LanguageModelTrainer(devices=)'s training cell (training/seam_byte_parallel.mojo's split
        # form): the words after the seam id are the operation's (core/byte_parallel_words.mojo)
        if np < 2:
            raise Error("RuntimeError: mojolearn core: a devices training request has no operation")
        split_put_result(result, byte_parallel_run(pp + 8, np - 1))
    elif seam == SEAM_CROSS_SOCKET_OPEN:
        # audit verify-parts (core/seam_verify.mojo): once per loopback peer knock of a cross-vendor verify lane
        var host = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var wait = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        _IntAt(unsafe_from_address=split_int(aa, na, 2))[] = cross_socket_open(host[], split_int(pp, np, 1), wait[],
            split_int(pp, np, 2) != 0)
    elif seam == SEAM_META_PLAN_FOREIGN:
        # lane meta-rest (core/seam_meta_foreign.mojo): once per META node of a clone, save or pickle
        MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            meta_plan_foreign(split_int(pp, np, 1)))
    elif front_seam_meta_answer(seam, aa, na, pp, np):  # lane untangle-front: core/seam_capi_results.mojo (444)
        pass
    elif split_member_answer(seam, aa, na, pp, np):  # split-seams-b: core/seam_split.mojo
        pass
    elif seam == SEAM_PEARSON_CI:
        # lane w816 (resample/seam_pearson_ci.mojo): once per pearsonr interval with a BootstrapMethod
        split_put_result(result, pearson_bootstrap_intervals(split_int(aa, na, 0), split_int(aa, na, 1),
            split_int(aa, na, 2), bitcast[DType.float64](Int64(split_int(pp, np, 8))), split_int(pp, np, 1), split_int(pp, np, 2),
            StBootstrap(split_int(pp, np, 3), split_int(pp, np, 4), split_int(pp, np, 7), split_int(pp, np, 5)),
            split_int(pp, np, 6), split_int(pp, np, 9) != 0))
    elif not meta_iterimp_seam_answer(seam, aa, na, pp, np):  # lane untangle3 (606-607): after every per-call seam
        if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
            schema_rows_put(schema_rows_meta(split_int(pp, np, 1)), aa, na)
            return
        if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
            schema_rows_put(function_schema_rows_meta(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
            return
        raise split_not_here("meta", "seam " + String(seam))


def _refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    if meta_route_serves(family):
        return meta_route_refusal(family, device, mode, vendor)
    if split_route_serves(family):
        return split_route_refusal(family, device, mode, vendor)
    if p1c_route_serves(family):
        return p1c_route_refusal(family, device, mode, vendor)
    if conformal_route_serves(family):
        return conformal_route_refusal(family, device, mode, vendor)
    return String("")


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if meta_route_serves(family):
        return split_with_kind(meta_route(family, device, mode, vendor), kind)
    if split_route_serves(family):
        return split_with_kind(split_route(family, device, mode, vendor), kind)
    if conformal_route_serves(family):
        return split_with_kind(conformal_route(family, device, mode, vendor), kind)
    if p1c_route_serves(family):
        return split_with_kind(p1c_route(family, device, mode, vendor), kind)
    raise split_not_here("meta", "the " + member_family_name(family) + " member family")


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_devices_route_serves(table[]):
        split_put_function_route(route_at, fn_devices_route(table[]))
    elif fn_p1c_route_serves(table[]):
        split_put_function_route(route_at, fn_p1c_route(table[]))
    elif fn_f6a_route_serves(table[]):
        split_put_function_route(route_at, fn_f6a_route(table[]))
    else:
        raise split_not_here("meta", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    # audit2-seams (2026-12-09): SEAM first (asked per public call and per construction; it was tested after the seven
    # operations asked once per process, verify lane or route); the others after it in their order
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_META, aa, na)
        member_late_publish(MEMBER_FAMILY_CONFORMAL, conformal_member_v1)
        # lane w42-compile-fix: THE PER-STEP RENEW's entry, read by the prep unit's IterativeImputer (core/seam_meta_state.mojo
        # `seam_meta_iterimp_publish` is the single library's publisher)
        member_late_publish(II_RENEW_LATE_KEY, meta_iterimp_renew_v1)
        # lane w849: RANSACRegressor's nested regressor, read by the linear unit
        member_late_publish(NESTED_REGRESSOR_LATE_KEY, nested_regressor_v1)
        # lane w1072: the estimator a boosting starts from (init=), read by the gbdt unit
        member_late_publish(NESTED_START_LATE_KEY, nested_start_v1)
        # the walk of a state that holds states, for a mint in a library that holds no walk (core/seam_meta_walk.mojo)
        member_late_publish(META_WALK_COPY_LATE_KEY, meta_walk_copy_v1)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), _refusal(split_int(pp, np, 0), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_shards(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_conformal(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_drawn(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: the selectors over an estimator
            handled = rule_rows_selectors(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # (last: why a class of any family has no rule)
            handled = rule_rows_reasons(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("meta", "operation " + String(operation))


# lanes w1110b, w1110d: the derivative rules of the sums of shards (training/rule_rows_shards.mojo), of the conformal intervals
# (conformal/rule_rows_conformal.mojo) and of drawn rows (resample/rules_drawn.mojo) live with them and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from conformal.rule_rows_conformal import rule_rows_conformal
from ensemble.rule_rows_reasons import rule_rows_reasons
from ensemble.rule_rows_selectors import rule_rows_selectors
from resample.rules_drawn import rule_rows_drawn
from training.rule_rows_shards import rule_rows_shards


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_meta_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                   context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
