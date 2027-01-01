# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FRONT'S CALLS INTO THE META FAMILIES (lane split-seams-a, round 3, 2026-12-08; the form of core/seam_neural.mojo):
the places the core's shared code (the C entry, core/member_state_ops.mojo, core/member_host_params.mojo,
core/member_meta_archive.mojo, core/conformal_held_result.mojo) calls a META member's own body: Ensemble's admission by
name, its fit-time admission, its RESULT attributes, its plan store's release, a fitted nested clone, a fitted META's
nested view and a loaded META's nested plans and words, a search's notices. In the single library they are these direct calls, inlined (@always_inline: the same code as
before, no call added). A split build stages capi/split/front/core/seam_meta.mojo over this file: the same names, each
call made through the meta unit's entry (core/split_unit.mojo SPLIT_OP_SEAM; ids in core/seam_ids_a.mojo), so the front
compiles no META member. The words and types they take are core/meta_words.mojo's (model-free, both sides).

Each is called once per construction, fit admission, attribute read, free, save, load, notice read or verify lane run
(each wrapper says which); none is on a fit's inner loop, a predict's or a step's path.
"""
from core.abi.abi_core import MemberPlan, MemberMatrix
from core.member_labels_types import MemberLabels
from core.member_schema_types import SchemaValue, SchemaEstimator
from core.member_state_entry import MemberStatePtr
from core.result_store import ResultArray
from core.meta_words import MetaNested, MetaAdmitFit, MetaStateView
from ensemble.meta_admit_named import meta_admit_named, meta_admit_renew, meta_admit_result
from ensemble.meta_admit import meta_admit_release
from ensemble.meta_admit import meta_admit_carry  # lane w37-audit: THE CARRIED FIT'S ENTRY
from ensemble.meta_admit_causal import meta_admit_causal_release
from ensemble.meta_admit_result import meta_fitted_clone_shaped  # lane w62a-audit: the source's fitted shape kept
from model_selection.meta_admit_search import meta_search_notices_keep, meta_search_load_best
from ensemble.ensemble_member import meta_state_view, meta_state_nested_plan, meta_state_nested_words
from ensemble.meta_names_run import meta_names_out  # lane w28-compose
from core.meta_words import meta_names_serves
from core.member_schema_state import MemberSchemaRecord
# (the Parallel / Conformal state calls of core/member_state_ops.mojo are core/seam_meta_state.mojo, the cross-vendor
# port word of core/core_verify.mojo is core/seam_cross_vendor.mojo: conformal_member imports member_host_params, which
# imports this module, so one module each keeps the import graph free of a cycle)


@always_inline
def seam_meta_admit_named(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                          mut nested: List[MetaNested]) raises -> MemberPlan:
    """core/meta_admit_named.mojo `meta_admit_named` (once per META construction by name)."""
    return meta_admit_named(e, keys, values, nested)


@always_inline
def seam_meta_admit_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                          fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    """core/meta_admit_named.mojo `meta_admit_renew` (once per fit of a state `meta_admit_renews` names)."""
    return meta_admit_renew(entry, y, classes, rows, cols, fit_keys, fit_values)


@always_inline
def seam_meta_admit_result(entry: MemberStatePtr, name: String) raises -> List[ResultArray]:
    """core/meta_admit_named.mojo `meta_admit_result` (once per RESULT attribute read of a META state)."""
    return meta_admit_result(entry, name)


@always_inline
def seam_meta_names_serves(plan: MemberPlan) -> Bool:
    """core/meta_words.mojo `meta_names_serves` (lane w28-compose: once per NAMES call; model-free)."""
    return meta_names_serves(plan)


@always_inline
def seam_meta_names_out(plan: MemberPlan, record: MemberSchemaRecord, state: Int, keys: List[String],
                        values: List[SchemaValue]) raises -> ResultArray:
    """ensemble/meta_names_run.mojo `meta_names_out` (lane w28-compose: get_feature_names_out of a Pipeline,
    FeatureUnion or ColumnTransformer, once per call)."""
    return meta_names_out(plan, record, state, keys, values)


@always_inline
def seam_meta_admit_release(plan: MemberPlan):
    """core/meta_admit.mojo `meta_admit_release` (once per free or failed construction; a plan of another family
    pays `meta_admit_handle`'s compare)."""
    meta_admit_release(plan)


@always_inline
def seam_meta_admit_carry(from_plan: MemberPlan, to_plan: MemberPlan):
    """ensemble/meta_admit.mojo `meta_admit_carry` (lane w37-audit: the old entry of a carried set_params adopted by the
    new state's entry; once per carried set_params of a fitted META)."""
    meta_admit_carry(from_plan, to_plan)


@always_inline
def seam_meta_admit_causal_release(plan: MemberPlan):
    """core/meta_admit_causal.mojo `meta_admit_causal_release` (once per failed construction)."""
    meta_admit_causal_release(plan)


@always_inline
def seam_meta_fitted_clone(index: Int, keys: List[String], values: List[SchemaValue], src: MemberPlan, src_state: Int,
                           labels: List[MemberLabels], fitted_shape: List[Int], y_dtype: Int) raises -> Int:
    """core/meta_admit_result.mojo `meta_fitted_clone_shaped` (once per handle read of a fitted nested estimator).
    `fitted_shape` (lane w62a-audit): the source state's own `record.fitted_shape`, kept by a META clone (an Ensemble
    state has no shape reading of its own, so a clone of a fitted nested meta-estimator refused n_features_in_); a
    leaf clone ignores it."""
    return meta_fitted_clone_shaped(index, keys, values, src, src_state, labels, fitted_shape, y_dtype)


@always_inline
def seam_meta_state_view(state: Int) raises -> MetaStateView:
    """core/ensemble_member.mojo `meta_state_view` (once per attribute read, clone or save of a fitted META)."""
    return meta_state_view(state)


@always_inline
def seam_meta_state_nested_plan(state: Int, u: Int, family: Int, kind: Int) raises -> MemberPlan:
    """core/ensemble_member.mojo `meta_state_nested_plan` (once per nested state of a META load)."""
    return meta_state_nested_plan(state, u, family, kind)


@always_inline
def seam_meta_state_nested_words(state: Int, words: List[List[Float64]]) raises:
    """core/ensemble_member.mojo `meta_state_nested_words` (once per META load)."""
    meta_state_nested_words(state, words)


@always_inline
def seam_meta_search_load_best(plan: MemberPlan, outer: Int, u: Int, record: MemberSchemaRecord,
                               words: List[Float64]) raises -> List[Int]:
    """model_selection/meta_admit_search.mojo `meta_search_load_best` (once per loaded search with a grid)."""
    return meta_search_load_best(plan, outer, u, record, words)


@always_inline
def seam_meta_holders_open() raises:
    """(lane w1072) Before a load makes a class of another family over an estimator it fits inside its own fit
    (RANSACRegressor, GradientBoosting*(init=...)): nothing here, core/seam_meta_state.mojo `seam_meta_publish_loads`
    published the entries such a class calls when the load began. A split build opens the meta unit, whose HELLO
    publishes them."""
    pass


@always_inline
def seam_meta_search_notices_keep(entry: MemberStatePtr) raises:
    """core/meta_admit_search.mojo `meta_search_notices_keep` (once per notice read of a search)."""
    meta_search_notices_keep(entry)


