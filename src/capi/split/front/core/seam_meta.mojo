# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_meta.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names, each call made through the meta unit's entry (core/split_unit.mojo
SPLIT_OP_SEAM; capi/split/unit_meta.mojo answers with the direct call). Once per construction, fit admission, attribute
read, free, save, load, notice read or verify lane run (the single form's notes); the unit is opened at its first use
and kept, then each call is one acquire load and one indirect call. The calls every state's free or failed
construction makes ask a model-free question first (core/meta_words.mojo `meta_admit_handle`, the family word), so a state of another family never opens the meta unit. Imports no META
member: the words and types are core/meta_words.mojo's."""
from core.abi.abi_core import MemberPlan, MemberMatrix
from core.member_labels_types import MemberLabels
from core.member_schema_types import SchemaValue, SchemaEstimator
from core.member_state_entry import MemberStatePtr
from core.member_families import MEMBER_FAMILY_CAUSAL
from core.result_store import ResultArray
from core.meta_words import MetaNested, MetaAdmitFit, MetaStateView, meta_admit_handle
from core.split_unit import split_unit_seam, split_unit_entry
from core.split_unit_names import SPLIT_UNIT_META
from core.seam_ids_a import (
    SEAM_META_ADMIT_NAMED, SEAM_META_ADMIT_RENEW, SEAM_META_ADMIT_RESULT, SEAM_META_ADMIT_RELEASE,
    SEAM_META_CAUSAL_RELEASE, SEAM_META_FITTED_CLONE, SEAM_META_STATE_VIEW, SEAM_META_STATE_NESTED_PLAN,
    SEAM_META_STATE_NESTED_WORDS, SEAM_META_SEARCH_NOTICES_KEEP, SEAM_META_SEARCH_LOAD_BEST,
)
from core.seam_ids_a import SEAM_META_NAMES_OUT  # lane w28-compose
from core.seam_ids_a import SEAM_META_ADMIT_CARRY  # lane w37-audit
from core.meta_words import meta_names_serves
from core.member_schema_state import MemberSchemaRecord


def seam_meta_admit_named(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                          mut nested: List[MetaNested]) raises -> MemberPlan:
    var plan = MemberPlan()
    var addresses: List[Int] = [Int(Pointer(to=e)), Int(Pointer(to=keys)), Int(Pointer(to=values)),
        Int(Pointer(to=nested)), Int(Pointer(to=plan))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_ADMIT_NAMED, addresses, ints^)
    _ = e
    _ = keys
    _ = values
    _ = nested
    return plan^


def seam_meta_admit_renew(entry: MemberStatePtr, y: MemberMatrix, classes: Int, rows: Int, cols: Int,
                          fit_keys: List[String], fit_values: List[SchemaValue]) raises -> MetaAdmitFit:
    var fit = MetaAdmitFit()
    var addresses: List[Int] = [Int(Pointer(to=y)), Int(Pointer(to=fit_keys)),
        Int(Pointer(to=fit_values)), Int(Pointer(to=fit))]
    var ints: List[Int] = [Int(entry), classes, rows, cols]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_ADMIT_RENEW, addresses, ints^)
    _ = y
    _ = fit_keys
    _ = fit_values
    return fit^


def seam_meta_admit_result(entry: MemberStatePtr, name: String) raises -> List[ResultArray]:
    var out = List[ResultArray]()
    var addresses: List[Int] = [Int(Pointer(to=name)), Int(Pointer(to=out))]
    var ints: List[Int] = [Int(entry)]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_ADMIT_RESULT, addresses, ints^)
    _ = name
    return out^


def seam_meta_admit_release(plan: MemberPlan):
    if meta_admit_handle(plan) == 0:
        return  # names no plan store entry: the single form's `meta_admit_release` does nothing either
    try:
        var addresses: List[Int] = [Int(Pointer(to=plan))]
        var ints = List[Int]()
        _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_ADMIT_RELEASE, addresses, ints^)
        _ = plan
    except:
        pass  # never raises, as `meta_admit_release`: the meta unit made this plan, so it is open


def seam_meta_admit_carry(from_plan: MemberPlan, to_plan: MemberPlan):
    if meta_admit_handle(from_plan) == 0:
        return  # names no plan store entry: the single form's `meta_admit_carry` does nothing either
    try:
        var addresses: List[Int] = [Int(Pointer(to=from_plan)), Int(Pointer(to=to_plan))]
        var ints = List[Int]()
        _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_ADMIT_CARRY, addresses, ints^)
        _ = from_plan
        _ = to_plan
    except:
        pass  # never raises, as `meta_admit_carry`: the meta unit made both plans, so it is open


def seam_meta_admit_causal_release(plan: MemberPlan):
    if plan.family != MEMBER_FAMILY_CAUSAL:
        return  # the single form's first test, without the meta unit
    try:
        var addresses: List[Int] = [Int(Pointer(to=plan))]
        var ints = List[Int]()
        _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_CAUSAL_RELEASE, addresses, ints^)
        _ = plan
    except:
        pass  # never raises, as `meta_admit_causal_release`


def seam_meta_fitted_clone(index: Int, keys: List[String], values: List[SchemaValue], src: MemberPlan, src_state: Int,
                           labels: List[MemberLabels], fitted_shape: List[Int], y_dtype: Int) raises -> Int:
    var answer = 0
    # lane w62a-audit: the source's fitted shape, address 5 (kept by a META clone; core/seam_meta.mojo)
    var addresses: List[Int] = [Int(Pointer(to=keys)), Int(Pointer(to=values)),
        Int(Pointer(to=src)), Int(Pointer(to=labels)), Int(Pointer(to=answer)),
        Int(Pointer(to=fitted_shape))]
    var ints: List[Int] = [index, src_state, y_dtype]  # (lane w15-audit: the labels' form word, int 3)
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_FITTED_CLONE, addresses, ints^)
    _ = keys
    _ = values
    _ = src
    _ = labels
    _ = len(fitted_shape)  # read through its address by the unit: alive past it
    return answer


def seam_meta_state_view(state: Int) raises -> MetaStateView:
    var view = MetaStateView()
    var addresses: List[Int] = [Int(Pointer(to=view))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_STATE_VIEW, addresses, ints^)
    return view^


def seam_meta_state_nested_plan(state: Int, u: Int, family: Int, kind: Int) raises -> MemberPlan:
    var plan = MemberPlan()
    var addresses: List[Int] = [Int(Pointer(to=plan))]
    var ints: List[Int] = [state, u, family, kind]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_STATE_NESTED_PLAN, addresses, ints^)
    return plan^


def seam_meta_state_nested_words(state: Int, words: List[List[Float64]]) raises:
    var addresses: List[Int] = [Int(Pointer(to=words))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_STATE_NESTED_WORDS, addresses, ints^)
    _ = words


def seam_meta_search_load_best(plan: MemberPlan, outer: Int, u: Int, record: MemberSchemaRecord,
                               words: List[Float64]) raises -> List[Int]:
    var made = List[Int]()
    var addresses: List[Int] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(Pointer(to=words)),
        Int(Pointer(to=made))]
    var ints: List[Int] = [outer, u]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_SEARCH_LOAD_BEST, addresses, ints^)
    _ = plan
    _ = record
    _ = words
    return made^


def seam_meta_names_serves(plan: MemberPlan) -> Bool:
    return meta_names_serves(plan)  # model-free: the single form's question, without the meta unit (lane w28-compose)


def seam_meta_names_out(plan: MemberPlan, record: MemberSchemaRecord, state: Int, keys: List[String],
                        values: List[SchemaValue]) raises -> ResultArray:
    var answer = ResultArray(String("names"), 0, 1, 0, 0, List[UInt8]())
    var addresses: List[Int] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(Pointer(to=keys)),
        Int(Pointer(to=values)), Int(Pointer(to=answer))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_NAMES_OUT, addresses, ints^)
    _ = plan
    _ = record
    _ = keys
    _ = values
    return answer^


def seam_meta_holders_open() raises:
    """(lane w1072) A load makes a class over an estimator it fits inside its own fit, whose member calls the meta unit's
    late-bound entries: that unit opened (its HELLO publishes them). Once per such class of a file; one acquire load once
    it is open."""
    _ = split_unit_entry(SPLIT_UNIT_META)


def seam_meta_search_notices_keep(entry: MemberStatePtr) raises:
    if entry[].record.notice_epoch == entry[].record.fit_epoch:
        return  # rendered for this fit: the single form's first test, without the meta unit
    var addresses = List[Int]()
    var ints: List[Int] = [Int(entry)]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_SEARCH_NOTICES_KEEP, addresses, ints^)
