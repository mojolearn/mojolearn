# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/host_door_api.mojo IN A SPLIT BUILD (audit w1185a, 2026-12-30; staged over it by tools/ops/capi_split.py): the
same names and signatures as core/member_host_door.mojo gives them, each ONE CALL THROUGH THE FRONT'S ENTRY
(core/host_door_words.mojo; the front answers with the direct call, core/host_door_entry.mojo). Imports no door: a
library that fits or calls a state another state holds compiles the door no longer, and an edit of the door rebuilds
the front alone.

WHAT A CALL PAYS (Care; AGENTS.md "No refactor adds cost on a hot path"). Before: a direct call of a body compiled
into the caller's own library. Now: one compare of the record's word (`_door`: the entry the record has kept since it
was made), the arguments' addresses written into an envelope on this frame (three to seven words, and up to seven
scalars), ONE indirect call, and in the front a short chain of compares of the operation (the fits and the calls
first) and the body's direct call. No slot, no lock, no scan, no heap, no copy of a plan, a record, a call or a list: the body reads and
writes the caller's own values where they lie. That is per fit or call of a WHOLE estimator on a fold, a candidate, a
member or a chain link (each a full admission and a member operation), never per row or element. A record that kept
no entry (made before the front published it: core/host_door_ref.mojo) reads the slot at each such call.

THE FRONT ITSELF comes through here where it calls these names from a file it shares with the units
(core/member_state_ops.mojo's fit): one indirect call more per public fit of the C library, into its own entry.

LIFETIME (AGENTS.md part 6). Every address is of a parameter of the wrapper, alive until it returns; the envelope is
named again after the call. A `mut` value (`call`, `kept`, `result`) is written by the body in place, also when the
body raises (`kept` is filled before a fit's later refusal: the owner keeps it on both paths, as before)."""
from core.entry_table import EntryRef, entry_ref_call
from core.host_door_ref import host_door_resolved
from core.host_door_words import (
    HOST_DOOR_FIT, HOST_DOOR_PARTIAL_FIT, HOST_DOOR_APPLY, HOST_DOOR_CALL, HOST_DOOR_CALL_RESULT, HOST_DOOR_ADMIT_CALL,
    HOST_DOOR_FIT_RESULT, HOST_DOOR_FIT_SPARSE_RESULT, HOST_DOOR_FIT_CHECKS, HOST_DOOR_OUTPUTS_SIZED,
    HOST_DOOR_FEATURE_NAMES, HOST_DOOR_FIT_OF_SET,
)
from core.abi.abi_core import MemberCall, MemberMatrix, MemberPlan
from core.member_schema_state import MemberFitKept, MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.result_array import ResultArray


@always_inline
def _door(record: MemberSchemaRecord) raises -> EntryRef:
    """The front's entry as the state's record keeps it: one compare. A record that kept none asks the slot."""
    if record.door.word != 0:
        return record.door
    return host_door_resolved()


def _fit_form(operation: Int, plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
              fit_keys: List[String], fit_values: List[SchemaValue], mut kept: MemberFitKept) raises:
    """The one envelope of a fit and a partial fit."""
    var a: Array[Int, 6] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=call)),
                            Int(Pointer(to=fit_keys)), Int(Pointer(to=fit_values)), Int(MutPointer(to=kept))]
    _ = entry_ref_call(_door(record), operation, Int(a.unsafe_ptr()), 6, 0, 0, 0, 0)
    _ = a  # (integer addresses carry no lifetime: the envelope is kept past the call)


def member_host_fit(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, fit_keys: List[String],
                    fit_values: List[SchemaValue], mut kept: MemberFitKept) raises:
    """core/member_host_door.mojo `member_host_fit`, through the front's entry."""
    _fit_form(HOST_DOOR_FIT, plan, record, call, fit_keys, fit_values, kept)


def member_host_fit_of_set(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, fit_keys: List[String],
                           fit_values: List[SchemaValue], mut kept: MemberFitKept, fits: Int) raises:
    """core/member_host_door.mojo `member_host_fit_of_set`, through the front's entry."""
    var a: Array[Int, 6] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=call)),
                            Int(Pointer(to=fit_keys)), Int(Pointer(to=fit_values)), Int(MutPointer(to=kept))]
    var p: Array[Int, 1] = [fits]
    _ = entry_ref_call(_door(record), HOST_DOOR_FIT_OF_SET, Int(a.unsafe_ptr()), 6, Int(p.unsafe_ptr()), 1, 0, 0)
    _ = a
    _ = p


def member_host_partial_fit(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
                            fit_keys: List[String], fit_values: List[SchemaValue], mut kept: MemberFitKept) raises:
    """core/member_host_door.mojo `member_host_partial_fit`, through the front's entry."""
    _fit_form(HOST_DOOR_PARTIAL_FIT, plan, record, call, fit_keys, fit_values, kept)


def member_host_apply(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                      x_inout: Bool = False) raises:
    """core/member_host_door.mojo `member_host_apply`, through the front's entry."""
    var a: Array[Int, 3] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=call))]
    var p: Array[Int, 2] = [operation, 1 if x_inout else 0]
    _ = entry_ref_call(_door(record), HOST_DOOR_APPLY, Int(a.unsafe_ptr()), 3, Int(p.unsafe_ptr()), 2, 0, 0)
    _ = a
    _ = p


def member_host_call(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                     keys: List[String], values: List[SchemaValue], second: MemberMatrix,
                     mut result: List[ResultArray], x_inout: Bool = False, outputs_decided: Bool = False) raises:
    """core/member_host_door.mojo `member_host_call`, through the front's entry."""
    var a: Array[Int, 7] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=call)),
                            Int(Pointer(to=keys)), Int(Pointer(to=values)), Int(Pointer(to=second)),
                            Int(MutPointer(to=result))]
    var p: Array[Int, 3] = [operation, 1 if x_inout else 0, 1 if outputs_decided else 0]
    _ = entry_ref_call(_door(record), HOST_DOOR_CALL, Int(a.unsafe_ptr()), 7, Int(p.unsafe_ptr()), 3, 0, 0)
    _ = a
    _ = p


def member_host_call_result(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                            keys: List[String], values: List[SchemaValue], mut kept: List[ResultArray],
                            list_cut: Bool = True, devices_run: Int = 0, answers_there: Bool = False) raises:
    """core/member_host_door.mojo `member_host_call_result`, through the front's entry."""
    var a: Array[Int, 6] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=call)),
                            Int(Pointer(to=keys)), Int(Pointer(to=values)), Int(MutPointer(to=kept))]
    var p: Array[Int, 4] = [operation, 1 if list_cut else 0, devices_run, 1 if answers_there else 0]
    _ = entry_ref_call(_door(record), HOST_DOOR_CALL_RESULT, Int(a.unsafe_ptr()), 6, Int(p.unsafe_ptr()), 4, 0, 0)
    _ = a
    _ = p


def member_host_admit_call(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                           keys: List[String], values: List[SchemaValue], mut result: List[ResultArray]) raises:
    """core/member_host_door.mojo `member_host_admit_call`, through the front's entry."""
    var a: Array[Int, 6] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=call)),
                            Int(Pointer(to=keys)), Int(Pointer(to=values)), Int(MutPointer(to=result))]
    var p: Array[Int, 1] = [operation]
    _ = entry_ref_call(_door(record), HOST_DOOR_ADMIT_CALL, Int(a.unsafe_ptr()), 6, Int(p.unsafe_ptr()), 1, 0, 0)
    _ = a
    _ = p


def member_host_fit_result(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
                           fit_keys: List[String], fit_values: List[SchemaValue], mut kept: MemberFitKept,
                           mut result: List[ResultArray], stays: Bool = False) raises:
    """core/member_host_door.mojo `member_host_fit_result`, through the front's entry."""
    var a: Array[Int, 7] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=call)),
                            Int(Pointer(to=fit_keys)), Int(Pointer(to=fit_values)), Int(MutPointer(to=kept)),
                            Int(MutPointer(to=result))]
    var p: Array[Int, 1] = [1 if stays else 0]
    _ = entry_ref_call(_door(record), HOST_DOOR_FIT_RESULT, Int(a.unsafe_ptr()), 7, Int(p.unsafe_ptr()), 1, 0, 0)
    _ = a
    _ = p


def member_host_fit_sparse_result(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
                                  fit_keys: List[String], fit_values: List[SchemaValue], mut kept: MemberFitKept,
                                  mut result: List[ResultArray]) raises:
    """core/member_host_door.mojo `member_host_fit_sparse_result`, through the front's entry."""
    var a: Array[Int, 7] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=call)),
                            Int(Pointer(to=fit_keys)), Int(Pointer(to=fit_values)), Int(MutPointer(to=kept)),
                            Int(MutPointer(to=result))]
    _ = entry_ref_call(_door(record), HOST_DOOR_FIT_SPARSE_RESULT, Int(a.unsafe_ptr()), 7, 0, 0, 0, 0)
    _ = a


def member_host_fit_checks(record: MemberSchemaRecord, operation: Int) raises:
    """core/member_host_door.mojo `member_host_fit_checks`, through the front's entry. Once per such fit."""
    var a: Array[Int, 1] = [Int(Pointer(to=record))]
    var p: Array[Int, 1] = [operation]
    _ = entry_ref_call(_door(record), HOST_DOOR_FIT_CHECKS, Int(a.unsafe_ptr()), 1, Int(p.unsafe_ptr()), 1, 0, 0)
    _ = a
    _ = p


def member_host_outputs_sized(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int, query: Int,
                              rows: Int, features: Int, targets: Int, steps: Int = 0) raises -> List[Int]:
    """core/member_host_door.mojo `member_host_outputs_sized`, through the front's entry: the body's answer moved into
    this frame's list. Once per sizing."""
    var answer = List[Int]()
    var a: Array[Int, 3] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(MutPointer(to=answer))]
    var p: Array[Int, 7] = [state, operation, query, rows, features, targets, steps]
    _ = entry_ref_call(_door(record), HOST_DOOR_OUTPUTS_SIZED, Int(a.unsafe_ptr()), 3, Int(p.unsafe_ptr()), 7, 0, 0)
    _ = a
    _ = p
    return answer^


def member_host_feature_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, keys: List[String],
                              values: List[SchemaValue]) raises -> ResultArray:
    """core/member_host_door.mojo `member_host_feature_names`, through the front's entry: the body's field moved into
    this frame's (capi/split/front/core/seam_meta.mojo `seam_meta_names_out`'s form). Once per call."""
    var answer = ResultArray(String("names"), 0, 1, 0, 0, List[UInt8]())
    var a: Array[Int, 5] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(Pointer(to=keys)),
                            Int(Pointer(to=values)), Int(MutPointer(to=answer))]
    var p: Array[Int, 1] = [state]
    _ = entry_ref_call(_door(record), HOST_DOOR_FEATURE_NAMES, Int(a.unsafe_ptr()), 5, Int(p.unsafe_ptr()), 1, 0, 0)
    _ = a
    _ = p
    return answer^
