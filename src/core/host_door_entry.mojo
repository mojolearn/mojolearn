# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR'S ENTRY (audit w1185a, 2026-12-30; core/host_door_words.mojo says the table): the front's one
function through which every other library of a split C library runs a body of core/member_host_door.mojo. Each
operation is the body's DIRECT CALL over the caller's own values, read and written where they lie.

COMPILED BY THE FRONT ALONE. Its one importer is the split form of core/host_door_publish.mojo
(capi/split/front/core/host_door_publish.mojo), which the C root calls; no unit reaches it, so this file and the door
behind it are in the front's key and in no unit's. The single library never imports it (there the callers call the
bodies; core/host_door_api.mojo).

STATE: none of its own (the bodies' process state is in named slots, as before: core/split_unit.mojo ONE PROCESS-WIDE
STATE). The bodies were compiled into every library that called them; now one copy runs, on the caller's thread, with
the caller's locks held as they were (a nested fit from a search's worker runs here on that worker).

A refusal of a body is reported through the caller's sink and raised there in the same words
(core/native_descriptor_call.mojo); what the body wrote before it (a fit's `kept`) stays written in the caller's value.
Serial by nature: one request, one body; the bodies split their own work over the host's cores."""
from core.host_door_words import (
    HOST_DOOR_FIT, HOST_DOOR_PARTIAL_FIT, HOST_DOOR_APPLY, HOST_DOOR_CALL, HOST_DOOR_CALL_RESULT, HOST_DOOR_ADMIT_CALL,
    HOST_DOOR_FIT_RESULT, HOST_DOOR_FIT_SPARSE_RESULT, HOST_DOOR_FIT_CHECKS, HOST_DOOR_OUTPUTS_SIZED,
    HOST_DOOR_FEATURE_NAMES, HOST_DOOR_CLONE, HOST_DOOR_ATTRIBUTE_STATE, HOST_DOOR_CW_CODES_SPEC, HOST_DOOR_FIT_OF_SET,
)
from core.abi.abi_core import MemberCall, MemberMatrix, MemberPlan
from core.member_host_door import (
    member_host_fit, member_host_partial_fit, member_host_apply, member_host_call, member_host_call_result,
    member_host_admit_call, member_host_fit_result, member_host_fit_sparse_result, member_host_fit_checks,
    member_host_outputs_sized, member_host_feature_names, member_host_clone, member_host_attribute_state,
    member_host_cw_codes_spec, member_host_fit_of_set,
)
from core.member_host_make import MemberNamed
from core.member_labels_types import MemberLabels
from core.member_schema_state import MemberFitKept, MemberSchemaRecord
from core.member_schema_types import SchemaEstimator, SchemaValue
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray

comptime _PlanAt = MutPointer[MemberPlan, MutUntrackedOrigin]
comptime _RecordAt = MutPointer[MemberSchemaRecord, MutUntrackedOrigin]
comptime _CallAt = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _KeysAt = MutPointer[List[String], MutUntrackedOrigin]
comptime _ValuesAt = MutPointer[List[SchemaValue], MutUntrackedOrigin]
comptime _KeptAt = MutPointer[MemberFitKept, MutUntrackedOrigin]
comptime _ResultAt = MutPointer[List[ResultArray], MutUntrackedOrigin]


@always_inline
def _word(span: Int, count: Int, at: Int) raises -> Int:
    """Request word `at` of a span of `count` words (core/split_unit.mojo `split_int`'s rule, which the single tree
    cannot import: that module reads names a split stage generates)."""
    if at < 0 or at >= count:
        raise Error("RuntimeError: mojolearn core: a nested call's request has " + String(count) + " words; word "
            + String(at) + " was read (an internal error: please report it)")
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=span)[unsafe_offset=at]


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int) raises:
    """One request (core/host_door_words.mojo A REQUEST): the fits and the calls first, which are asked in loops."""
    var partial = operation == HOST_DOOR_PARTIAL_FIT
    if operation == HOST_DOOR_FIT or partial:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var call = _CallAt(unsafe_from_address=_word(aa, na, 2))
        var keys = _KeysAt(unsafe_from_address=_word(aa, na, 3))
        var values = _ValuesAt(unsafe_from_address=_word(aa, na, 4))
        var kept = _KeptAt(unsafe_from_address=_word(aa, na, 5))
        if partial:
            member_host_partial_fit(plan[], record[], call[], keys[], values[], kept[])
        else:
            member_host_fit(plan[], record[], call[], keys[], values[], kept[])
        return
    if operation == HOST_DOOR_APPLY:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var call = _CallAt(unsafe_from_address=_word(aa, na, 2))
        member_host_apply(plan[], record[], _word(pp, np, 0), call[], _word(pp, np, 1) != 0)
        return
    if operation == HOST_DOOR_CALL:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var call = _CallAt(unsafe_from_address=_word(aa, na, 2))
        var keys = _KeysAt(unsafe_from_address=_word(aa, na, 3))
        var values = _ValuesAt(unsafe_from_address=_word(aa, na, 4))
        var second = MutPointer[MemberMatrix, MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 5))
        var result = _ResultAt(unsafe_from_address=_word(aa, na, 6))
        member_host_call(plan[], record[], _word(pp, np, 0), call[], keys[], values[], second[], result[],
                         _word(pp, np, 1) != 0, _word(pp, np, 2) != 0)
        return
    if operation == HOST_DOOR_CALL_RESULT:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var call = _CallAt(unsafe_from_address=_word(aa, na, 2))
        var keys = _KeysAt(unsafe_from_address=_word(aa, na, 3))
        var values = _ValuesAt(unsafe_from_address=_word(aa, na, 4))
        var kept = _ResultAt(unsafe_from_address=_word(aa, na, 5))
        member_host_call_result(plan[], record[], _word(pp, np, 0), call[], keys[], values[], kept[],
                                _word(pp, np, 1) != 0, _word(pp, np, 2), _word(pp, np, 3) != 0)
        return
    if operation == HOST_DOOR_ADMIT_CALL:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var call = _CallAt(unsafe_from_address=_word(aa, na, 2))
        var keys = _KeysAt(unsafe_from_address=_word(aa, na, 3))
        var values = _ValuesAt(unsafe_from_address=_word(aa, na, 4))
        var result = _ResultAt(unsafe_from_address=_word(aa, na, 5))
        member_host_admit_call(plan[], record[], _word(pp, np, 0), call[], keys[], values[], result[])
        return
    var sparse = operation == HOST_DOOR_FIT_SPARSE_RESULT
    if operation == HOST_DOOR_FIT_RESULT or sparse:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var call = _CallAt(unsafe_from_address=_word(aa, na, 2))
        var keys = _KeysAt(unsafe_from_address=_word(aa, na, 3))
        var values = _ValuesAt(unsafe_from_address=_word(aa, na, 4))
        var kept = _KeptAt(unsafe_from_address=_word(aa, na, 5))
        var result = _ResultAt(unsafe_from_address=_word(aa, na, 6))
        if sparse:
            member_host_fit_sparse_result(plan[], record[], call[], keys[], values[], kept[], result[])
        else:
            member_host_fit_result(plan[], record[], call[], keys[], values[], kept[], result[], _word(pp, np, 0) != 0)
        return
    if operation == HOST_DOOR_FIT_CHECKS:
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 0))
        member_host_fit_checks(record[], _word(pp, np, 0))
        return
    if operation == HOST_DOOR_OUTPUTS_SIZED:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 2))[] = member_host_outputs_sized(
            plan[], record[], _word(pp, np, 0), _word(pp, np, 1), _word(pp, np, 2), _word(pp, np, 3), _word(pp, np, 4),
            _word(pp, np, 5), _word(pp, np, 6))
        return
    if operation == HOST_DOOR_FEATURE_NAMES:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var keys = _KeysAt(unsafe_from_address=_word(aa, na, 2))
        var values = _ValuesAt(unsafe_from_address=_word(aa, na, 3))
        MutPointer[ResultArray, MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 4))[] = member_host_feature_names(
            plan[], record[], _word(pp, np, 0), keys[], values[])
        return
    if operation == HOST_DOOR_CLONE:
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 0))
        MutPointer[MemberNamed, MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 1))[] = member_host_clone(record[])
        return
    if operation == HOST_DOOR_ATTRIBUTE_STATE:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var e = MutPointer[SchemaEstimator, MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 2))
        MutPointer[MemberNamed, MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 3))[] = (
            member_host_attribute_state(plan[], record[], _word(pp, np, 0), e[], _word(pp, np, 1), _word(pp, np, 2)))
        return
    if operation == HOST_DOOR_CW_CODES_SPEC:
        var value = MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 0))
        var labels = MutPointer[MemberLabels, MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 1))
        var names = _KeysAt(unsafe_from_address=_word(aa, na, 2))
        MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=_word(aa, na, 3))[] = (
            member_host_cw_codes_spec(value[], labels[], names[]))
        return
    if operation == HOST_DOOR_FIT_OF_SET:
        var plan = _PlanAt(unsafe_from_address=_word(aa, na, 0))
        var record = _RecordAt(unsafe_from_address=_word(aa, na, 1))
        var call = _CallAt(unsafe_from_address=_word(aa, na, 2))
        var keys = _KeysAt(unsafe_from_address=_word(aa, na, 3))
        var values = _ValuesAt(unsafe_from_address=_word(aa, na, 4))
        var kept = _KeptAt(unsafe_from_address=_word(aa, na, 5))
        member_host_fit_of_set(plan[], record[], call[], keys[], values[], kept[], _word(pp, np, 0))
        return
    raise Error("RuntimeError: mojolearn core: no nested call " + String(operation)
        + " (an internal error: the libraries of this build disagree; please report it)")


def host_door_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry the C root publishes (core/host_door_publish.mojo). Status 0, or 1 with the body's refusal in the
    caller's sink."""
    try:
        _answer(operation, aa, na, pp, np)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
