# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/host_door_make_api.mojo IN A SPLIT BUILD (audit w1185a, 2026-12-30; staged over it by tools/ops/capi_split.py):
the same names and signatures as core/member_host_door.mojo gives them, each one call through the front's entry
(core/host_door_words.mojo; core/host_door_entry.mojo answers with the direct call). Imports no door.

HOW OFTEN: once per clone, per read of an attribute that is a state, per record of a state not made by name, per
class_weight dict of an admitted candidate. Never per call of a fitted state, so each builds its request in two short
lists (capi/split/front/core/seam_meta.mojo's form). The two that are given a record call through the entry it keeps;
the two that are given none (`member_host_record`, which makes one; `member_host_cw_codes_spec`) read the late-bound
slot at that call (core/host_door_ref.mojo `host_door_resolved`: one lock and a scan of a few entries)."""
from core.entry_table import EntryRef, entry_ref_call
from core.host_door_ref import host_door_resolved
from core.host_door_words import (
    HOST_DOOR_CLONE, HOST_DOOR_ATTRIBUTE_STATE, HOST_DOOR_RECORD, HOST_DOOR_CW_CODES_SPEC,
)
from core.member_abi import MemberPlan
from core.member_host_make import MemberNamed
from core.member_labels_types import MemberLabels
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaEstimator, SchemaValue


@always_inline
def _door(record: MemberSchemaRecord) raises -> EntryRef:
    """The front's entry as the state's record keeps it: one compare. A record that kept none asks the slot."""
    if record.door.word != 0:
        return record.door
    return host_door_resolved()


def member_host_clone(record: MemberSchemaRecord) raises -> MemberNamed:
    """core/member_host_door.mojo `member_host_clone`, through the front's entry: the made state moved into this
    frame's (capi/split/front/core/seam_host_forest.mojo's form). Once per clone."""
    var made = MemberNamed(MemberPlan(), 0, MemberSchemaRecord())
    var addresses: List[Int] = [Int(Pointer(to=record)), Int(Pointer(to=made))]
    var ints = List[Int]()
    var floats = List[Float64]()
    _ = entry_ref_call(_door(record), HOST_DOOR_CLONE, addresses, ints, floats)
    _ = record
    return made^


def member_host_attribute_state(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                                which: Int, item: Int) raises -> MemberNamed:
    """core/member_host_door.mojo `member_host_attribute_state`, through the front's entry. Once per read of an
    attribute that is a state."""
    var made = MemberNamed(MemberPlan(), 0, MemberSchemaRecord())
    var addresses: List[Int] = [Int(Pointer(to=plan)), Int(Pointer(to=record)), Int(Pointer(to=e)),
                                Int(Pointer(to=made))]
    var ints: List[Int] = [state, which, item]
    var floats = List[Float64]()
    _ = entry_ref_call(_door(record), HOST_DOOR_ATTRIBUTE_STATE, addresses, ints, floats)
    _ = plan
    _ = record
    _ = e
    return made^


def member_host_record(plan: MemberPlan, state: Int) raises -> MemberSchemaRecord:
    """core/member_host_door.mojo `member_host_record`, through the front's entry, which the record it makes then
    keeps. Once per construction of a state not made by name."""
    var record = MemberSchemaRecord()
    var addresses: List[Int] = [Int(Pointer(to=plan)), Int(Pointer(to=record))]
    var ints: List[Int] = [state]
    var floats = List[Float64]()
    _ = entry_ref_call(host_door_resolved(), HOST_DOOR_RECORD, addresses, ints, floats)
    _ = plan
    return record^


def member_host_cw_codes_spec(value: SchemaValue, labels: MemberLabels, mut names: List[String]) raises -> List[Float64]:
    """core/member_host_door.mojo `member_host_cw_codes_spec`, through the front's entry. Once per class_weight dict
    of an admitted candidate."""
    var spec = List[Float64]()
    var addresses: List[Int] = [Int(Pointer(to=value)), Int(Pointer(to=labels)), Int(Pointer(to=names)),
                                Int(Pointer(to=spec))]
    var ints = List[Int]()
    var floats = List[Float64]()
    _ = entry_ref_call(host_door_resolved(), HOST_DOOR_CW_CODES_SPEC, addresses, ints, floats)
    _ = value
    _ = labels
    _ = len(names)  # written through its address above
    return spec^
