# SPDX-License-Identifier: Apache-2.0
"""core/seam_archive.mojo IN A SPLIT BUILD (lane split-seams-b, 2026-12-08; staged over it by tools/ops/capi_split.py):
the same names, each call made through the entry of the unit that holds the family (core/split_unit_map.mojo
`split_unit_of_family`, SPLIT_OP_SEAM with SEAM_ARCHIVE_SAVE / SEAM_ARCHIVE_LOAD; the unit answers with its
core/archive_unit_<unit>.mojo body). Once per model save or load (the single form's note); the unit is opened at its
first use and kept. A family no unit holds is refused in the single form's words. Imports no family module."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending
from core.split_unit import split_unit_seam
from core.split_unit_map import split_unit_of_family
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD


def seam_archive_save(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    var unit = split_unit_of_family(plan.family)
    if unit < 0:
        raise Error("AttributeError: '" + record.name + "' object has no attribute 'save'")
    var out = List[NativeArchiveMember]()
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=record)), Int(UnsafePointer(to=out))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(unit, SEAM_ARCHIVE_SAVE, addresses, ints^)
    _ = plan
    _ = record
    return out^


def seam_archive_load(family: Int, members: List[NativeArchiveDecoded], tag: String, saved: String,
                      index: Int) raises -> ArchiveLoad:
    var unit = split_unit_of_family(family)
    if unit < 0:
        raise Error(archive_pending(tag))
    var load = ArchiveLoad(String(""))
    var addresses: List[Int] = [Int(UnsafePointer(to=members)), Int(UnsafePointer(to=tag)),
                                Int(UnsafePointer(to=saved)), Int(UnsafePointer(to=load))]
    var ints: List[Int] = [index]
    _ = split_unit_seam(unit, SEAM_ARCHIVE_LOAD, addresses, ints^)
    _ = members
    _ = tag
    _ = saved
    return load^
