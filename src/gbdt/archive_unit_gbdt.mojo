# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GBDT UNIT'S MODEL FILES (split unchanged out of xtrees/archive_unit_trees.mojo by lane w1083, 2026-12-28:
core/archive_unit_linear.mojo's note): gradient boosting and its two adapters. Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from gbdt.archive_member_gbdt import archive_save_gbdt, archive_load_gbdt, archive_gbdt_class


def archive_save_unit_gbdt(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if (name == "GradientBoosting" or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq"
            or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"):
        return archive_save_gbdt(plan, record, state)  # lane lack-a2; the two adapters' file: lane fix-trees-meta
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_gbdt(members: List[NativeArchiveDecoded], tag: String, saved: String,
                           index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-gbdt-1":
        if not archive_gbdt_class(saved):
            raise _not_held(saved, tag)
        return archive_load_gbdt(members, index, saved)
    raise Error(archive_pending(tag))


def archive_unit_gbdt_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The gbdt unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_gbdt(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_gbdt(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
