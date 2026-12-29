# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREES UNIT'S MODEL FILES (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for the random forests and decision trees, ExtraTrees and IsolationForest, moved here
unchanged, in their order (core/archive_unit_linear.mojo's note); gradient boosting's are the gbdt unit's
(gbdt/archive_unit_gbdt.mojo, lane w1083). Family code (the trees unit's). Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.forest_class_names import randomforest_file_class, extratrees_file_class
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from xtrees.archive_member_trees import archive_save_forest, archive_load_forest, archive_save_iforest, archive_load_iforest


def archive_save_unit_trees(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if randomforest_file_class(name):
        return archive_save_forest(plan, record, state, False)
    if extratrees_file_class(name):
        return archive_save_forest(plan, record, state, True)
    if name == "IsolationForest":
        return archive_save_iforest(plan, record, state)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_trees(members: List[NativeArchiveDecoded], tag: String, saved: String,
                            index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag.startswith("mojolearn-randomforest-1") or tag.startswith("mojolearn-extratrees-1"):
        var extra = tag.startswith("mojolearn-extratrees-1")
        var served = extratrees_file_class(saved) if extra else randomforest_file_class(saved)
        var groves = tag.endswith("-parallel-groves-1")
        var known = tag == "mojolearn-randomforest-1" or tag == "mojolearn-extratrees-1" or groves
        if not served or not known:
            raise _not_held(saved, tag)
        return archive_load_forest(members, tag)
    if tag == "mojolearn-iforest-2":
        if saved != "IsolationForest":
            raise _not_held(saved, tag)
        return archive_load_iforest(members)
    raise Error(archive_pending(tag))


def archive_unit_trees_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The trees unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_trees(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_trees(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
