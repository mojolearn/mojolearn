# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREES UNIT'S MODEL FILES (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for the random forests and decision trees, ExtraTrees, IsolationForest and gradient
boosting, moved here unchanged, in their order (core/archive_unit_linear.mojo's note). Family code (the trees unit's).
Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from xtrees.archive_member_trees import archive_save_forest, archive_load_forest, archive_save_iforest, archive_load_iforest
from gbdt.archive_member_gbdt import archive_save_gbdt, archive_load_gbdt, archive_gbdt_class


def archive_save_unit_trees(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if (name == "RandomForestClassifier" or name == "RandomForestRegressor" or name == "DecisionTreeClassifier"
            or name == "DecisionTreeRegressor"):
        return archive_save_forest(plan, record, state, False)
    if name == "ExtraTreesClassifier" or name == "ExtraTreesRegressor":
        return archive_save_forest(plan, record, state, True)
    if name == "IsolationForest":
        return archive_save_iforest(plan, record, state)
    if (name == "GradientBoosting" or name == "OrderedRMSE" or name == "ExperimentalTwoLevelFeatureFreq"
            or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"):
        return archive_save_gbdt(plan, record, state)  # lane lack-a2; the two adapters' file: lane fix-trees-meta
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_trees(members: List[NativeArchiveDecoded], tag: String, saved: String,
                            index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag.startswith("mojolearn-randomforest-1") or tag.startswith("mojolearn-extratrees-1"):
        var extra = tag.startswith("mojolearn-extratrees-1")
        var served = (saved == "ExtraTreesClassifier" or saved == "ExtraTreesRegressor") if extra else (
            saved == "RandomForestClassifier" or saved == "RandomForestRegressor" or saved == "DecisionTreeClassifier"
            or saved == "DecisionTreeRegressor")
        var groves = tag.endswith("-parallel-groves-1")
        var known = tag == "mojolearn-randomforest-1" or tag == "mojolearn-extratrees-1" or groves
        if not served or not known:
            raise _not_held(saved, tag)
        return archive_load_forest(members, tag)
    if tag == "mojolearn-iforest-2" or tag == "mojolearn-iforest-1":
        if saved != "IsolationForest" and saved != "HostIsolationForest":
            raise _not_held(saved, tag)
        return archive_load_iforest(members, tag == "mojolearn-iforest-2")
    if tag == "mojolearn-gbdt-1":
        if not archive_gbdt_class(saved):
            raise _not_held(saved, tag)
        return archive_load_gbdt(members, index, saved)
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
