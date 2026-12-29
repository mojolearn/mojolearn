# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEIGHBORS UNIT'S MODEL FILES (split unchanged out of cluster/archive_unit_cluster.mojo by lane w1083, 2026-12-28:
core/archive_unit_linear.mojo's note): the nearest-neighbour classes and the ANN indexes. Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from neighbors.archive_member_neighbors import (
    archive_save_knn, archive_load_knn, archive_save_ivf, archive_load_ivf,
    archive_save_ann, archive_load_ann, archive_ann_table,
)


def archive_save_unit_neighbors(plan: MemberPlan, record: MemberSchemaRecord,
                                state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "NearestNeighbors":
        return archive_save_knn(plan, record, state, 0)
    if name == "KNeighborsClassifier":
        return archive_save_knn(plan, record, state, 1)
    if name == "KNeighborsRegressor":
        return archive_save_knn(plan, record, state, 2)
    # (TOMBSTONE: RadiusNeighbors (merged into NearestNeighbors, plan P10) deleted 2026-12-20 by lane w520-s2; its save
    # `archive_save_radius` is recoverable at the lane's parent commit 064887f131. NearestNeighbors saves as
    # mojolearn-knn-2; a mojolearn-radius-1 file is refused by its version since lane w728a, core/archive_words.mojo.)
    if name == "IVFIndex":
        return archive_save_ivf(plan, record, state)  # lane lack-b2
    if name == "IVFPQIndex" or name == "CagraIndex" or name == "IVFSQIndex" or name == "IVFRaBitQIndex":
        return archive_save_ann(plan, record, state)  # lane lack-b2
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_neighbors(members: List[NativeArchiveDecoded], tag: String, saved: String,
                                index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-knn-2":
        if saved == "NearestNeighbors":
            return archive_load_knn(members, 0)
        if saved == "KNeighborsClassifier":
            return archive_load_knn(members, 1)
        if saved == "KNeighborsRegressor":
            return archive_load_knn(members, 2)
        raise _not_held(saved, tag)
    if tag == "mojolearn-ivf-flat-1":  # lane lack-b2
        if saved != "IVFIndex":
            raise _not_held(saved, tag)
        return archive_load_ivf(members)
    if (tag == "mojolearn-ivf-pq-1" or tag == "mojolearn-cagra-2" or tag == "mojolearn-ivf-sq-1"
            or tag == "mojolearn-ivf-rabitq-1"):  # lane lack-b2
        if archive_ann_table(saved).tag != tag:
            raise _not_held(saved, tag)
        return archive_load_ann(members, saved)
    raise Error(archive_pending(tag))


def archive_unit_neighbors_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The neighbors unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_neighbors(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_neighbors(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
