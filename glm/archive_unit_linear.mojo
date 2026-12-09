# SPDX-License-Identifier: Apache-2.0
"""THE LINEAR UNIT'S MODEL FILES (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for the classes of the linear unit's families (KMeans, StandardScaler, MinMaxScaler,
LinearRegression, Ridge, ElasticNet, Lasso, LogisticRegression), moved here unchanged, in their order. Reached through
core/seam_archive.mojo: in the single library from core/archive_member_dispatch.mojo, in a split build from the linear
unit's SPLIT_OP_SEAM answer. Family code (the linear unit's). Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from cluster.archive_member_cluster import archive_save_kmeans, archive_load_kmeans
from glm.archive_member_linear import (
    archive_save_standard, archive_load_standard, archive_save_minmax, archive_load_minmax, archive_save_linear,
    archive_load_linear, archive_save_cd, archive_load_cd, archive_save_logistic, archive_load_logistic,
)


def archive_save_unit_linear(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "KMeans":
        return archive_save_kmeans(plan, record, state)
    if name == "StandardScaler":
        return archive_save_standard(plan, record, state)
    if name == "MinMaxScaler":
        return archive_save_minmax(plan, record, state)
    if name == "LinearRegression" or name == "Ridge":
        return archive_save_linear(plan, record, state)
    if name == "ElasticNet" or name == "Lasso":
        return archive_save_cd(plan, record, state)
    if name == "LogisticRegression":
        return archive_save_logistic(plan, record, state)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_linear(members: List[NativeArchiveDecoded], tag: String, saved: String,
                             index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-kmeans-1":
        if saved != "KMeans":
            raise _not_held(saved, tag)
        return archive_load_kmeans(members, index)
    if tag == "mojolearn-scaler-1":
        if saved == "StandardScaler":
            return archive_load_standard(members)
        if saved == "MinMaxScaler":
            return archive_load_minmax(members)
        raise _not_held(saved, tag)
    if tag == "mojolearn-linear-2" or tag == "mojolearn-linear-1":
        if saved != "LinearRegression" and saved != "Ridge":
            raise _not_held(saved, tag)
        return archive_load_linear(members)
    if tag == "mojolearn-cd-1":
        if saved != "ElasticNet" and saved != "Lasso":
            raise _not_held(saved, tag)
        return archive_load_cd(members, index)
    if tag == "mojolearn-logistic-1":
        if saved != "LogisticRegression":
            raise _not_held(saved, tag)
        return archive_load_logistic(members)
    raise Error(archive_pending(tag))


def archive_unit_linear_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The linear unit's answer to the front's model file seams (core/seam_archive.mojo's split form; called by the
    unit root's `_seam`): True when `seam` is one of them."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_linear(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_linear(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
