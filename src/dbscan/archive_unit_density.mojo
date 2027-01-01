# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DENSITY UNIT'S MODEL FILES (split unchanged out of cluster/archive_unit_cluster.mojo by lane w1083, 2026-12-28:
core/archive_unit_linear.mojo's note): DBSCAN, KernelDensity, AgglomerativeClustering and HDBSCAN. Once per save or
load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_archive_answers import seam_archive_save_into, seam_archive_load_into
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from dbscan.archive_member_density import (
    archive_save_dbscan, archive_load_dbscan, archive_save_kde, archive_load_kde,
    archive_save_agglomerative, archive_load_agglomerative, archive_save_hdbscan, archive_load_hdbscan,
)


def archive_save_unit_density(plan: MemberPlan, record: MemberSchemaRecord,
                              state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "DBSCAN":
        return archive_save_dbscan(plan, record, state)
    if name == "KernelDensity":
        return archive_save_kde(plan, record, state)
    if name == "AgglomerativeClustering":
        return archive_save_agglomerative(plan, record, state)
    if name == "HDBSCAN":
        return archive_save_hdbscan(plan, record, state)  # lane lack-a3 (an owned state with prediction data)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_density(members: List[NativeArchiveDecoded], tag: String, saved: String,
                              index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-dbscan-1":
        if saved != "DBSCAN":
            raise _not_held(saved, tag)
        return archive_load_dbscan(members, index)
    if tag == "mojolearn-kde-1":
        if saved != "KernelDensity":
            raise _not_held(saved, tag)
        return archive_load_kde(members)
    if tag == "mojolearn-agglomerative-1":
        if saved != "AgglomerativeClustering":
            raise _not_held(saved, tag)
        return archive_load_agglomerative(members, index)
    if tag == "mojolearn-hdbscan-4":
        if saved != "HDBSCAN":
            raise _not_held(saved, tag)
        return archive_load_hdbscan(members, saved)  # lane lack-a3
    raise Error(archive_pending(tag))


def archive_unit_density_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The density unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        seam_archive_save_into(archive_save_unit_density, aa, na, pp, np)
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        seam_archive_load_into(archive_load_unit_density, aa, na, pp, np)
        return True
    return False
