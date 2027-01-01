# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER UNIT'S MODEL FILES (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for KMeans and GaussianMixture, moved here unchanged, in their order
(core/archive_unit_linear.mojo's note). The other clustering families' stood here too until each got the module of the
unit that holds it (lane w1083: cluster/archive_unit_neighbors.mojo, dbscan/archive_unit_density.mojo,
spectral/archive_unit_spectral.mojo). Family code (the cluster unit's). Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_archive_answers import seam_archive_save_into, seam_archive_load_into
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from cluster.archive_member_cluster import archive_save_gmm, archive_load_gmm
# KMeans' model file (moved unchanged from glm/archive_unit_linear.mojo with its row, lane untangle2-map O4)
from cluster.archive_member_cluster import archive_save_kmeans, archive_load_kmeans


def archive_save_unit_cluster(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "KMeans":
        return archive_save_kmeans(plan, record, state)
    if name == "GaussianMixture":
        return archive_save_gmm(plan, record, state)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_cluster(members: List[NativeArchiveDecoded], tag: String, saved: String,
                              index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-kmeans-1":
        if saved != "KMeans":
            raise _not_held(saved, tag)
        return archive_load_kmeans(members, index)
    if tag == "mojolearn-gmm-1":
        if saved != "GaussianMixture":
            raise _not_held(saved, tag)
        return archive_load_gmm(members)
    raise Error(archive_pending(tag))


def archive_unit_cluster_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The cluster unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        seam_archive_save_into(archive_save_unit_cluster, aa, na, pp, np)
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        seam_archive_load_into(archive_load_unit_cluster, aa, na, pp, np)
        return True
    return False
