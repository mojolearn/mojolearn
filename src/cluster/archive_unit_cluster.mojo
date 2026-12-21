# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER UNIT'S MODEL FILES (lane split-seams-b, 2026-12-08): the branches of core/archive_member_entry.mojo
`_save_members` / `_load_of` for DBSCAN, KernelDensity, GaussianMixture, AgglomerativeClustering, SpectralClustering,
HDBSCAN, the nearest-neighbour classes and the ANN indexes, moved here unchanged, in their order
(core/archive_unit_linear.mojo's note). Family code (the cluster unit's). Once per save or load."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending, _not_held
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ARCHIVE_SAVE, SEAM_ARCHIVE_LOAD
from cluster.archive_member_cluster import (
    archive_save_dbscan, archive_load_dbscan, archive_save_kde, archive_load_kde, archive_save_gmm, archive_load_gmm,
    archive_save_agglomerative, archive_load_agglomerative, archive_save_spectral, archive_load_spectral,
)
from cluster.archive_member_cluster import archive_save_hdbscan, archive_load_hdbscan  # lane lack-a3
# KMeans' model file (moved unchanged from glm/archive_unit_linear.mojo with its row, lane untangle2-map O4)
from cluster.archive_member_cluster import archive_save_kmeans, archive_load_kmeans
from neighbors.archive_member_neighbors import (
    archive_save_knn, archive_load_knn, archive_load_radius, archive_save_ivf, archive_load_ivf,
    archive_save_ann, archive_load_ann, archive_ann_table,
)


def archive_save_unit_cluster(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """`_save_members` for this unit's classes."""
    var name = record.name.copy()
    if name == "KMeans":
        return archive_save_kmeans(plan, record, state)
    if name == "DBSCAN":
        return archive_save_dbscan(plan, record, state)
    if name == "KernelDensity":
        return archive_save_kde(plan, record, state)
    if name == "GaussianMixture":
        return archive_save_gmm(plan, record, state)
    if name == "AgglomerativeClustering":
        return archive_save_agglomerative(plan, record, state)
    if name == "SpectralClustering":
        return archive_save_spectral(plan, record, state)
    if name == "NearestNeighbors":
        return archive_save_knn(plan, record, state, 0)
    if name == "KNeighborsClassifier":
        return archive_save_knn(plan, record, state, 1)
    if name == "KNeighborsRegressor":
        return archive_save_knn(plan, record, state, 2)
    # (TOMBSTONE: RadiusNeighbors (merged into NearestNeighbors, plan P10) deleted 2026-12-20 by lane w520-s2; its save
    # `archive_save_radius` is recoverable at the lane's parent commit 064887f131. NearestNeighbors saves as
    # mojolearn-knn-1; a saved mojolearn-radius-1 file still loads, as a NearestNeighbors, below.)
    if name == "IVFIndex":
        return archive_save_ivf(plan, record, state)  # lane lack-b2
    if name == "IVFPQIndex" or name == "CagraIndex" or name == "IVFSQIndex" or name == "IVFRaBitQIndex":
        return archive_save_ann(plan, record, state)  # lane lack-b2
    if name == "HDBSCAN":
        return archive_save_hdbscan(plan, record, state)  # lane lack-a3 (an owned state with prediction data)
    raise Error("AttributeError: '" + name + "' object has no attribute 'save'")


def archive_load_unit_cluster(members: List[NativeArchiveDecoded], tag: String, saved: String,
                              index: Int) raises -> ArchiveLoad:
    """`_load_of` for this unit's formats (`index`: schema_find of the saved class)."""
    if tag == "mojolearn-kmeans-1":
        if saved != "KMeans":
            raise _not_held(saved, tag)
        return archive_load_kmeans(members, index)
    if tag == "mojolearn-dbscan-1":
        if saved != "DBSCAN":
            raise _not_held(saved, tag)
        return archive_load_dbscan(members, index)
    if tag == "mojolearn-kde-1":
        if saved != "KernelDensity" and saved != "HostKernelDensity":
            raise _not_held(saved, tag)
        return archive_load_kde(members)
    if tag == "mojolearn-gmm-1":
        if saved != "GaussianMixture":
            raise _not_held(saved, tag)
        return archive_load_gmm(members)
    if tag == "mojolearn-agglomerative-1":
        if saved != "AgglomerativeClustering":
            raise _not_held(saved, tag)
        return archive_load_agglomerative(members, index)
    if tag == "mojolearn-spectral-1":
        if saved != "SpectralClustering":
            raise _not_held(saved, tag)
        return archive_load_spectral(members, index)
    if tag == "mojolearn-knn-1":
        if saved == "NearestNeighbors":
            return archive_load_knn(members, 0)
        if saved == "KNeighborsClassifier":
            return archive_load_knn(members, 1)
        if saved == "KNeighborsRegressor":
            return archive_load_knn(members, 2)
        raise _not_held(saved, tag)
    if tag == "mojolearn-radius-1":  # lane lack-b2; w520-s2: a RadiusNeighbors file loads as NearestNeighbors (plan P10)
        if saved != "RadiusNeighbors":
            raise _not_held(saved, tag)
        return archive_load_radius(members)
    if tag == "mojolearn-ivf-flat-1":  # lane lack-b2
        if saved != "IVFIndex":
            raise _not_held(saved, tag)
        return archive_load_ivf(members)
    if (tag == "mojolearn-ivf-pq-1" or tag == "mojolearn-cagra-2" or tag == "mojolearn-ivf-sq-1"
            or tag == "mojolearn-ivf-rabitq-1"):  # lane lack-b2
        if archive_ann_table(saved).tag != tag:
            raise _not_held(saved, tag)
        return archive_load_ann(members, saved)
    # lane w520-s3a: -3 keeps store_centers; audit w530-t16a: -4 keeps gen_min_span_tree's tree
    if tag == "mojolearn-hdbscan-2" or tag == "mojolearn-hdbscan-3" or tag == "mojolearn-hdbscan-4":
        if saved != "HDBSCAN":
            raise _not_held(saved, tag)
        var version = 4 if tag == "mojolearn-hdbscan-4" else (3 if tag == "mojolearn-hdbscan-3" else 2)
        return archive_load_hdbscan(members, saved, version)  # lane lack-a3
    raise Error(archive_pending(tag))


def archive_unit_cluster_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The cluster unit's answer to the front's model file seams (core/archive_unit_linear.mojo's form)."""
    if seam == SEAM_ARCHIVE_SAVE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        MutPointer[List[NativeArchiveMember], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = (
            archive_save_unit_cluster(plan[], record[], seam_word(pp, np, 1)))
        return True
    if seam == SEAM_ARCHIVE_LOAD:
        var members = MutPointer[List[NativeArchiveDecoded], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var tag = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        var saved = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))
        MutPointer[ArchiveLoad, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 3))[] = (
            archive_load_unit_cluster(members[], tag[], saved[], seam_word(pp, np, 1)))
        return True
    return False
