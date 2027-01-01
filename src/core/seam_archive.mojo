# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FRONT'S CALLS INTO THE FAMILIES' MODEL FILE BODIES (lane split-seams-b, 2026-12-08): core/archive_member_entry.mojo
asks the family that owns a fitted state for its file's members (save), and the family that reads a format for its
load body. In the single library these are the direct calls below, by family, to the per-unit bodies
core/archive_unit_<unit>.mojo (the branches of the old `_save_members` / `_load_of`, moved unchanged); a split build
stages capi/split/front/core/seam_archive.mojo over this file: the same names, each call made through the owning unit's
entry (SEAM_ARCHIVE_SAVE / SEAM_ARCHIVE_LOAD), so the front compiles no family's reader or writer.

Once per model save or load; never on a fit's, predict's or step's path. The family test is one compare chain."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending
from glm.archive_unit_linear import archive_save_unit_linear, archive_load_unit_linear
from decomposition.archive_unit_decomposition import archive_save_unit_decomposition, archive_load_unit_decomposition
from kernel_methods.archive_unit_kernel import archive_save_unit_kernel, archive_load_unit_kernel
from gaussian_process.archive_unit_prob import archive_save_unit_prob, archive_load_unit_prob
from xtrees.archive_unit_trees import archive_save_unit_trees, archive_load_unit_trees
from gbdt.archive_unit_gbdt import archive_save_unit_gbdt, archive_load_unit_gbdt
from cluster.archive_unit_cluster import archive_save_unit_cluster, archive_load_unit_cluster
from cluster.archive_unit_neighbors import archive_save_unit_neighbors, archive_load_unit_neighbors
from dbscan.archive_unit_density import archive_save_unit_density, archive_load_unit_density
from spectral.archive_unit_spectral import archive_save_unit_spectral, archive_load_unit_spectral
from tsa.archive_unit_arima import archive_save_unit_arima, archive_load_unit_arima
from tsa.archive_unit_series import archive_save_unit_series, archive_load_unit_series
from sequence.archive_unit_nnlayer import archive_save_unit_nnlayer, archive_load_unit_nnlayer

# the body of each family: core/seam_family_map.mojo `seam_archive_body` (lane split-wiring, 2026-12-09: the map moved
# there unchanged so the split form reads the same map; Gp now names the prob unit's body, the unit that holds it since
# round 3)
from core.seam_family_map import (
    seam_archive_body, archive_no_save, ARCHIVE_AT_LINEAR, ARCHIVE_AT_DECOMPOSITION, ARCHIVE_AT_KERNEL,
    ARCHIVE_AT_PROB, ARCHIVE_AT_TREES, ARCHIVE_AT_CLUSTER, ARCHIVE_AT_ARIMA, ARCHIVE_AT_SERIES, ARCHIVE_AT_NNLAYER,
    ARCHIVE_AT_GBDT, ARCHIVE_AT_NEIGHBORS, ARCHIVE_AT_DENSITY, ARCHIVE_AT_SPECTRAL,
)


@always_inline
def seam_archive_save(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """The file's members of a fitted state made by name (the old `_save_members`), by its family's body."""
    var body = seam_archive_body(plan.family)
    if body == ARCHIVE_AT_LINEAR:
        return archive_save_unit_linear(plan, record, state)
    if body == ARCHIVE_AT_DECOMPOSITION:
        return archive_save_unit_decomposition(plan, record, state)
    if body == ARCHIVE_AT_KERNEL:
        return archive_save_unit_kernel(plan, record, state)
    if body == ARCHIVE_AT_PROB:
        return archive_save_unit_prob(plan, record, state)
    if body == ARCHIVE_AT_TREES:
        return archive_save_unit_trees(plan, record, state)
    if body == ARCHIVE_AT_CLUSTER:
        return archive_save_unit_cluster(plan, record, state)
    if body == ARCHIVE_AT_GBDT:
        return archive_save_unit_gbdt(plan, record, state)
    if body == ARCHIVE_AT_NEIGHBORS:
        return archive_save_unit_neighbors(plan, record, state)
    if body == ARCHIVE_AT_DENSITY:
        return archive_save_unit_density(plan, record, state)
    if body == ARCHIVE_AT_SPECTRAL:
        return archive_save_unit_spectral(plan, record, state)
    if body == ARCHIVE_AT_ARIMA:
        return archive_save_unit_arima(plan, record, state)
    if body == ARCHIVE_AT_SERIES:
        return archive_save_unit_series(plan, record, state)
    if body == ARCHIVE_AT_NNLAYER:
        return archive_save_unit_nnlayer(plan, record, state)
    raise archive_no_save(record.name)


@always_inline
def seam_archive_load(family: Int, members: List[NativeArchiveDecoded], tag: String, saved: String,
                      index: Int) raises -> ArchiveLoad:
    """The load body of format `tag` (the old `_load_of`), by the family that reads it (core/archive_words.mojo
    `archive_tag_family`; -1: refused in `archive_pending`'s words)."""
    var body = seam_archive_body(family)
    if body == ARCHIVE_AT_LINEAR:
        return archive_load_unit_linear(members, tag, saved, index)
    if body == ARCHIVE_AT_DECOMPOSITION:
        return archive_load_unit_decomposition(members, tag, saved, index)
    if body == ARCHIVE_AT_KERNEL:
        return archive_load_unit_kernel(members, tag, saved, index)
    if body == ARCHIVE_AT_PROB:
        return archive_load_unit_prob(members, tag, saved, index)
    if body == ARCHIVE_AT_TREES:
        return archive_load_unit_trees(members, tag, saved, index)
    if body == ARCHIVE_AT_CLUSTER:
        return archive_load_unit_cluster(members, tag, saved, index)
    if body == ARCHIVE_AT_GBDT:
        return archive_load_unit_gbdt(members, tag, saved, index)
    if body == ARCHIVE_AT_NEIGHBORS:
        return archive_load_unit_neighbors(members, tag, saved, index)
    if body == ARCHIVE_AT_DENSITY:
        return archive_load_unit_density(members, tag, saved, index)
    if body == ARCHIVE_AT_SPECTRAL:
        return archive_load_unit_spectral(members, tag, saved, index)
    if body == ARCHIVE_AT_ARIMA:
        return archive_load_unit_arima(members, tag, saved, index)
    if body == ARCHIVE_AT_SERIES:
        return archive_load_unit_series(members, tag, saved, index)
    if body == ARCHIVE_AT_NNLAYER:
        return archive_load_unit_nnlayer(members, tag, saved, index)
    raise Error(archive_pending(tag))
