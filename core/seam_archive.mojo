# SPDX-License-Identifier: Apache-2.0
"""THE FRONT'S CALLS INTO THE FAMILIES' MODEL FILE BODIES (lane split-seams-b, 2026-12-08): core/archive_member_entry.mojo
asks the family that owns a fitted state for its file's members (save), and the family that reads a format for its
load body. In the single library these are the direct calls below, by family, to the per-unit bodies
core/archive_unit_<unit>.mojo (the branches of the old `_save_members` / `_load_of`, moved unchanged); a split build
stages capi/split/front/core/seam_archive.mojo over this file: the same names, each call made through the owning unit's
entry (SEAM_ARCHIVE_SAVE / SEAM_ARCHIVE_LOAD), so the front compiles no family's reader or writer.

Once per model save or load; never on a fit's, predict's or step's path. The family test is one compare chain."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_write import NativeArchiveMember
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.archive_member_common import ArchiveLoad
from core.archive_words import archive_pending
from core.member_families import (
    MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_CD, MEMBER_FAMILY_LOGISTIC,
    MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_MANIFOLD, MEMBER_FAMILY_KERNEL_RIDGE,
    MEMBER_FAMILY_KERNEL_APPROX, MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_GP, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_TREE,
    MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_ISOLATION_FOREST, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_DENSITY,
    MEMBER_FAMILY_MIXTURE, MEMBER_FAMILY_HIERARCHY, MEMBER_FAMILY_SPECTRAL, MEMBER_FAMILY_NEIGHBORS,
    MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_X, MEMBER_FAMILY_NN_LAYER,
)
from glm.archive_unit_linear import archive_save_unit_linear, archive_load_unit_linear
from decomposition.archive_unit_decomposition import archive_save_unit_decomposition, archive_load_unit_decomposition
from kernel_methods.archive_unit_kernel import archive_save_unit_kernel, archive_load_unit_kernel
from xtrees.archive_unit_trees import archive_save_unit_trees, archive_load_unit_trees
from cluster.archive_unit_cluster import archive_save_unit_cluster, archive_load_unit_cluster
from tsa.archive_unit_series import (
    archive_save_unit_arima, archive_load_unit_arima, archive_save_unit_series, archive_load_unit_series,
)
from sequence.archive_unit_nnlayer import archive_save_unit_nnlayer, archive_load_unit_nnlayer

# the body of each family (the unit tools/ops/capi_units.json gives it: linear, decomposition, kernel, trees, cluster,
# nnmodels, series, nnlayer)
comptime _NONE = 0
comptime _LINEAR = 1
comptime _DECOMPOSITION = 2
comptime _KERNEL = 3
comptime _TREES = 4
comptime _CLUSTER = 5
comptime _ARIMA = 6
comptime _SERIES = 7
comptime _NNLAYER = 8


@always_inline
def _body(family: Int) -> Int:
    if (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_LINEAR or family == MEMBER_FAMILY_CD
            or family == MEMBER_FAMILY_LOGISTIC):
        return _LINEAR
    if family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_MANIFOLD:
        return _DECOMPOSITION
    if (family == MEMBER_FAMILY_KERNEL_RIDGE or family == MEMBER_FAMILY_KERNEL_APPROX
            or family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_GP):
        return _KERNEL
    if (family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES
            or family == MEMBER_FAMILY_ISOLATION_FOREST or family == MEMBER_FAMILY_GBDT):
        return _TREES
    if (family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_MIXTURE or family == MEMBER_FAMILY_HIERARCHY
            or family == MEMBER_FAMILY_SPECTRAL or family == MEMBER_FAMILY_NEIGHBORS or family == MEMBER_FAMILY_HDBSCAN
            or family == MEMBER_FAMILY_KMEANS):  # KMeans: unit cluster's since lane untangle2-map (O4)
        return _CLUSTER
    if family == MEMBER_FAMILY_FORECAST:
        return _ARIMA
    if family == MEMBER_FAMILY_FORECAST_X:
        return _SERIES
    if family == MEMBER_FAMILY_NN_LAYER:
        return _NNLAYER
    return _NONE


@always_inline
def seam_archive_save(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """The file's members of a fitted state made by name (the old `_save_members`), by its family's body."""
    var body = _body(plan.family)
    if body == _LINEAR:
        return archive_save_unit_linear(plan, record, state)
    if body == _DECOMPOSITION:
        return archive_save_unit_decomposition(plan, record, state)
    if body == _KERNEL:
        return archive_save_unit_kernel(plan, record, state)
    if body == _TREES:
        return archive_save_unit_trees(plan, record, state)
    if body == _CLUSTER:
        return archive_save_unit_cluster(plan, record, state)
    if body == _ARIMA:
        return archive_save_unit_arima(plan, record, state)
    if body == _SERIES:
        return archive_save_unit_series(plan, record, state)
    if body == _NNLAYER:
        return archive_save_unit_nnlayer(plan, record, state)
    raise Error("AttributeError: '" + record.name + "' object has no attribute 'save'")


@always_inline
def seam_archive_load(family: Int, members: List[NativeArchiveDecoded], tag: String, saved: String,
                      index: Int) raises -> ArchiveLoad:
    """The load body of format `tag` (the old `_load_of`), by the family that reads it (core/archive_words.mojo
    `archive_tag_family`; -1: refused in `archive_pending`'s words)."""
    var body = _body(family)
    if body == _LINEAR:
        return archive_load_unit_linear(members, tag, saved, index)
    if body == _DECOMPOSITION:
        return archive_load_unit_decomposition(members, tag, saved, index)
    if body == _KERNEL:
        return archive_load_unit_kernel(members, tag, saved, index)
    if body == _TREES:
        return archive_load_unit_trees(members, tag, saved, index)
    if body == _CLUSTER:
        return archive_load_unit_cluster(members, tag, saved, index)
    if body == _ARIMA:
        return archive_load_unit_arima(members, tag, saved, index)
    if body == _SERIES:
        return archive_load_unit_series(members, tag, saved, index)
    if body == _NNLAYER:
        return archive_load_unit_nnlayer(members, tag, saved, index)
    raise Error(archive_pending(tag))
