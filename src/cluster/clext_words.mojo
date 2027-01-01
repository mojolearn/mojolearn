# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF THE CLUSTER_EXT MEMBERS (lane w738, 2026-12-23): the kinds, their NEW words (core/schema/
cluster_ext.json packs them), their fitted blocks and their queries. Read by cluster/clext_member.mojo, its two parts
(cluster/clext_trees.mojo, cluster/clext_biclusters.mojo) and the route row. Constants and names only.

NEW words, all Float64, word 0 the kind:
  NCA (0)            [1] init (cluster/nca_run.mojo NCA_INIT_*), [2..4] the init array's header (given, rows, cols),
                     [5] n_components (-1 None), [6] max_iter, [7] tol, [8] seed; then the init array's float32 words
  KDTREE (1),        [1] leaf_size, [2] the metric's code, [3] p, [4..6] sample_weight's header, [7] unused; then
  BALLTREE (2)       metric_params' tail (neighbors/metric_space.mojo THE WORDS, from word 8), then the weights'
                     float32 words
  COCLUSTERING (3),  [1] row clusters, [2] column clusters (kind 3: not read, one n_clusters), [3] svd_method,
  BICLUSTERING (4)   [4] n_svd_vecs (-1 None), [5] mini_batch, [6] init (cluster/bicluster_run.mojo BC_INIT_*), [7..9] the init
                     array's header, [10] n_init, [11] seed, [12] method, [13] n_components, [14] n_best; then the
                     init array's float32 words"""
from core.abi.abi_core import MEMBER_BLOCK_FAMILY

comptime CX_KIND_NCA = 0
comptime CX_KIND_KDTREE = 1
comptime CX_KIND_BALLTREE = 2
comptime CX_KIND_COCLUSTERING = 3
comptime CX_KIND_BICLUSTERING = 4
comptime CX_KINDS = 5

#: a KDTree's metric word of the minkowski distance in a periodic box (cluster/space_tree_cells.mojo TREE_METRIC_PERIODIC:
#: rows of twice the coordinates; scipy.spatial.cKDTree's boxsize, x_neighbors/graph_fn_entry.mojo `_kd_plan`)
comptime CX_METRIC_PERIODIC = 190

comptime CX_NCA_WORDS = 9
comptime CX_TREE_WORDS = 8
comptime CX_BICLUSTER_WORDS = 15

#: MEMBER_BLOCK_SCALARS' count: NCA [features, components, classes, n_iter_]; a tree [rows, features, nodes, levels];
#: a biclustering [rows, columns, row clusters, column clusters]
comptime CX_SCALARS = 4

#: the fitted blocks (exported by index after SCALARS): NCA components_ (components x features) and a tree's data
#: (rows x features) are the first; a biclustering's row_labels_ and column_labels_ (1 x n int32) the first two
comptime CX_BLOCK_FIRST = MEMBER_BLOCK_FAMILY
comptime CX_BLOCK_SECOND = MEMBER_BLOCK_FAMILY + 1
#: by name only: rows_ and columns_ (float32 0 / 1, biclusters x n), made from the labels at each read
comptime CX_BLOCK_ROWS = MEMBER_BLOCK_FAMILY + 2
comptime CX_BLOCK_COLUMNS = MEMBER_BLOCK_FAMILY + 3
#: by name only, fitted or not: valid_metrics, NUL-ended names
comptime CX_BLOCK_VALID_METRICS = MEMBER_BLOCK_FAMILY + 4
#: by name only: a tree's idx_array (1 x rows int32), the rows in the tree's order
comptime CX_BLOCK_ORDER = MEMBER_BLOCK_FAMILY + 5
#: by name only: a tree's execution_ (1 x 3 int32, cluster/clext_trees.mojo TREE_EXEC_*): whether the build and the last
#: query ran on the column asked for, and the last query's route (lane w748)
comptime CX_BLOCK_EXECUTION = MEMBER_BLOCK_FAMILY + 6
#: the last query's answer (a RESULT: read right after the call)
comptime CX_BLOCK_DISTANCES = MEMBER_BLOCK_FAMILY + 8
comptime CX_BLOCK_INDICES = MEMBER_BLOCK_FAMILY + 9
comptime CX_BLOCK_STARTS = MEMBER_BLOCK_FAMILY + 10
comptime CX_BLOCK_COUNTS = MEMBER_BLOCK_FAMILY + 11
comptime CX_BLOCK_DENSITY = MEMBER_BLOCK_FAMILY + 12
comptime CX_BLOCK_ROW_INDICES = MEMBER_BLOCK_FAMILY + 13
comptime CX_BLOCK_COLUMN_INDICES = MEMBER_BLOCK_FAMILY + 14
comptime CX_BLOCK_ROW_COUNT = MEMBER_BLOCK_FAMILY + 15
comptime CX_BLOCK_COLUMN_COUNT = MEMBER_BLOCK_FAMILY + 16
comptime CX_BLOCK_SUBMATRIX = MEMBER_BLOCK_FAMILY + 17

#: MEMBER_OP_PREDICT + MEMBER_FAMILY_QUERY, `call.block` (the schema's "query")
comptime CX_QUERY_KNN = 1
comptime CX_QUERY_RADIUS = 2
comptime CX_QUERY_TWO_POINT = 3
comptime CX_QUERY_DENSITY = 4
comptime CX_QUERY_INDICES = 5
comptime CX_QUERY_SHAPE = 6
comptime CX_QUERY_SUBMATRIX = 7

#: `DeviceRoute.flags`: below bit CX_ROUTE_KIT_SHIFT the x_prep image's NB_ROUTE_* bits (naive_bayes/nb_route_rows.mojo),
#: which cluster/nca_run.mojo's 'lda' start reads; from it the biclusterings' kit words: bit 0 the image keeps matrices
#: on its device, the DK_HAS_* word above it (x_decomp/kit_present.mojo)
comptime CX_ROUTE_KIT_SHIFT = 16
comptime CX_ROUTE_RESIDENT = 1
comptime CX_ROUTE_PRESENT_SHIFT = 1


def cx_estimator_name(kind: Int) -> String:
    if kind == CX_KIND_KDTREE:
        return String("KDTree")
    if kind == CX_KIND_BALLTREE:
        return String("BallTree")
    if kind == CX_KIND_COCLUSTERING:
        return String("SpectralCoclustering")
    if kind == CX_KIND_BICLUSTERING:
        return String("SpectralBiclustering")
    return String("NeighborhoodComponentsAnalysis")


def cx_is_tree(kind: Int) -> Bool:
    return kind == CX_KIND_KDTREE or kind == CX_KIND_BALLTREE


def cx_param_words(kind: Int) -> Int:
    """The kind's fixed NEW words."""
    if kind == CX_KIND_NCA:
        return CX_NCA_WORDS
    return CX_TREE_WORDS if cx_is_tree(kind) else CX_BICLUSTER_WORDS
