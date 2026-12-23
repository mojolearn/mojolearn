# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE-QUERY TREE SEARCH, HANDED OUT (lane w767, 2026-12-23). Isomap and LocallyLinearEmbedding with
neighbors_algorithm='kd_tree' / 'ball_tree' (decomposition/xdecomp_member.mojo `_mani_tree_knn`) take their neighbours from
a tree built, asked once and dropped: cluster/neighbor_search.mojo `neighbor_tree_knn_once`, reached here ONCE PER FIT OR
TRANSFORM. The member imported that module directly, so the decomposition unit compiled the space tree, its device
kernels and the kernel-density bodies they share a second time.

In the single library the function here is that call. A split build stages
capi/split/front/cluster/seam_neighbor_tree.mojo over this file: the same name, one call of the cluster unit
(capi/split/unit_cluster.mojo answers SEAM_NEIGHBOR_TREE_KNN_F32), which compiles the tree for its own members already.

COST (Care): once per fit or transform call that names a tree; every other fit asks nothing. The build and the walk stay
inside the callee; the rows, the queries and the answer are the caller's host addresses, as they were. Ids:
core/seam_ids_u3.mojo."""
from cluster.neighbor_search import neighbor_tree_knn_once


@always_inline
def seam_neighbor_tree_knn_f32(lle: Bool, kind: Int, leaf_size: Int, rows_address: Int, n: Int, d: Int, code: Int,
                               p: Float64, queries_address: Int, nq: Int, k: Int, others: Bool, distances_address: Int,
                               ids_address: Int) raises:
    """`neighbor_tree_knn_once` with the row numbers as float32 words; `lle` names the estimator in its refusals
    (LocallyLinearEmbedding, else Isomap)."""
    neighbor_tree_knn_once[DType.float32](
        String("LocallyLinearEmbedding") if lle else String("Isomap"), kind, leaf_size, rows_address, n, d, code, p,
        queries_address, nq, k, others, distances_address, ids_address)
