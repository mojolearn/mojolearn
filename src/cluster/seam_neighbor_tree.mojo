# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TREE OF A MANIFOLD STATE, ASKED AND DROPPED (lane w767, 2026-12-23; the state's own tree since lane w997). Isomap
and LocallyLinearEmbedding with neighbors_algorithm='kd_tree' / 'ball_tree' (decomposition/xdecomp_member.mojo
`_mani_tree_ask`) take their neighbours from a tree their state HOLDS (cluster/tree_state.mojo `StateTree`, a leaf both
units compile): cluster/neighbor_search.mojo `neighbor_state_tree` builds and walks it, `neighbor_state_drop` drops it.
Reached here ONCE PER FIT OR TRANSFORM, and once before a state's rows change or it is freed, for a state with a tree.
The member imported that module directly at first, so the decomposition unit compiled the space tree, its device
kernels and the kernel-density bodies they share a second time.

In the single library the functions here are those calls. A split build stages
capi/split/front/cluster/seam_neighbor_tree.mojo over this file: the same names, one call of the cluster unit
(capi/split/unit_cluster.mojo answers SEAM_NEIGHBOR_TREE), which compiles the tree for its own members already.

COST (Care): once per fit or transform call that names a tree; every other fit asks nothing. The build and the walk stay
inside the callee; the rows, the queries and the answer are the caller's address words (host addresses, or on a GPU
library THE FOLD X WORDS of slots). Ids: core/seam_ids_u3.mojo."""
from cluster.neighbor_search import neighbor_state_drop, neighbor_state_tree
from cluster.tree_state import StateTree


@always_inline
def seam_neighbor_tree(mut kept: StateTree, lle: Bool, kind: Int, rows_address: Int, n: Int, d: Int, code: Int,
                       p: Float64, queries_address: Int, nq: Int, k: Int, radius: Float64, others: Bool,
                       distances_address: Int, ids_address: Int) raises:
    """`neighbor_state_tree` on the state's tree `kept`; `lle` names the estimator in its refusals
    (LocallyLinearEmbedding, else Isomap)."""
    neighbor_state_tree(kept, String("LocallyLinearEmbedding") if lle else String("Isomap"), kind, rows_address, n, d,
                        code, p, queries_address, nq, k, radius, others, distances_address, ids_address)


@always_inline
def seam_neighbor_tree_drop(mut kept: StateTree) raises:
    """`neighbor_state_drop`: a state with no tree makes no call."""
    if kept.search.built:
        neighbor_state_drop(kept)
