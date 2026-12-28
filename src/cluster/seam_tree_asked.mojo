# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A K-D TREE BUILT, ASKED ONE QUESTION AND DROPPED, ITS ROWS AND ITS ANSWER ON THE DEVICE (lane w1024, 2026-12-28).
scipy.spatial's tree functions (x_neighbors/graph_fn_entry.mojo `_kdtree_lent`) are of the graph functions' unit and the tree
is the cluster unit's: this is the one call between them, cluster/clext_trees.mojo `tree_asked`.

In the single library the function here is that call. A split build stages capi/split/front/cluster/seam_tree_asked.mojo over
this file: the same name, one call of the cluster unit (capi/split/unit_cluster.mojo answers SEAM_TREE_ASKED), which compiles
the tree for its own members already.

COST (Care): once per call of a tree function that was lent an array on the device; no other call reaches it. Beside
cluster/seam_neighbor_tree.mojo and not in it: that seam asks the tree a STATE keeps, k nearest or a dense radius matrix.
Ids: core/seam_ids_u3.mojo."""
from cluster.clext_trees import tree_asked
from cluster.tree_ask import TreeAsk


@always_inline
def seam_tree_asked(mut ask: TreeAsk) raises:
    """`tree_asked`: the answer's words are written into `ask`."""
    tree_asked(ask)
