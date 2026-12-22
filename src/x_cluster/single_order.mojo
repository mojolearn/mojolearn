# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SCIKIT-LEARN'S ORDER OF A SINGLE-LINKAGE MERGE'S TWO CHILDREN (lane w702, 2026-12-22): ONE BODY for both routes of
AgglomerativeClustering(linkage='single') without a connectivity graph (hierarchy/estimator.mojo and
hierarchy/linkage_fit_host_impl.mojo, the spanning tree routes; x_cluster/agglo.mojo `agglo_tree(prim_order=True)`, the
dense merge loop), on every column. The two routes had two orders of their own (the lower row's cluster first; the
lower node id first).

THE RULE. sklearn/cluster/_agglomerative.py `linkage_tree` (single, no connectivity, a metric of DistanceMetric:
euclidean, manhattan) runs `_hierarchical.mst_linkage_core`, Prim's walk from ROW 0, whose edge i is (the row visited
i-th, the row visited next), sorts the edges by distance (stable) and names each merge's children by
`single_linkage_label`: (find(left), find(right)). An edge's left row was visited just before its right one, and the
clusters below a distance are runs of the visit order, so a merge's FIRST child is the cluster Prim's walk from row 0
visits first. (SciPy's linkage, which scikit-learn calls for cosine, for a precomputed matrix and for the other
linkages, puts the lower node id first: those keep the merge loop's order.)

THE WALK WITHOUT PRIM. Prim's walk enters a cluster by one row and visits all of it before it leaves (every edge out
of the cluster is longer than those inside), so the order follows from the merge tree alone: the root is entered at row
0; a merge entered at row e visits first the child that holds e, entered at e, then the other, entered at that child's
end of the merge's spanning tree edge (the closest pair of rows across the two children). With exactly equal
distances several trees are minimal and scikit-learn's may be another than ours; the order is then this rule's on ours.

Serial by nature: a merge's entry row is known after its parent's. Integer words, three passes over the n - 1 merges,
once per fit; nothing over X."""


def single_linkage_prim_order(mut children: List[Int32], edges: List[Int32], n: Int) raises:
    """Put each merge's two children (`children`, (n - 1) x 2, node n + t made by merge t) in the module note's order.
    `edges` ((n - 1) x 2) is each merge's spanning tree edge, its two rows in either order."""
    var m = n - 1
    if len(children) != 2 * m or len(edges) != 2 * m:
        raise Error("single_linkage_prim_order: " + String(len(children)) + " child words and " + String(len(edges))
            + " edge words for " + String(m) + " merges")
    if m < 1:
        return
    var size = List[Int32](length=n + m, fill=1)
    for t in range(m):  # driver-loop: over the merge tree's nodes (a merge's size is its children's)
        size[n + t] = size[Int(children[2 * t])] + size[Int(children[2 * t + 1])]
    # each node's first place when the tree's leaves are laid out left child first (a row's own place)
    var place = List[Int32](length=n + m, fill=0)
    for t in range(m - 1, -1, -1):  # driver-loop: over the merge tree's nodes, the root first
        var a = Int(children[2 * t])
        place[a] = place[n + t]
        place[Int(children[2 * t + 1])] = place[n + t] + size[a]
    var entry = List[Int32](length=n + m, fill=0)  # the row the walk enters each node by; the root's is row 0
    for t in range(m - 1, -1, -1):  # driver-loop: over the merge tree's nodes, the root first
        var a = Int(children[2 * t])
        var b = Int(children[2 * t + 1])
        var split = place[b]  # the rows below a lie before it, those below b from it on
        var u = edges[2 * t]
        var v = edges[2 * t + 1]
        if place[Int(u)] >= split:
            swap(u, v)
        var e = entry[n + t]
        if place[Int(e)] < split:
            entry[a] = e
            entry[b] = v
        else:
            entry[b] = e
            entry[a] = u
            children[2 * t] = Int32(b)
            children[2 * t + 1] = Int32(a)
