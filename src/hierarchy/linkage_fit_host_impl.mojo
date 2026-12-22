# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The typed host single-linkage fit of `bindings/_mojolearn_linkage_host.mojo`
and `hierarchy/solver_descriptor_host.mojo`: moved whole from
`solver/mojolearn_solver_host_impl.mojo` (lane binding-split-1, 2026-11-28)
when the linkage left the solver bindings for bindings of its own release
family (cluster). The body is that file's, character for character."""
from core.hostptr import read_f32
from hierarchy.checks.linkage_oracle import host_extract_flattened_clusters
from hierarchy.host.linkage_host import host_dendrogram_fast, host_prim_mst
from hierarchy.impl.cluster.detail.connectivities import (
    DISTANCE_L2_EXPANDED,
    DISTANCE_L2_SQRT_EXPANDED,
    PAIRWISE_MAX_ROWS,
)
from x_cluster.single_order import single_linkage_prim_order


def linkage_fit_host_into(
    x_address: Int, chp: MutPointer[Int32, MutUntrackedOrigin], lp: MutPointer[Int32, MutUntrackedOrigin],
    ip: MutPointer[Int32, MutUntrackedOrigin], n_rows: Int, n_cols: Int, n_clusters: Int, metric: Int,
    use_knn: Bool,
) raises:
    # `linkage_fit_host`'s guards, then `cuvs_single_linkage`'s, then
    # `get_distance_graph`'s, then `pairwise_distances`'s, in the order
    # the device path reaches them and in their words.
    if n_rows < 2:
        raise Error(
            "linkage_fit_host needs n_rows >= 2, got " + String(n_rows)
        )
    if n_cols < 1:
        raise Error(
            "linkage_fit_host needs n_cols >= 1, got " + String(n_cols)
        )
    if n_clusters > n_rows:
        raise Error(
            "hierarchy.single_linkage: n_clusters must be less than or equal"
            " to the number of data points (n_clusters=" + String(n_clusters)
            + ", n_rows=" + String(n_rows) + ")"
        )
    if n_clusters < 1:
        raise Error(
            "hierarchy.single_linkage: n_clusters=" + String(n_clusters)
            + " < 1 refused by name (their extract_flattened_clusters would"
            " index children at a negative offset)"
        )
    if use_knn:
        raise Error(
            "hierarchy.get_distance_graph: Linkage::KNN_GRAPH (connectivity="
            "'knn', c=15) refused: the knn-graph connectivity and the"
            " cross-component connection it needs are not implemented;"
            " use connectivity='pairwise'"
        )
    if n_rows > PAIRWISE_MAX_ROWS:
        raise Error(
            "AgglomerativeClustering: n_rows=" + String(n_rows)
            + " > " + String(PAIRWISE_MAX_ROWS)
            + "; the dense n x n connectivity matrix overflows its 32-bit"
            " index past that. Fit at most " + String(PAIRWISE_MAX_ROWS) + " rows"
        )
    if metric != DISTANCE_L2_SQRT_EXPANDED and metric != DISTANCE_L2_EXPANDED:
        raise Error(
            "AgglomerativeClustering: metric=" + String(metric)
            + " is refused; only the Euclidean distance (1, 'euclidean' or"
            " 'l2') and its square (0) are implemented"
        )
    var x = read_f32(x_address, n_rows * n_cols)
    # THE FIT: the oracle's four stages, in the oracle's order.
    # lane cluster-cpu (2026-09-28): the oracle's matrix + Kruskal +
    # dendrogram, as Prim's walk under the same total order
    # (hierarchy/host/linkage_host.mojo; same edges, same order, same
    # children, checked by hierarchy/checks/linkage_host_check.mojo).
    var mst = host_prim_mst(x, n_rows, n_cols, metric == DISTANCE_L2_SQRT_EXPANDED)
    if len(mst.lo) != n_rows - 1:
        raise Error(
            "linkage_fit: the host MST has " + String(len(mst.lo))
            + " edges, not n_rows - 1; nothing written"
        )
    var children = host_dendrogram_fast(mst.lo, mst.hi, n_rows)
    var labels = host_extract_flattened_clusters(children, n_clusters, n_rows)
    if len(children) != (n_rows - 1) * 2 or len(labels) != n_rows:
        raise Error("linkage_fit: the host dendrogram or labels have an unexpected length; nothing written")
    # lane w702: each merge's children in scikit-learn's order (x_cluster/single_order.mojo, the device route's body)
    var edges = List[Int32](capacity=2 * (n_rows - 1))
    for t in range(n_rows - 1):  # driver-loop: over the merges (each edge's two rows side by side)
        edges.append(mst.lo[t])
        edges.append(mst.hi[t])
    single_linkage_prim_order(children, edges, n_rows)
    for i in range((n_rows - 1) * 2):
        chp[i] = children[i]
    for i in range(n_rows):
        lp[i] = labels[i]
    ip[0] = Int32(-1)
    ip[1] = Int32(1)


