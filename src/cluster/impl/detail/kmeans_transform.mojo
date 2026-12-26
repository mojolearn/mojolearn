# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `n x k` distance matrix of `KMeans.transform` (2026-09-15).

Reference: `cuvs::cluster::kmeans::detail::kmeans_transform`
(`cuvs/cpp/src/cluster/detail/kmeans.cuh:1178-1219`, v26.08.00), which tiles
the rows and calls `pairwise_distance_kmeans` (`kmeans_common.cuh:315-345`)
under the model's metric; every metric but the two L2 ones is refused, as the
fit refuses it.

THE ANSWER IS THE EUCLIDEAN DISTANCE UNDER BOTH METRICS (lane w920,
2026-12-25), as scikit-learn's `KMeans.transform` answers it
(`sklearn/cluster/_kmeans.py` `_transform`: `euclidean_distances(X,
cluster_centers_)`). cuVS answers the squared one under `L2Expanded`, and so
did this kernel. The metric stays the fit's own measure (inertia, score). No
caller reads the squares: the assignment and the costs have the fused kernel.

THE CELL TAKES THE DIFFERENCES (lane w920a, 2026-12-25): `centre_distance`
(cluster/plus_plus_cells.mojo), the root of the one distance body
(neighbors/impl/distance/detail/distance_cells.mojo `sqeuclidean_rows`), the
same words MiniBatchKMeans' transform answers; the host column
(`kmeans_oracle.mojo::host_kmeans_transform`) calls it too. cuVS and the
fused argmin of predict expand the square, `xn + yn - 2 x.y`, which in
float32 answers 0 for the distance 5 of (30003, 40004) from (30000, 40000);
a label only needs the order of the costs, but this answer is read. So where
two centres are equally far up to that rounding, `transform(X)` at
`predict(X)` can lie above the row's minimum by the rounding of the
expansion. The features are folded in ascending order on every column. No
reduction runs across cells, so the launch geometry below is scheduling only
and moves no bit.
"""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632


from max.gpu import block_dim, block_idx, thread_idx

from cluster.plus_plus_cells import centre_distance


#: Threads per block. SCHEDULING ONLY: each thread writes one cell from its
#: own row and column, with no reduction across threads, so this width
#: cannot move a bit.
comptime TRANSFORM_TPB = 256


def kmeans_transform_kernel(
    dist_out: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    centroids: MutPointer[Float32, MutAnyOrigin],
    n_samples_in: Int32,
    n_clusters_in: Int32,
    n_features_in: Int32,
):
    """One thread per cell `(row, col)` of the row-major `n x k` output."""
    var cell = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var k = Int(n_clusters_in)
    var n = Int(n_samples_in)
    if cell >= n * k:
        return
    var d = Int(n_features_in)
    var row = cell // k
    var col = cell - row * k
    # Tried 2026-10-08 (MOJOLEARN_KMEANS_DIRECT_DISTANCE, arm direct4 of kmeans_assign, run ge123e6f9): (x-c)^2 distances in
    # place of the expansion; NV/AMD kmeans istella 12.7x/6.2x, taxi 1.78x/1.96x SLOWER; inertia SAME -> deleted (both direct
    # arms). Recoverable at main 42d1e42c6; row in docs/apple-fast/EXPERIMENTS.md.
    # That timing was the fit's assignment. The transform takes the differences for its accuracy (module docstring).
    dist_out.unsafe_store(cell, centre_distance(x, row * d, centroids, col * d, d))
