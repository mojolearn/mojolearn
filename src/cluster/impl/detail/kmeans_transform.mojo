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

THE CELL IS THE FUSED KERNEL'S, and its root. Both of the reference's paths,
the pairwise `distance<L2Expanded>` of transform and the fused argmin of
predict, form a cell with the same `l2_exp_distance_op`
(`distance/detail/distance_ops/l2_exp.cuh:95-136`): `acc += x * y` over the
features, `xn + yn - 2 * acc`, the positivity clamp, then `sqrt` per cell
(there for `L2SqrtExpanded` only). This kernel writes the dot product with
the fused kernel's pinned spelling (`simt_kernel.mojo`, IDENTITY_PATHS rows 9
and 10): ascending feature order through `identical_mul_add`, every partial
through `ftz`. The rest of the cell is `centre_distance`
(cluster/plus_plus_cells.mojo), the one body the host column
(`kmeans_oracle.mojo::host_kmeans_transform`) calls too. It answers 0 for a
row that IS the centre and has no other guard: the fused kernel's (a square
below 1e-3 between equal norms is 0) serves an argmin, not an answer. So
`transform(X)[i, predict(X)[i]]` is the row minimum bit for bit, but for a
row with two centres that near.

DEVIATION 2790: the reference's pairwise kernel accumulates the dot product
in its contraction policy's tile order (or a GEMM), which is a vendor and
policy dependent summation order; here the order is ascending feature index
on every column, the order the fused kernel already pins. No reduction runs
across cells, so the launch geometry below is scheduling only and moves no
bit.
"""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632


from max.gpu import block_dim, block_idx, thread_idx

from checks.numerics import ftz, identical_mul_add
from cluster.plus_plus_cells import centre_distance


#: Threads per block. SCHEDULING ONLY: each thread writes one cell from its
#: own row and column, with no reduction across threads, so this width
#: cannot move a bit.
comptime TRANSFORM_TPB = 256


def kmeans_transform_kernel(
    dist_out: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    centroids: MutPointer[Float32, MutAnyOrigin],
    x_norm: MutPointer[Float32, MutAnyOrigin],
    centroid_norm: MutPointer[Float32, MutAnyOrigin],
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
    var acc = Float32(0.0)
    for p in range(d):
        acc = ftz(
            identical_mul_add(
                ftz(x.unsafe_load(row * d + p)),
                ftz(centroids.unsafe_load(col * d + p)),
                acc,
            )
        )
    # Tried 2026-10-08 (MOJOLEARN_KMEANS_DIRECT_DISTANCE, arm direct4 of kmeans_assign, run ge123e6f9): (x-c)^2 distances in
    # place of the expansion; NV/AMD kmeans istella 12.7x/6.2x, taxi 1.78x/1.96x SLOWER; inertia SAME -> deleted (both direct
    # arms). Recoverable at main 42d1e42c6; row in docs/apple-fast/EXPERIMENTS.md.
    var dist = centre_distance(
        acc, x_norm.unsafe_load(row), centroid_norm.unsafe_load(col), x, row * d, centroids, col * d, 1, d
    )
    dist_out.unsafe_store(cell, dist)
