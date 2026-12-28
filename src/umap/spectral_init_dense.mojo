# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP's DENSE-GRAPH SPECTRAL START (lane untangle3, 2026-12-09: SPLIT out of the UMAP spectral initialization with
the statements unchanged when that module moved to the cluster family as spectral/umap_spectral_init.mojo). These two
take a dense fuzzy graph (umap/graph.mojo) and build its positive COO with UMAP's own device kernel
(umap/optimizer_identical_device.mojo `umap_dense_positive_coo_device`), so they stay in the UMAP family; the solve is
the cluster family's `spectral_initialize_device_coo`, reached ONCE PER START through spectral/seam_umap_spectral.mojo
(the single library inlines the same call; a split build runs it in the cluster unit). The native checks call them.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from umap.graph import FuzzySimplicialGraph
from umap.optimizer_identical_device import umap_dense_positive_coo_device
from spectral.seam_umap_spectral import seam_umap_spectral_coo as spectral_initialize_device_coo


def spectral_initialize_weights(
    ctx: DeviceContext,
    weights: List[Float32],
    n_samples: Int,
    n_components: Int,
    n_neighbors: Int,
    seed: UInt64,
) raises -> List[Float32]:
    """Return row-major 2D/3D initialization, canonically signed and scaled.

    The eigensolver and normalized Laplacian are the repository's shipped
    spectral implementation. IDENTICAL inherits its pinned reductions and
    seeded Lanczos path. FAST inherits its faster numeric kernels. The
    device post-pass is ordered in both modes: the largest-magnitude entry in each
    column is made positive, each column is scaled to max magnitude 10, takes the
    start's seeded noise and is laid into [0, 10].
    """
    if n_components != 2 and n_components != 3:
        raise Error("UMAP spectral initialization supports only 2D or 3D")
    # The shipped Lanczos configuration uses k=n_components+1 and requires
    # ncv=n-k > k+1 at these small shapes.
    if n_samples < 2 * n_components + 4:
        raise Error("UMAP spectral initialization has too few samples")
    # the dense graph's validation and positive COO on the device
    # (`umap_dense_positive_coo_device`, lane cpu3-neighbors)
    var coo = umap_dense_positive_coo_device(ctx, weights, n_samples)
    var nnz = coo.nnz
    # shared handles (DeviceBuffer copies retain the same allocation, no data
    # copy): moving fields out of coo is refused (Mojo 1.0 partial move)
    var res = spectral_initialize_device_coo(
        ctx, n_samples, nnz, coo.rows.copy(), coo.cols.copy(), coo.vals.copy(),
        n_components, n_neighbors, seed,
    )
    _ = coo^
    return res^


def spectral_initialize(
    ctx: DeviceContext,
    graph: FuzzySimplicialGraph,
    n_components: Int,
    seed: UInt64,
) raises -> List[Float32]:
    return spectral_initialize_weights(
        ctx, graph.weights, graph.n_samples, n_components,
        graph.n_neighbors, seed,
    )
