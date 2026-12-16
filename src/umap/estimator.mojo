# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""End-to-end host-list UMAP surface for the supported 2D/3D slice."""

# DEVIATION 2486: bulk host staging; stream/lifetime boundaries unchanged.
from core.hostptr import copy_f32
from max.gpu.host import DeviceContext
from std.math import isfinite
from neighbors.seam_knn import seam_knn_search  # one whole search through the nbr stack's entry (split build)
from umap.graph import FuzzySimplicialGraph, fuzzy_simplicial_graph, canonicalize_self_neighbors
from umap.params import UMAPParams
from umap.sparse_estimator import sparse_fit_transform


def fuzzy_graph_from_data_reference(
    ctx: DeviceContext,
    x_rowmajor: List[Float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
) raises -> FuzzySimplicialGraph:
    """Reuse mojolearn's exact k-NN surface, then build UMAP memberships.

    The DENSE n x n reference adapter the checks compare the sparse route
    against (`umap/checks/*`); no binding reaches it (the public fit is
    `sparse_fit_transform`). Named a reference so the host-route guard
    reads it as one (lane cpu3-neighbors, 2026-10-04)."""
    params.validate(n_samples)
    if n_features < 1 or len(x_rowmajor) != n_samples * n_features:
        raise Error("UMAP input does not match its declared shape")
    for i in range(len(x_rowmajor)):
        if not isfinite(x_rowmajor[i]):
            raise Error("UMAP input coordinates must be finite")
    var hx = ctx.enqueue_create_host_buffer[DType.float32](len(x_rowmajor))
    copy_f32(x_rowmajor.unsafe_ptr(), hx.unsafe_ptr(), len(x_rowmajor))
    var hd = ctx.enqueue_create_host_buffer[DType.float32](
        n_samples * params.n_neighbors
    )
    var hi = ctx.enqueue_create_host_buffer[DType.uint32](
        n_samples * params.n_neighbors
    )
    _ = seam_knn_search(
        ctx, hx.unsafe_ptr(), n_samples, hx.unsafe_ptr(), n_samples,
        n_features, params.n_neighbors, hd.unsafe_ptr(), hi.unsafe_ptr(),
    )
    var distances = List[Float32]()
    var indices = List[UInt32]()
    for i in range(n_samples * params.n_neighbors):
        distances.append(hd.unsafe_ptr().unsafe_load(i))
        indices.append(hi.unsafe_ptr().unsafe_load(i))
    _ = hx^
    _ = hd^
    _ = hi^
    canonicalize_self_neighbors(indices, distances, n_samples, params.n_neighbors)
    return fuzzy_simplicial_graph(
        indices^, distances^, n_samples, params.n_neighbors,
        params.set_op_mix_ratio,
    )


def fit_transform(
    ctx: DeviceContext,
    x_rowmajor: List[Float32],
    n_samples: Int,
    n_features: Int,
    params: UMAPParams,
    out_indptr: Int = 0,
    out_indices: Int = 0,
    out_data: Int = 0,
    out_ab: Int = 0,
) raises -> List[Float32]:
    """Exact k-NN → CSR fuzzy graph → spectral init → mode-specific optimizer.
    `out_*` (lane sc-ann-1-umap): the fitted graph's CSR and the curve's
    (a, b) into the caller's arrays (umap/graph_out.mojo; 0 skips).

    FAST uses a conflict-free GPU Jacobi optimizer with one owner per output
    row and an epoch snapshot; it is tolerance-compared, not bit-compared, to
    the serial update trajectory. IDENTICAL retains the k-NN/eigensolver
    cross-vendor contracts and the optimizer's stable host update order.
    """
    return sparse_fit_transform(
        ctx, x_rowmajor, n_samples, n_features, params,
        out_indptr=out_indptr, out_indices=out_indices, out_data=out_data, out_ab=out_ab,
    )
