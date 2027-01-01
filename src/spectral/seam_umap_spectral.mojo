# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP'S SPECTRAL START, HANDED OUT (lane untangle3, 2026-12-09; untangle2-map-AUDIT.md section I: the 4 umap ->
spectral edges). The spectral start's solve is the cluster family's (spectral/umap_spectral_init.mojo, device;
spectral/host/umap_spectral_components_host.mojo, host: both moved there unchanged by this lane). The UMAP family asks
for it ONCE PER UMAP FIT'S INIT: the device whole-graph start and the components report over a positive row-major COO
already on the device (umap/sparse_estimator.mojo, umap/spectral_init_dense.mojo), and their host columns over a host
COO (umap/host/umap_oracle.mojo).

In the single library each function here is the direct call, inlined (@always_inline: the caller's values, the same
call; a value the caller receives is assigned into storage the caller owns, nothing else is added). A split build stages
capi/split/front/spectral/seam_umap_spectral.mojo over this file: the same names, each one call of the spectral unit
(capi/split/unit_spectral.mojo answers 602-605) with the caller's context, buffers and graph BY ADDRESS, so the
decomposition unit compiles none of the eigen solver, the Laplacian or the component kernels; they are compiled in,
and launched by, the spectral unit on the caller's one context.

COST (Care): once per UMAP fit's spectral start; the components loop, every Lanczos iteration and every row stay inside
the callee. Nothing per row, per component or per iteration. Ids: core/seam_ids_u3.mojo.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_u3 import (
    SEAM_UMAP_SPECTRAL_COO, SEAM_UMAP_SPECTRAL_COO_REPORT, SEAM_UMAP_SPECTRAL_WHOLE_HOST, SEAM_UMAP_SPECTRAL_REPORT_HOST,
)
from spectral.impl.sparse.coo import CooGraph
from umap.spectral_components_math import SpectralInitReport
from spectral.umap_spectral_init import spectral_initialize_device_coo, spectral_initialize_device_coo_report
from spectral.host.umap_spectral_components_host import host_spectral_initialize_report, host_spectral_initialize_whole


@always_inline
def seam_umap_spectral_coo(
    ctx: DeviceContext,
    n_samples: Int,
    nnz: Int,
    var rows: DeviceBuffer[DType.int32],
    var cols: DeviceBuffer[DType.int32],
    var vals: DeviceBuffer[DType.float32],
    n_components: Int,
    n_neighbors: Int,
    seed: UInt64,
    truncated_svd: Bool = False,
) raises -> List[Float32]:
    """spectral/umap_spectral_init.mojo `spectral_initialize_device_coo` (the same signature: the caller's statement is
    unchanged)."""
    return spectral_initialize_device_coo(ctx, n_samples, nnz, rows^, cols^, vals^, n_components, n_neighbors, seed,
                                          truncated_svd)


@always_inline
def seam_umap_spectral_coo_report_at(
    ctx: DeviceContext,
    n_samples: Int,
    nnz: Int,
    var rows: DeviceBuffer[DType.int32],
    var cols: DeviceBuffer[DType.int32],
    var vals: DeviceBuffer[DType.float32],
    n_components: Int,
    n_neighbors: Int,
    seed: UInt64,
    report: Int,
) raises:
    """`report[] = spectral_initialize_device_coo_report(...)`: the caller's SpectralInitReport at `report`."""
    var dst = MutPointer[SpectralInitReport, MutUntrackedOrigin](unsafe_from_address=report)
    dst[] = spectral_initialize_device_coo_report(
        ctx, n_samples, nnz, rows^, cols^, vals^, n_components, n_neighbors, seed
    )


@always_inline
def seam_umap_spectral_whole_host_at(coo: Int, embedding: Int, n_samples: Int, n_components: Int, seed: UInt64,
                                     truncated_svd: Bool = False) raises:
    """`embedding[] = host_spectral_initialize_whole(coo[], ...)`: the caller's CooGraph at `coo`, its List[Float32] at
    `embedding`."""
    var graph = MutPointer[CooGraph, MutUntrackedOrigin](unsafe_from_address=coo)
    var dst = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=embedding)
    dst[] = host_spectral_initialize_whole(graph[], n_samples, n_components, seed, truncated_svd)


@always_inline
def seam_umap_spectral_report_host_at(coo: Int, report: Int, n_components: Int, seed: UInt64) raises:
    """`report[] = host_spectral_initialize_report(coo[], ...)`: the caller's CooGraph at `coo`, its
    SpectralInitReport at `report`."""
    var graph = MutPointer[CooGraph, MutUntrackedOrigin](unsafe_from_address=coo)
    var dst = MutPointer[SpectralInitReport, MutUntrackedOrigin](unsafe_from_address=report)
    dst[] = host_spectral_initialize_report(graph[], n_components, seed)
