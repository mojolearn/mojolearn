# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""spectral/seam_umap_spectral.mojo IN A SPLIT BUILD (lane untangle3, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "spectral/seam_umap_spectral.mojo", for the front and every unit): the same names and
signatures, each one call of the spectral unit (capi/split/unit_spectral.mojo answers 602-605 with the direct calls; the cluster unit's until lane w981, 2026-12-28) with
the caller's context, device buffers, graph, seed and result storage BY ADDRESS (layouts: core/seam_ids_u3.mojo). The
unit's solve reads the caller's buffers through retained handles (`.copy()`: the same allocation, no data copy, as the
caller's own `coo.rows.copy()` did) while the caller still holds them, so no buffer lives longer or shorter than before.
Once per UMAP fit's spectral start. Imports no family or stack module."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_SPECTRAL
from core.seam_ids_u3 import (
    SEAM_UMAP_SPECTRAL_COO, SEAM_UMAP_SPECTRAL_COO_REPORT, SEAM_UMAP_SPECTRAL_WHOLE_HOST, SEAM_UMAP_SPECTRAL_REPORT_HOST,
)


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
    var embedding = List[Float32]()
    var seed_word = seed
    var addresses: List[Int] = [Int(Pointer(to=ctx)), Int(Pointer(to=rows)), Int(Pointer(to=cols)),
        Int(Pointer(to=vals)), Int(Pointer(to=seed_word)), Int(Pointer(to=embedding))]
    var ints: List[Int] = [n_samples, nnz, n_components, n_neighbors, Int(truncated_svd)]
    _ = split_unit_seam(SPLIT_UNIT_SPECTRAL, SEAM_UMAP_SPECTRAL_COO, addresses, ints^)
    # named again after the call: the unit read them through their addresses
    _ = ctx
    _ = rows^
    _ = cols^
    _ = vals^
    _ = seed_word
    return embedding^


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
    var seed_word = seed
    var addresses: List[Int] = [Int(Pointer(to=ctx)), Int(Pointer(to=rows)), Int(Pointer(to=cols)),
        Int(Pointer(to=vals)), Int(Pointer(to=seed_word)), report]
    var ints: List[Int] = [n_samples, nnz, n_components, n_neighbors]
    _ = split_unit_seam(SPLIT_UNIT_SPECTRAL, SEAM_UMAP_SPECTRAL_COO_REPORT, addresses, ints^)
    _ = ctx
    _ = rows^
    _ = cols^
    _ = vals^
    _ = seed_word


def seam_umap_spectral_whole_host_at(coo: Int, embedding: Int, n_samples: Int, n_components: Int, seed: UInt64,
                                     truncated_svd: Bool = False) raises:
    var seed_word = seed
    var addresses: List[Int] = [coo, embedding, Int(Pointer(to=seed_word))]
    var ints: List[Int] = [n_samples, n_components, Int(truncated_svd)]
    _ = split_unit_seam(SPLIT_UNIT_SPECTRAL, SEAM_UMAP_SPECTRAL_WHOLE_HOST, addresses, ints^)
    _ = seed_word


def seam_umap_spectral_report_host_at(coo: Int, report: Int, n_components: Int, seed: UInt64) raises:
    var seed_word = seed
    var addresses: List[Int] = [coo, report, Int(Pointer(to=seed_word))]
    var ints: List[Int] = [n_components]
    _ = split_unit_seam(SPLIT_UNIT_SPECTRAL, SEAM_UMAP_SPECTRAL_REPORT_HOST, addresses, ints^)
    _ = seed_word
