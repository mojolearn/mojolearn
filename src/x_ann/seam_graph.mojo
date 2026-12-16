# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FAMILIES' WHOLE APPROXIMATE k-NN GRAPH BUILDS (sub-lane split-stack-nbr, round 3, 2026-12-08): the IVF k-NN
graph of every row in one call (x_ann/cagra_fast_knn.mojo `ivf_graph_enqueue` on the device, x_ann/host/
knn_graph_host.mojo `ivf_graph_host` on the CPU), as UMAP's approximate graph asks for it (umap/ivf_neighbors.mojo,
umap/host/umap_oracle.mojo).

In the single library each function here is the direct call, inlined (@always_inline: no call added). A split build
stages capi/split/front/x_ann/seam_graph.mojo over this file: the same names, each build made through the nbr stack
unit (capi/split/unit_nbr.mojo answers with the direct call), so the decomposition unit compiles no IVF graph build.

COST (Care): one seam call per WHOLE graph build (the k-means, every probe pool, every row's k nearest): once per
fit. The buffers cross by address, read and written in place.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from x_ann.cagra_fast_knn import ivf_graph_enqueue
from x_ann.host.knn_graph_host import ivf_graph_host


@always_inline
def seam_ivf_graph_enqueue(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], n: Int, d: Int, k: Int, nlist: Int, n_probes: Int,
    seed_off: Int, mut dnd: DeviceBuffer[DType.float32], mut dni: DeviceBuffer[DType.int32],
) raises -> Bool:
    """x_ann/cagra_fast_knn.mojo `ivf_graph_enqueue`."""
    return ivf_graph_enqueue(ctx, dx, n, d, k, nlist, n_probes, seed_off, dnd, dni)


@always_inline
def seam_ivf_graph_host(
    x: MutPointer[Float32, MutAnyOrigin], n: Int, d: Int, k: Int, nlist: Int, n_probes: Int, seed_off: Int,
    nn_d: MutPointer[Float32, MutAnyOrigin], nn_i: MutPointer[Int32, MutAnyOrigin],
) raises -> Bool:
    """x_ann/host/knn_graph_host.mojo `ivf_graph_host`."""
    return ivf_graph_host(x, n, d, k, nlist, n_probes, seed_off, nn_d, nn_i)
