# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IVF-PQ SUBSPACE CODEBOOKS, HANDED OUT (lane untangle3, 2026-12-09; untangle2-map-AUDIT.md section I). The nbr
stack's IVF-PQ device build (x_ann/ivf_pq_device.mojo `_codebooks`) trains one k-means codebook per subspace; the loop
over the subspaces (the gather kernel, the k-means fit, a synchronize) is cluster/pq_codebooks_device.mojo
`pq_codebooks_subspaces`, reached here ONCE PER PQ BUILD with the caller's values by address.

In the single library the function here is that call, inlined (@always_inline: the caller's own values read back
through their addresses, the same loop with the same arguments; nothing allocated or copied). A split build stages
capi/split/front/cluster/seam_pq_codebooks.mojo over this file: the same name, one call of the cluster unit
(capi/split/unit_cluster.mojo answers SEAM_PQ_CODEBOOKS in a GPU build) with the caller's DeviceContext, its device
buffers, the row list, the codebooks and the stage timer by address, so the nbr unit compiles neither the k-means
kernels nor the gather kernel: they are compiled in, and launched by, the cluster unit on the caller's one context.

COST (Care): once per IVF-PQ build. The per-subspace loop, every k-means iteration and every row stay inside the callee;
nothing is crossed per subspace. Ids: core/seam_ids_u3.mojo.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.seam_ids_u3 import SEAM_PQ_CODEBOOKS
from x_ann.stage_timer import AnnStages
from cluster.pq_codebooks_device import pq_codebooks_subspaces


@always_inline
def seam_pq_codebooks_at(ctx: Int, dr: Int, drows: Int, rows: Int, codebooks: Int, cbs: Int, use_rows: Int,
                         n_train: Int, rot_dim: Int, pq_dim: Int, pq_len: Int, n_codes: Int, pq_iters: Int, seed: Int,
                         cb_len: Int) raises:
    """cluster/pq_codebooks_device.mojo `pq_codebooks_subspaces` on the caller's values: `ctx` a DeviceContext, `dr`
    the float32 residuals, `drows` the int32 sample rows (DeviceBuffers), `rows` a List[Int], `codebooks` a
    List[Float32], `cbs` an AnnStages; `use_rows` 1 or 0."""
    var ctx_at = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ctx)
    var dr_at = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin](unsafe_from_address=dr)
    var drows_at = MutPointer[DeviceBuffer[DType.int32], MutUntrackedOrigin](unsafe_from_address=drows)
    var rows_at = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=rows)
    var codebooks_at = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=codebooks)
    var cbs_at = MutPointer[AnnStages, MutUntrackedOrigin](unsafe_from_address=cbs)
    pq_codebooks_subspaces(ctx_at[], dr_at[], drows_at[], use_rows != 0, rows_at[], n_train, rot_dim, pq_dim, pq_len,
                           n_codes, pq_iters, seed, cb_len, codebooks_at[], cbs_at[])
