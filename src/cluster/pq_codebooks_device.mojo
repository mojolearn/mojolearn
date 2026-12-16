# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IVF-PQ SUBSPACE CODEBOOKS' K-MEANS, IN THE CLUSTER FAMILY (lane untangle3, 2026-12-09; untangle2-map-AUDIT.md
section I: x_ann/ivf_pq_device.mojo `_codebooks` called the cluster family's `kmeans_fit_rows` inside its loop over the
pq_dim subspaces). The subspace gather kernel and the loop over the subspaces (gather, k-means, synchronize, per
subspace) moved here with their statements unchanged; `_codebooks` keeps its preamble (the training sample's rows and
their upload) and asks for the whole loop ONCE PER PQ BUILD through cluster/seam_pq_codebooks.mojo (seam 601), so a
split build runs every subspace's gather and k-means in the cluster unit, where the k-means kernels and this gather
kernel are compiled and launched, on the caller's one context. Nothing is crossed per subspace.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from cluster.estimator import kmeans_fit_rows
from cluster.impl.kmeans_params import INIT_KMEANS_PLUS_PLUS, METRIC_L2_EXPANDED
from x_ann.ivf_pq_core import F32P, I32P
from x_ann.pq_launch_words import TPB, _tid, _dp, _grid
from x_ann.stage_timer import AnnStages


def pq_sub_gather_kernel(
    count: Int32, r: F32P, rows: I32P, use_rows: Int32, rot_dim: Int32, j: Int32, pq_len: Int32, dst: F32P,
):
    """cpu3-neighbors: subspace j's training sample, gathered on the device
    from the resident residuals: dst[i, t] = r[row(i), j pq_len + t] with
    row(i) = rows[i] (a sampled train set) or i (every row). A copy, so the
    words are the host gather's."""
    var e = _tid()
    if e < Int(count):
        var pl = Int(pq_len)
        var i = e // pl
        var t = e - i * pl
        var src = i
        if use_rows != Int32(0):
            src = Int(rows.unsafe_load(i))
        dst.unsafe_store(e, r.unsafe_load(src * Int(rot_dim) + Int(j) * pl + t))


def pq_codebooks_subspaces(
    ctx: DeviceContext, mut dr: DeviceBuffer[DType.float32], mut drows: DeviceBuffer[DType.int32], use_rows: Bool,
    rows: List[Int], n_train: Int, rot_dim: Int, pq_dim: Int, pq_len: Int, n_codes: Int, pq_iters: Int, seed: Int,
    cb_len: Int, mut codebooks: List[Float32], mut cbs: AnnStages,
) raises:
    """x_ann/ivf_pq_device.mojo `_codebooks`' subspace loop (statements unchanged): per subspace j the training sample
    gathered from the resident residuals `dr` (rows `drows` when `use_rows`), its k-means fit (`kmeans_fit_rows`, the
    centroids written straight into slot j of `codebooks`), a synchronize and the stage mark."""
    var dsub = ctx.enqueue_create_buffer[DType.float32](n_train * pq_len)
    var lab = List[UInt32](length=n_train, fill=UInt32(0))
    for j in range(pq_dim):
        ctx.enqueue_function[pq_sub_gather_kernel](
            Int32(n_train * pq_len), _dp(dr), _dp(drows), Int32(1 if use_rows else 0), Int32(rot_dim),
            Int32(j), Int32(pq_len), _dp(dsub),
            grid_dim=_grid(n_train * pq_len), block_dim=TPB,
        )
        cbs.host(String("gather.") + String(j))
        var cb_ptr = codebooks.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_offset(j * cb_len)
        _ = kmeans_fit_rows(
            ctx, dsub, cb_ptr, rows, pq_len, n_codes, cb_ptr,
            lab.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            pq_iters, Float64(1e-4), UInt64(seed), 1, INIT_KMEANS_PLUS_PLUS, METRIC_L2_EXPANDED, Float64(2.0),
            lazy_shift=True,  # KMEANS_LAZY_SHIFT (FAST on Apple default, 2026-10-04): IVF-PQ codebooks
        )
        ctx.synchronize()
        # lane fg-ivf: the subspace in the stage name (MOJOLEARN_ANN_STAGES=1;
        # MOJOLEARN_KMEANS_STAGES=1 adds cluster/'s `KM` lines inside the fit)
        cbs.host(String("kmeans_fit.") + String(j))
    _ = lab^
    _ = dsub^
