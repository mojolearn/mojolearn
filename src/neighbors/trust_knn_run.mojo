# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRUSTWORTHINESS METRIC'S EMBEDDED k-NN, on the neighbor stack's side (sub-lane split-stack-nbr, round 3,
2026-12-08). The statements are moved unchanged from metrics/impl/stats/detail/trustworthiness_score.mojo
(`_trust_embedded_knn_host` and the device-resident branch of `trustworthiness_rank_sum_dx`), so the whole search
(plan, upload, every tile, the sort, the retained device indices) stays on one side of the cut: the metric reaches it
through neighbors/seam_knn.mojo `seam_trust_embedded_knn`, once per trustworthiness call.

The one change: the metric's comptime switch `IDN_TRUST_DEV` (metrics/, a comptime of the numeric mode and the fast
set) arrives as the Bool `retain` its caller passes as that comptime value; the branch is taken once per call, never
in a loop. Same plan, same search, same indices: no bit moves.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.identity_trace import IdentityTrace
from neighbors.estimator import (
    knn_search_traced, _knn_search_traced_retaining, _knn_search_plan, _knn_search_on_device_index, DEFAULT_QUERY_TILE,
)
from neighbors.impl.multi_gpu import neighbors_device_plan
from neighbors.impl.detail.knn_brute_force import KNN_METHOD_AUTO, METRIC_FROM_IS_SQRT


def trust_embedded_knn(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut retained: List[DeviceBuffer[DType.uint32]],
    retain: Bool,
    emb_dev_addr: Int,
    emb_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    d: Int,
    k1: Int,
    dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
) raises:
    """The embedded k-NN of trustworthiness (k1 = n_neighbors + 1 neighbors of every embedded row among the n rows):
    over a device-resident X_embedded (`emb_dev_addr` not 0: n x d float32 at that device address on `ctx`, read in
    place, its queries the index rows copied on the device) the retaining form; over a host X_embedded (`emb_ptr`)
    the retaining form when `retain` (its sorted device indices appended to `retained`), else `knn_search_traced`.
    Distances and indices land at `dist_ptr` / `idx_ptr` (n x k1)."""
    if emb_dev_addr != 0:
        # a device-resident X_embedded: no host word, no upload
        var dplan = neighbors_device_plan()
        var plan = _knn_search_plan(
            dplan, emb_ptr, n, emb_ptr, n, d, k1, True, DEFAULT_QUERY_TILE, KNN_METHOD_AUTO,
            METRIC_FROM_IS_SQRT, Float32(2.0), queries_on_device=True,
        )
        var index = DeviceBuffer[DType.float32](
            ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=emb_dev_addr), n * d, owning=False
        )
        _ = _knn_search_on_device_index(
            ctx, trace, retained, True, index, n, emb_ptr, n, d, k1, dist_ptr, idx_ptr,
            True, plan[2], KNN_METHOD_AUTO, plan[0], Float32(2.0), plan[1], plan[3], dplan,
            self_queries=True,
        )
        _ = index^  # not owning: the slot stays with its store
    elif retain:
        _ = _knn_search_traced_retaining(
            ctx, trace, retained, True, emb_ptr, n, emb_ptr, n, d, k1, dist_ptr, idx_ptr, True,
        )
    else:
        _ = knn_search_traced(ctx, trace, emb_ptr, n, emb_ptr, n, d, k1, dist_ptr, idx_ptr, True)
