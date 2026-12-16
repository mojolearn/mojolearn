# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`fast` only (lane fast-3-trees, 2026-12-02; fast default by reasoning, Andrew 2026-12-02, no A/B): the
MultiClass one-step device solve's Hessian inputs from ONE all-rows second-derivative launch and ONE partition
reduce (`MULTICLASS_HESSIAN_BATCH`'s layout 1), scattered into the row-by-row layout 0 that
`multiclass_one_step_kernel` reads.

Reached only from `PointwiseOracle.enqueue_multiclass_one_step_inputs` under
`comptime if FAST_MC_HESSIAN_BATCH` (gbdt/fast_pass_switches.mojo), so no identical build instantiates anything
here. Before (`fast` NVIDIA/AMD): one `launch_multilogit_second_der` + one `compute_partition_stats` + one stash
launch per class row, 3k launches for k classes per estimation call. Now: 3 launches whatever k is.

Values: the all-rows kernel computes every element as the row kernel does (multilogit.mojo); the reduce over
`tri` planes in one call folds each plane with its own partition sum, as the per-row reduce does, so only `fast`
fold order may move. Same Newton step, same stopping rule. NOT COMPILED (lane rule)."""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from gbdt.gpu_util.partitions_reduce import compute_partition_stats
from gbdt.targets.kernel.multilogit import launch_multilogit_second_der_all_rows


def mc_tri_to_rows_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    bin_count_in: Int32,
    tri_in: Int32,
):
    """dst[bin_count * r (r + 1) / 2 + leaf * (r + 1) + c] = src[leaf * tri + r (r + 1) / 2 + c], c <= r:
    the reduced lower triangle (layout 1, `d_multi_stats` after one reduce over `tri` planes) in the
    per-row stash layout 0 the row loop writes. One thread per (leaf, cell). A byte move: no value changes.
    `multiclass_one_step_kernel` reads this at an `n_leaves` stride; its one launch site is gated on
    `oracle.bin_count == n_leaves` (the stash stride invariant, doc_parallel_boosting.mojo)."""
    var tri = Int(tri_in)
    var bin_count = Int(bin_count_in)
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= bin_count * tri:
        return
    var leaf = e // tri
    var p = e - leaf * tri
    # the row of cell p: the largest r with r (r + 1) / 2 <= p (r < k, at most MC_ONE_STEP_MAX_CLASSES)
    var r = 0
    while ((r + 1) * (r + 2)) // 2 <= p:
        r += 1
    var c = p - (r * (r + 1)) // 2
    dst.unsafe_store(
        bin_count * ((r * (r + 1)) // 2) + leaf * (r + 1) + c, src.unsafe_load(e)
    )


def enqueue_mc_hessian_rows_from_tri(
    ctx: DeviceContext,
    tri: Int,
    hbs: Int,
    num_classes: Int,
    n_rows: Int,
    bin_count: Int,
    mut d_weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    mut d_cursor: DeviceBuffer[DType.float32],
    mut d_multi_der: DeviceBuffer[DType.float32],
    mut d_leaves: DeviceBuffer[DType.uint32],
    mut d_p_off: DeviceBuffer[DType.uint32],
    mut d_p_sz: DeviceBuffer[DType.uint32],
    mut d_multi_partials: DeviceBuffer[DType.float32],
    mut d_multi_stats: DeviceBuffer[DType.float32],
    sm_count: Int,
    mut d_hess: DeviceBuffer[DType.float32],
) raises -> Bool:
    """Enqueue the k Hessian rows of the one-step inputs in three launches and return True; return False
    (nothing enqueued) when the oracle's scratch holds only `hbs` planes (`tri == hbs`: the triangle budget of
    `_mc_hess_batch_takes` refused this width, or k == 1), and the caller's row loop serves.

    `tri` is the caller's `_oracle_tri_planes(...)`, the plane count its scratch (`d_multi_der`,
    `d_multi_partials`, `d_multi_stats`) was sized for, so the planes written are the planes allocated."""
    if tri == hbs or tri <= 0:
        return False
    launch_multilogit_second_der_all_rows(
        ctx, num_classes, n_rows,
        d_weights, has_weights,
        d_cursor, n_rows,
        d_multi_der, n_rows,
    )
    compute_partition_stats(
        ctx, bin_count, 0, tri, n_rows,
        d_leaves, d_p_off, d_p_sz,
        d_multi_der, d_multi_partials, d_multi_stats,
        sm_count=sm_count,
    )
    var n = bin_count * tri
    if n > 0:
        ctx.enqueue_function[mc_tri_to_rows_kernel](
            d_multi_stats.unsafe_ptr(),
            d_hess.unsafe_ptr(),
            Int32(bin_count),
            Int32(tri),
            grid_dim=((n + 255) // 256, 1, 1),
            block_dim=(256, 1, 1),
        )
    return True
