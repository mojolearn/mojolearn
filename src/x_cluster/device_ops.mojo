# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER LANE'S DEVICE COLUMN (lane/algos-cluster): `ClusterOps` on a
GPU. Each primitive is one kernel whose thread `t` calls the `x_cluster/
bodies.mojo` body for index `t`; nothing is folded across threads, so no
launch shape can move a bit. Only the GPU binding imports this file."""
from core.classical_fast_nvamd import CF_IDN_AP_R_TOP2, CF_IDN_AP_DEVICE_CONV, CF_IDN_BGMM_MOMENTS_POOL
from std.sys.compile import is_defined
from core.classical_identical_controls.stats_controls import C53_BGMM_STATS
from mixture.checks.mstep import center_pair_kernel
from x_cluster.em_loop_chunk import em_loop_check_every
from x_cluster.spectral_df64_device import cluster_qr_df64_device, discretize_df64_device
# TOMBSTONE: MOJOLEARN_XCLUSTER_ROW_ASSIGN (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-05-base); code recoverable at 456dbd4bca.
# Restore: git apply experiments/removed/MOJOLEARN_XCLUSTER_ROW_ASSIGN.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.time import perf_counter_ns
from std.memory import bitcast, stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.kernel_matrix import COLUMN_APPLE, TARGET_COLUMN, lib_smem_page_fits_for
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_div, identical_mul, identical_sqrt
from neighbors.impl.distance.detail.distance_cells import l2_unexp_core  # lane w530-t3: the one distance body

from cluster.plus_plus_cells import sqdist_cell  # lane w520-s3a: the cluster leaf (was x_cluster/bodies.mojo)
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows  # lane w530-t4: the body, not the deleted wrapper
from x_cluster.kpp_device import (
    sqdist_enqueue, gather_rows_enqueue, ff_fold_enqueue, kpp_pot0_enqueue, kpp_draw_search_enqueue, kpp_choose_enqueue,
    KppWork,
)
from x_cluster.bodies import (
    FPtr,
    IPtr,
    cov_cell,
    chain_add,
    cov_final,
    cov_term,
    argmax_row,
    exp_cell,
    mean_final,
    nk_final,
    xk_term,
    gauss_q_cell,
    nk_cell,
    IDN_BGMM_NK_LEVELS,
    splitmix_at,
    pdist_cell,
    METRIC_EUCLIDEAN, METRIC_MANHATTAN, METRIC_CHEBYSHEV, METRIC_MINKOWSKI, METRIC_COSINE,
    METRIC_PAIR, METRIC_PAIR_END, metric_pair_served,
    nearest_mask_row,
    resp_row,
    xk_cell,
    ap_availability_col,
    ap_exemplar_cell,
    ap_noise_cell,
    ap_r_update,
    meanshift_seed,
    nearest_row,
    SplitMix64,
    sqrt_cell,
    sqrt_within_cell,
    core_tie_cell,
    flush_cell,
    tree_descend,
    lance_williams,
    link_squared,
    agglo_distance_ok,
    agglo_distance_square,
    AGGLO_DISTANCE_TEXT,
    AGGLO_SQUARE_TEXT,
    LINK_COMPLETE,
    LINK_AVERAGE,
    LINK_SINGLE,
    LINK_WEIGHTED,
    LINK_CENTROID,
    LINK_MEDIAN,
    LINK_WARD,
)
from cluster.estimator import kmeans_fit, kmeans_fit_rows, kmeans_fit_rows_resident, kmeans_fit_device, spread_enqueue
from x_cluster.harmony_kernels import (
    hm_codes_kernel, hm_rownorm_kernel, hm_count_part_kernel, hm_count_fold_kernel, hm_scale_kernel,
    hm_eo_part_kernel, hm_eo_fold_kernel, hm_block_eo_fold_kernel, hm_block_r_kernel, hm_objective_kernel,
    hm_ridge_a_part_kernel, hm_ridge_a_fold_kernel,
    hm_ridge_rhs_part_kernel, hm_ridge_rhs_fold_kernel, hm_chol_kernel, hm_solve_kernel, hm_correct_kernel,
    hm_reference_kernel, hm_ridge_a_part_ref_kernel, hm_ridge_rhs_part_ref_kernel,
)
from x_cluster.harmony_bodies import hm_parts
from x_cluster.vq_kernels import vq_mean_kernel, vq_square_part_kernel, vq_spread_kernel  # lane w780
# FlowSOM (lane flowsom-1, 2026-11-29): its kernels, launched only by the DeviceOps.fs_* methods
from x_cluster.flowsom_kernels import (
    FS_TPB, fs_scale_kernel, fs_grid_kernel, fs_online_kernel, fs_assign_kernel, fs_sums_part_kernel, fs_fold_kernel,
    fs_batch_kernel, fs_colsum_part_kernel, fs_cov_part_kernel, fs_scaled_fold_kernel, fs_pca_kernel, fs_mst_kernel,
    fs_depth_kernel, fs_hops_kernel, fs_cc_sample_kernel, fs_cc_dist_kernel, fs_cc_merge_kernel,
    fs_cc_consensus_kernel, fs_gather_kernel, fs_spread_kernel, FS_SPREAD_PER,
)
from x_cluster.flowsom_bodies import fs_sums_chunks

#: the online SOM's steps per launch (x_cluster/flowsom_kernels.mojo `fs_online_kernel`): a bound on one launch's
#: time (a size rule, not a data rule); the stream runs the launches in order
comptime FS_ONLINE_STEPS = 65536
from cluster.impl.kmeans_params import METRIC_L2_EXPANDED
from gemm.checks.gemm_identical import identical_gemm_into, identical_gemm_workspace_max_floats
from gemm.contract import OP_TN
from gemm.launch_slices import launch_slice_cells, SLICE_STEPS_INTEGER
from mixture.checks.mstep import (
    center_scale_kernel,
    cov_finish_kernel,
    means_divide_kernel,
    nk_finish_kernel,
    nk_level1_kernel,
    nk_level_kernel,
)
from mixture.nk_order import GMM_NK_CHUNK, gmm_nk_levels_floats
from x_cluster.ops import ClusterOps
from core.sort_key_words import order_key_zeros_one
from x_cluster.post_bodies import single_walk_cell # lane w702a: one step of the single-linkage walk, both columns
from x_cluster.optics_xi_device import optics_xi_device
# x_cluster/meanshift_fast.mojo and x_cluster/minibatch_fast.mojo are fast-only: only their gates are read here;
# `meanshift_fast_grid` and `minibatch_fast_steps` are imported inside the gates' branches (DeviceOps.meanshift,
# DeviceOps.minibatch_fast)
from x_cluster.meanshift_fast_gate import MEANSHIFT_FAST_GRID
from x_cluster.meanshift_idn import meanshift_idn_grid
from x_cluster.bodies import IDN_MEANSHIFT_GRID
from x_cluster.minibatch_fast_gate import MINIBATCH_FAST_DEV
from x_cluster.device_tree import (
    agc_edges_mode_kernel,
    count_ge_kernel,
    tree_leaf_kernel,
    tree_parent_init_kernel,
    tree_parent_kernel,
    tree_root_flag_kernel,
    tree_root_rank_kernel,
    tree_scatter_kernel,
    tree_walk_kernel,
    merge_fall_kernel,
    merge_rank_kernel,
    merge_label_kernel,
    merge_row_kernel,
    tree_order_kernel,
    tree_cophenet_kernel,
    tree_tour_kernel,
    tree_flat_key_kernel,
    tree_flat_label_kernel,
    tree_change_kernel,
    tree_leader_key_kernel,
    tree_leader_kernel,
    tree_cut_key_kernel,
    tree_cut_label_kernel,
    olo_depth_kernel,
    olo_place_kernel,
    olo_before_kernel,
    olo_reach_kernel,
    olo_cost_kernel,
    olo_end_kernel,
    olo_trace_kernel,
)
from x_cluster.tree_bodies import OLO_LOW, TREE_WALK_SIZE, TREE_WALK_MAX, TREE_WALK_STATS
from x_cluster.device_post import (
    IDN_OPTICS_FUSED_STEP,
    optics_fused_kernel,
    PTPB,
    RTPB,
    SCAN_PER,
    UPtr,
    agc_comp_kernel,
    agc_edges_kernel,
    agc_join_kernel,
    agc_members_kernel,
    agc_prop_kernel,
    agc_root_kernel,
    agc_rowbest_kernel,
    agc_start_kernel,
    ap_acc_kernel,
    ap_best_kernel,
    ap_c_kernel,
    ap_conv_kernel,
    ap_equal_kernel,
    ap_exsc_kernel,
    ap_inv_kernel,
    ap_isc_kernel,
    ap_label_kernel,
    bin_count_kernel,
    bin_key_kernel,
    bin_scatter_kernel,
    compact_rows_kernel,
    center_cols_kernel,
    count_neg_kernel,
    ff_chunk_kernel,
    ff_col_mean_kernel,
    ff_cols_chunk_kernel,
    fill_i_kernel,
    first_equal_kernel,
    lowest_part_kernel,
    max_part_kernel,
    ms_last_kernel,
    ms_mark_kernel,
    ms_noise_kernel,
    ms_rank_kernel,
    negate_kernel,
    nonneg_kernel,
    onehot_kernel,
    optics_flag_kernel,
    optics_init_kernel,
    optics_label_kernel,
    optics_part_kernel,
    optics_step_kernel,
    pgrid,
    rand_resp_kernel,
    scan_out_kernel,
    scan_part_kernel,
    set_diag_kernel,
    sign_side_kernel,
)
from cluster.plus_plus_cells import FM_FF, FM_MIN, FM_PROD, FM_SQDIFF, FM_VAL, FM_WMIN, FOLD_CHUNK, ff_of_f64
from x_cluster.bgmm_kernels import bgmm_launch
from max.gpu import WARP_SIZE
from max.gpu.primitives.warp import shuffle_idx
from x_cluster.minibatch_cells import mb_center_wsum, mb_center_word, mb_row_term, mb_row_weight, mb_wdraw_cell
from x_cluster.minibatch_cells import MB_CUM_RUN, mb_cum_base_cell, mb_cum_run_cell, mb_cum_runs
from checks.kernel_matrix import TARGET_COLUMN, lib_smem_page_fits_for
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.shared_slot import shared_slot_published, shared_slot_publish, SHARED_SLOT_PUBLISHED
from core.fold_x_device import fold_x_fill, fold_x_store_into
from core.device_lent import lent_words
from core.hostptr import read_f32, read_i32
from core.neural_context import process_ctx
from core.science_ctx_slots import CLUSTER_FN_CTX_SLOT
from core.session_queue import on_session_queue

comptime TPB = 128


from core.launch_words import launch_tid as _tid


#: x_cluster phase timer: `-D MOJOLEARN_XC_PHASES` builds print the phase
#: walls; default builds compile them out. Before (lane
#: envgate-classical-deviceplan): a getenv per fit / context.
comptime XC_PHASES_ON = is_defined["MOJOLEARN_XC_PHASES"]()


def _nearest_kernel(a: FPtr, na: Int32, b: FPtr, nb: Int32, d: Int32, labels: IPtr, dist: FPtr):
    var t = _tid()
    if t < Int(na):
        nearest_row(a, b, Int(nb), Int(d), labels, dist, t)


def _sqrt_kernel(x: FPtr, n: Int32):
    var t = _tid()
    if t < Int(n):
        sqrt_cell(x, t)


def _sqrt_within_kernel(x: FPtr, n: Int32, bound2: Float32):
    var t = _tid()
    if t < Int(n):
        sqrt_within_cell(x, bound2, t)


def _core_ties_kernel(dist: FPtr, n: Int32, k: Int32, max_eps: Float32, core: FPtr):
    var t = _tid()
    if t < Int(n):
        core_tie_cell(dist, Int(n), Int(k), max_eps, core, t)


def _flush_kernel(x: FPtr, n: Int32):
    var t = _tid()
    if t < Int(n):
        flush_cell(x, t)


comptime KTH_TPB = 256


# DEVIATION 5120 (the device order statistic by a four-pass radix select on
# the float bits, one block per row). Row 200; kth_check (5120 arm).
def _kth_kernel(m: FPtr, n_rows: Int32, n_cols: Int32, k: Int32, dst: FPtr):
    """The k-th smallest of row `block_idx.x` (HostOps.kth's exact select), the SAME value by a
    different exact route: the k-th smallest masked bit pattern found one
    byte at a time, most significant first (256-bin shared histograms of
    integer counts: every interleaving of the atomics gives the same counts,
    so no launch shape can move a bit). The bisection answers the smallest
    `v` in [0, +inf] with `count(bits <= v) >= k`, which is the k-th
    smallest pattern clamped to +inf (a NaN pattern, or `k` past the row,
    reads +inf; `k <= 0` reads +0). The old one-thread-per-row walk made 31
    passes over the row on ONE thread, the single-row median of
    AffinityPropagation 31 serial passes over n^2 values."""
    var row = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nc = Int(n_cols)
    var hist = stack_allocation[256, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var state = stack_allocation[3, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    if tid == 0:
        state[unsafe_offset=0] = Int32(0)  # the prefix found so far (bits above `shift`)
        state[unsafe_offset=1] = Int32(k)  # the rank still wanted inside that prefix
        state[unsafe_offset=2] = Int32(0)  # 1: the row holds fewer than k values
    barrier()
    for step in range(4):
        var shift = 24 - 8 * step
        for b in range(tid, 256, KTH_TPB):
            hist[unsafe_offset=b] = Int32(0)
        barrier()
        var prefix = UInt32(state[unsafe_offset=0])
        for j in range(tid, nc, KTH_TPB):
            var bits = bitcast[DType.uint32](m[unsafe_offset=row * nc + j]) & UInt32(0x7FFFFFFF)
            var above = UInt32(0) if step == 0 else (bits >> UInt32(shift + 8)) << UInt32(shift + 8)
            if above == prefix:
                _ = Atomic.fetch_add(hist.unsafe_offset(Int((bits >> UInt32(shift)) & UInt32(0xFF))), Int32(1))
        barrier()
        if tid == 0:
            var rem = Int(state[unsafe_offset=1])
            var acc = 0
            var chosen = -1
            for b in range(256):
                var c = Int(hist[unsafe_offset=b])
                if acc + c >= rem:
                    chosen = b
                    break
                acc += c
            if chosen < 0:
                state[unsafe_offset=2] = Int32(1)
                chosen = 255
            state[unsafe_offset=0] = Int32(prefix | (UInt32(chosen) << UInt32(shift)))
            state[unsafe_offset=1] = Int32(rem - acc)
        barrier()
    if tid == 0:
        var r = UInt32(state[unsafe_offset=0])
        if state[unsafe_offset=2] != Int32(0) or r > UInt32(0x7F800000):
            r = UInt32(0x7F800000)
        dst[unsafe_offset=row] = bitcast[DType.float32](r)


def _meanshift_kernel(
    x: FPtr, n: Int32, d: Int32, bw2: Float32, stop: Float32, max_iter: Int32,
    centers: FPtr, ns: Int32, scratch: FPtr, intensity: IPtr, iters: IPtr,
):
    var t = _tid()
    if t < Int(ns):
        meanshift_seed(x, Int(n), Int(d), bw2, stop, Int(max_iter), centers, scratch, intensity, iters, t)


# lane/neural-pass111 (2026-10-02): one BLOCK per seed, IDENTICAL bits.
# `_meanshift_kernel` walks all n rows of every shift on one thread per
# seed: istella 10K x 220 with bin seeding is 18 seeds, so 18 threads ran
# the whole fit (M4: 10.1 s of the 10.9 s fit; sklearn 1.7 s). Here a
# block takes a seed: per tile of MST_T rows every thread tests its rows
# against the bandwidth (`sqeuclidean_rows`' chain on the center, which lives
# in threadgroup memory), then thread f folds feature f over the tile's
# rows within the bandwidth, ascending, as `meanshift_seed` does; thread 0
# runs the quotients, the shift and the stop test in feature order. Every
# word is `meanshift_seed`'s. d > MST_MAX_D (or a page that does not fit)
# runs `_meanshift_kernel`; `-D MOJOLEARN_MEANSHIFT_TEAM_OFF` restores it
# (before lane envgate-classical-deviceplan: the run-time
# `MOJOLEARN_MEANSHIFT_TEAM=0`, a getenv per fit). Identical builds never
# compile the team kernel (K6 below), so this arm exists only in Apple fast
# builds (paused programme: kept, not timed; docs/apple-fast/EXPERIMENTS.md).
comptime MST_TPB = 256
comptime MST_T = 1024
comptime MST_MAX_D = 1024
comptime MST_U = 16
comptime MST_BYTES = (2 * MST_MAX_D + MST_T + MST_TPB + 4) * 4
# K6: under IDN_MEANSHIFT_GRID the team kernel's one-chain fold is not the
# blocked fold of `meanshift_seed`, so it never runs.
comptime MEANSHIFT_TEAM = lib_smem_page_fits_for[TARGET_COLUMN, MST_BYTES]() and not IDN_MEANSHIFT_GRID and not is_defined["MOJOLEARN_MEANSHIFT_TEAM_OFF"]()


def _meanshift_team_kernel(
    x: FPtr, n: Int32, d: Int32, bw2: Float32, stop: Float32, max_iter: Int32,
    centers: FPtr, intensity: IPtr, iters: IPtr,
):
    var s = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var N = Int(n)
    var D = Int(d)
    var cen = stack_allocation[MST_MAX_D, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sums = stack_allocation[MST_MAX_D, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var flag = stack_allocation[MST_T, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var cnts = stack_allocation[MST_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var state = stack_allocation[4, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    for f in range(tid, D, MST_TPB):
        cen[unsafe_offset=f] = centers[unsafe_offset=s * D + f]
    if tid == 0:
        state[unsafe_offset=0] = Int32(0)  # 1: the seed is done
        state[unsafe_offset=1] = Int32(0)  # completed shifts
        state[unsafe_offset=2] = Int32(0)  # rows within the bandwidth at the last shift
    barrier()
    while True:
        for f in range(tid, D, MST_TPB):
            sums[unsafe_offset=f] = Float32(0)
        var mine = 0
        var t0 = 0
        while t0 < N:
            var cnt = min(MST_T, N - t0)
            barrier()
            for r in range(tid, cnt, MST_TPB):
                var p = t0 + r
                var acc = Float32(0)
                for f in range(D):
                    acc = l2_unexp_core(acc, ftz(cen[unsafe_offset=f]), ftz(x[unsafe_offset=p * D + f]))  # the one body's step
                var w = acc <= bw2
                flag[unsafe_offset=r] = Int32(1) if w else Int32(0)
                if w:
                    mine += 1
            barrier()
            for f in range(tid, D, MST_TPB):
                var a = sums[unsafe_offset=f]
                var r = 0
                while r + MST_U <= cnt:
                    var bv = SIMD[DType.float32, MST_U]()
                    var bf = SIMD[DType.int32, MST_U]()
                    comptime for u in range(MST_U):
                        bf[u] = flag[unsafe_offset=r + u]
                        bv[u] = x[unsafe_offset=(t0 + r + u) * D + f]
                    comptime for u in range(MST_U):
                        if bf[u] != Int32(0):
                            a = ftz(a + ftz(bv[u]))
                    r += MST_U
                while r < cnt:
                    if flag[unsafe_offset=r] != Int32(0):
                        a = ftz(a + ftz(x[unsafe_offset=(t0 + r) * D + f]))
                    r += 1
                sums[unsafe_offset=f] = a
            t0 += cnt
        cnts[unsafe_offset=tid] = Int32(mine)
        barrier()
        if tid == 0:
            var within = 0
            for u in range(MST_TPB):
                within += Int(cnts[unsafe_offset=u])
            state[unsafe_offset=2] = Int32(within)
            if within == 0:
                state[unsafe_offset=0] = Int32(1)
            else:
                var shift2 = Float32(0)
                var c = Float32(within)
                for f in range(D):
                    var m = ftz(identical_div(sums[unsafe_offset=f], c))
                    shift2 = l2_unexp_core(shift2, m, ftz(cen[unsafe_offset=f]))  # the one body's step
                    cen[unsafe_offset=f] = m
                if identical_sqrt(shift2) <= stop or Int(state[unsafe_offset=1]) == Int(max_iter):
                    state[unsafe_offset=0] = Int32(1)
                else:
                    state[unsafe_offset=1] = state[unsafe_offset=1] + Int32(1)
        barrier()
        if state[unsafe_offset=0] != Int32(0):
            break
    for f in range(tid, D, MST_TPB):
        centers[unsafe_offset=s * D + f] = cen[unsafe_offset=f]
    if tid == 0:
        intensity[unsafe_offset=s] = state[unsafe_offset=2]
        iters[unsafe_offset=s] = state[unsafe_offset=1]


# TOMBSTONE: MOJOLEARN_MEANSHIFT_BLOCK (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 7807488033.
# Restore: git apply experiments/removed/MOJOLEARN_MEANSHIFT_BLOCK.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_MEANSHIFT_BLOCK: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch


comptime AP_TPB = 256


@always_inline
def _ap_key(v: Float32, k: Int) -> UInt64:
    """An integer whose order is `ap_responsibility_row`'s pick: the float's
    order in the high word (-0.0 folded onto +0.0, which `>` treats as
    equal), the LOWER index winning in the low word. The row's max and its
    lowest index come from one integer max, never a float compare."""
    return (UInt64(order_key_zeros_one(v)) << 32) | UInt64(UInt32(0xFFFFFFFF) - UInt32(k))


@always_inline
def _ap_key_index(key: UInt64) -> Int:
    return Int(UInt32(0xFFFFFFFF) - UInt32(key & UInt64(0xFFFFFFFF)))


@always_inline
def _ap_r_body(s: FPtr, a: FPtr, r: FPtr, n: Int32, damping: Float32):
    """`ap_responsibility_row` for row `block_idx.x` on one block: the max
    of `ftz(A + S)` with its lowest index, then the second max over the
    other columns with ITS lowest index (each an integer max of `_ap_key`,
    so exactly the row loop's picks, whatever the block's fold shape), then
    every cell's `ap_r_update`. Coalesced reads where the row-per-thread
    kernel strode by `n`."""
    var i = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var N = Int(n)
    var red = stack_allocation[AP_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    var mine = UInt64(0)
    for k in range(tid, N, AP_TPB):
        mine = max(mine, _ap_key(ftz(a[unsafe_offset=i * N + k] + s[unsafe_offset=i * N + k]), k))
    red[unsafe_offset=tid] = mine
    barrier()
    var off = AP_TPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = max(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        barrier()
        off //= 2
    var arg = _ap_key_index(red[unsafe_offset=0])
    barrier()
    var mine2 = UInt64(0)
    for k in range(tid, N, AP_TPB):
        if k != arg:
            mine2 = max(mine2, _ap_key(ftz(a[unsafe_offset=i * N + k] + s[unsafe_offset=i * N + k]), k))
    red[unsafe_offset=tid] = mine2
    barrier()
    off = AP_TPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = max(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        barrier()
        off //= 2
    var top2 = red[unsafe_offset=0]
    var first = ftz(a[unsafe_offset=i * N + arg] + s[unsafe_offset=i * N + arg])
    var second = Float32(-3.4028234663852886e38)
    if N > 1:
        var a2 = _ap_key_index(top2)
        second = ftz(a[unsafe_offset=i * N + a2] + s[unsafe_offset=i * N + a2])
    var one_minus = ftz(Float32(1) - damping)
    for k in range(tid, N, AP_TPB):
        ap_r_update(s, r, N, damping, one_minus, i, k, first, second, arg)


def _ap_r_kernel(s: FPtr, a: FPtr, r: FPtr, n: Int32, damping: Float32):
    _ap_r_body(s, a, r, n, damping)


# Lane cluster-apple3: `_ap_r_kernel`
# with the row's max and second max taken in ONE walk of the row. The keys
# are distinct integers (the column is their low word), so the two largest
# of a row are the same two whatever the fold's shape: the same picks, the
# same R, one read of A + S less per iteration.
# fam-cluster (2026-10-04): IDENTICAL takes it by default. Integer keys, the
# same two largest, so `first`, `second` and `arg` are `_ap_r_kernel`'s and
# R is the same words.
# TOMBSTONE: MOJOLEARN_IDN_AP_R_TOP2_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at ee14292c4b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_AP_R_TOP2_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_AP_R_TOP2` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_AP_R_TOP2 = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_AP_R_TOP2
# TOMBSTONE: MOJOLEARN_AP_EXACT (SUPERSEDED) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 854fde92db.
# Restore: git apply experiments/removed/MOJOLEARN_AP_EXACT.patch; record in docs/TOMBSTONES.md.
# (its FAST opt-in arm of AP_R_TOP2; FAST keeps the two walks)
comptime AP_R_TOP2 = IDN_AP_R_TOP2


@always_inline
def _ap_r_top2_body(s: FPtr, a: FPtr, r: FPtr, n: Int32, damping: Float32):
    var i = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var N = Int(n)
    var red1 = stack_allocation[AP_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    var red2 = stack_allocation[AP_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    var m1 = UInt64(0)
    var m2 = UInt64(0)
    for k in range(tid, N, AP_TPB):
        var key = _ap_key(ftz(a[unsafe_offset=i * N + k] + s[unsafe_offset=i * N + k]), k)
        if key > m1:
            m2 = m1
            m1 = key
        elif key > m2:
            m2 = key
    red1[unsafe_offset=tid] = m1
    red2[unsafe_offset=tid] = m2
    barrier()
    var off = AP_TPB // 2
    while off > 0:
        if tid < off:
            var a1 = red1[unsafe_offset=tid]
            var a2 = red2[unsafe_offset=tid]
            var b1 = red1[unsafe_offset=tid + off]
            var b2 = red2[unsafe_offset=tid + off]
            red1[unsafe_offset=tid] = max(a1, b1)
            red2[unsafe_offset=tid] = max(min(a1, b1), max(a2, b2))
        barrier()
        off //= 2
    var arg = _ap_key_index(red1[unsafe_offset=0])
    var top2 = red2[unsafe_offset=0]
    var first = ftz(a[unsafe_offset=i * N + arg] + s[unsafe_offset=i * N + arg])
    var second = Float32(-3.4028234663852886e38)
    if N > 1:
        var a2i = _ap_key_index(top2)
        second = ftz(a[unsafe_offset=i * N + a2i] + s[unsafe_offset=i * N + a2i])
    var one_minus = ftz(Float32(1) - damping)
    for k in range(tid, N, AP_TPB):
        ap_r_update(s, r, N, damping, one_minus, i, k, first, second, arg)


def _ap_r_top2_kernel(s: FPtr, a: FPtr, r: FPtr, n: Int32, damping: Float32):
    _ap_r_top2_body(s, a, r, n, damping)


# fam2-cluster (2026-10-04), IDENTICAL, default ON: THE CONVERGENCE WINDOW
# DECIDED ON THE DEVICE. `affinity_fit` read one flag per iteration
# (`ap_conv`: a fresh 2-int slot, a launch, a copy and a drain each time).
# `DeviceOps.ap_loop` enqueues AP_CONV_CHUNK iterations at a time and reads
# the state once per chunk; every kernel of an iteration starts by reading
# st[0] (done) and returns when it is set, so the iterations enqueued past
# convergence write nothing: A, R and e are the words the per-iteration loop
# left at its break and st[1] is the iteration it broke at (`n_iter_` the
# same). The exemplar flags and the window share one launch (three launches
# and one 1-thread decision per iteration for four launches, a memset and a
# drain). The chunk is 8 iterations.
# TOMBSTONE: MOJOLEARN_IDN_AP_DEVICE_CONV_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 5955a4cfd7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_AP_DEVICE_CONV_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_AP_DEVICE_CONV` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_AP_DEVICE_CONV = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_AP_DEVICE_CONV
# TOMBSTONE: MOJOLEARN_IDN_AP_CONV_CHUNK4 (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 923cd01f55.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_AP_CONV_CHUNK4.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_AP_CONV_CHUNK16 (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at cd7a7a0890.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_AP_CONV_CHUNK16.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_AP_CONV_CHUNK32 (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 5ef4295634.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_AP_CONV_CHUNK32.patch; record in docs/TOMBSTONES.md.
comptime AP_CONV_CHUNK = 8


def _ap_r_gated_kernel(s: FPtr, a: FPtr, r: FPtr, n: Int32, damping: Float32, st: IPtr):
    """`ap_r`'s kernel behind the done flag st[0] (uniform over the grid:
    only `_ap_decide_kernel`, a launch of its own, writes it)."""
    if st[unsafe_offset=0] != 0:
        return
    comptime if AP_R_TOP2:
        _ap_r_top2_body(s, a, r, n, damping)
    else:
        _ap_r_body(s, a, r, n, damping)


def _ap_a_gated_kernel(r: FPtr, a: FPtr, n: Int32, damping: Float32, st: IPtr):
    if st[unsafe_offset=0] != 0:
        return
    var t = _tid()
    if t < Int(n):
        ap_availability_col(r, a, Int(n), damping, t)


def _ap_e_conv_gated_kernel(a: FPtr, r: FPtr, n: Int32, e: IPtr, ring: IPtr, ci: Int32, it: Int32, st: IPtr):
    """`_ap_e_kernel` then `ap_conv_kernel` for row t (the row's own flag
    and window only). st[2] = 1 when some e is set, st[3] = 1 when a window
    is mixed (every writer stores the same 1)."""
    if st[unsafe_offset=0] != 0:
        return
    var t = _tid()
    if t < Int(n):
        ap_exemplar_cell(a, r, Int(n), e, t)
        var C = Int(ci)
        var ev = e[unsafe_offset=t]
        ring[unsafe_offset=t * C + Int(it) % C] = ev
        if ev != 0:
            st[unsafe_offset=2] = 1
        if Int(it) >= C:
            var se = 0
            for q in range(C):
                se += Int(ring[unsafe_offset=t * C + q])
            if se != C and se != 0:
                st[unsafe_offset=3] = 1


def _ap_decide_kernel(ci: Int32, it: Int32, st: IPtr):
    """`ap_conv`'s host test on one thread: done (st[0] = 1, st[1] = it)
    when it >= conv_iter, no window is mixed and some e is set; the two
    marks cleared for the next iteration."""
    if _tid() == 0 and st[unsafe_offset=0] == 0:
        if it >= ci and st[unsafe_offset=3] == 0 and st[unsafe_offset=2] != 0:
            st[unsafe_offset=1] = it
            st[unsafe_offset=0] = 1
        st[unsafe_offset=2] = 0
        st[unsafe_offset=3] = 0


def _ap_a_kernel(r: FPtr, a: FPtr, n: Int32, damping: Float32):
    var t = _tid()
    if t < Int(n):
        ap_availability_col(r, a, Int(n), damping, t)


def _ap_noise_kernel(s: FPtr, m: Int64, seed: UInt64):
    var t = _tid()
    if t < Int(m):
        ap_noise_cell(s, seed, t)


def _ap_e_kernel(a: FPtr, r: FPtr, n: Int32, e: IPtr):
    var t = _tid()
    if t < Int(n):
        ap_exemplar_cell(a, r, Int(n), e, t)


def _gauss_q_kernel(x: FPtr, n: Int32, d: Int32, means: FPtr, pchol: FPtr, kc: Int32, dst: FPtr):
    var t = _tid()
    if t < Int(n) * Int(kc):
        gauss_q_cell(x, Int(d), means, pchol, Int(kc), dst, t)


def _resp_kernel(q: FPtr, c: FPtr, n: Int32, kc: Int32, lpn: FPtr):
    var t = _tid()
    if t < Int(n):
        resp_row(q, c, Int(kc), lpn, t)


def _exp_kernel(src: FPtr, dst: FPtr, n: Int32):
    var t = _tid()
    if t < Int(n):
        exp_cell(src, dst, t)


def _argmax_kernel(src: FPtr, n: Int32, kc: Int32, dst: IPtr):
    var t = _tid()
    if t < Int(n):
        argmax_row(src, Int(kc), dst, t)


def _nk_kernel(resp: FPtr, n: Int32, kc: Int32, dst: FPtr):
    var t = _tid()
    if t < Int(kc):
        nk_cell(resp, Int(n), Int(kc), dst, t)


def _xk_kernel(resp: FPtr, x: FPtr, n: Int32, d: Int32, kc: Int32, nk: FPtr, dst: FPtr):
    var t = _tid()
    if t < Int(kc) * Int(d):
        xk_cell(resp, x, Int(n), Int(d), Int(kc), nk, dst, t)


def _cov_kernel(resp: FPtr, x: FPtr, n: Int32, d: Int32, kc: Int32, means: FPtr, nk: FPtr, reg: Float32, dst: FPtr):
    var t = _tid()
    if t < Int(kc) * Int(d) * Int(d):
        cov_cell(resp, x, Int(n), Int(d), Int(kc), means, nk, reg, dst, t)


comptime MOM_TPB = 256
comptime MOM_SMEM = 4096  # floats: 16 KB, inside Apple's 32 KB threadgroup memory
comptime MOM_MAX_D = 64
comptime MOM_ROWS = 256  # rows per tile at most
comptime MOM_COV_CPB = 16  # covariance chains per block
comptime MOM_UNROLL = 8  # addends read ahead of the (still ascending) adds


# DEVIATION 5121 (the device M-step moments: the addends of a row tile formed
# in parallel into shared memory, then every fold one thread's register chain
# over them in ascending row order). Row 201; moments_check (5121 arm).
def _moments_pass_kernel(
    resp: FPtr, x: FPtr, n: Int32, d: Int32, kc: Int32, reg: Float32, nk: FPtr, means: FPtr, cov: FPtr,
    cov_pass: Int32,
):
    """The SAME folds as `bodies.nk_cell`, `xk_cell` and `cov_cell` (their
    `*_term`, `chain_add` and `*_final` functions, rows ascending), split
    between the threads that FORM the addends and the one thread per chain
    that ADDS them. The addend of a row does not depend on the chain, so
    forming a tile of them first, by every thread of the block, moves no
    bit; the adds stay one register chain per output in row order.

    Pass 1 (`cov_pass` 0; one block per component k): chains 0..d-1 are the
    mean sums of feature a, chain d the nk sum; the means divide by the
    FINAL nk, as `xk_cell` does. Pass 2 (`cov_pass` 1; blocks k * G + g):
    MOM_COV_CPB covariance chains per block against pass 1's means.

    The one-thread-per-cell kernels this replaces ran each chain straight
    from global memory, one dependent load and a dozen dependent ops per row
    on a handful of warps (31 ms of a 37 ms BayesianGaussianMixture
    iteration at 100,000 x 8, 8 components, H100)."""
    var tid = Int(thread_idx.x)
    var N = Int(n)
    var D = Int(d)
    var K = Int(kc)
    var nch: Int
    var cpb: Int
    var k: Int
    var c0: Int
    if cov_pass == Int32(0):
        k = Int(block_idx.x)
        nch = D + 1
        cpb = D + 1
        c0 = 0
    else:
        var g_per_k = (D * D + MOM_COV_CPB - 1) // MOM_COV_CPB
        k = Int(block_idx.x) // g_per_k
        nch = D * D
        cpb = MOM_COV_CPB
        c0 = (Int(block_idx.x) - k * g_per_k) * MOM_COV_CPB
    var T = MOM_SMEM // cpb
    if T > MOM_ROWS:
        T = MOM_ROWS
    var terms = stack_allocation[MOM_SMEM, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var fin = stack_allocation[1, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var acc = Float32(0)
    var mine = tid < cpb and c0 + tid < nch
    var r0 = 0
    while r0 < N:
        var m = N - r0
        if m > T:
            m = T
        for e in range(tid, m * cpb, MOM_TPB):
            var j = e // cpb
            var q = e - j * cpb
            var c = c0 + q
            var i = r0 + j
            var r = resp[unsafe_offset=i * K + k]
            var t = Float32(0)
            if c < nch:
                if cov_pass == Int32(0):
                    t = r if c == D else xk_term(r, x[unsafe_offset=i * D + c])
                else:
                    var a = c // D
                    var b = c - a * D
                    t = cov_term(r, x[unsafe_offset=i * D + a], x[unsafe_offset=i * D + b], means[unsafe_offset=k * D + a], means[unsafe_offset=k * D + b])
            terms[unsafe_offset=e] = t
        barrier()
        if mine:
            var j0 = 0
            while j0 + MOM_UNROLL <= m:
                var v = SIMD[DType.float32, MOM_UNROLL]()
                comptime for u in range(MOM_UNROLL):
                    v[u] = terms[unsafe_offset=(j0 + u) * cpb + tid]
                comptime for u in range(MOM_UNROLL):
                    acc = chain_add(acc, v[u])
                j0 += MOM_UNROLL
            for j in range(j0, m):
                acc = chain_add(acc, terms[unsafe_offset=j * cpb + tid])
        barrier()
        r0 += m
    var c = c0 + tid
    if cov_pass == Int32(0):
        if mine and c == D:
            var v = nk_final(acc)
            fin[unsafe_offset=0] = v
            nk[unsafe_offset=k] = v
        barrier()
        if mine and c < D:
            means[unsafe_offset=k * D + c] = mean_final(acc, fin[unsafe_offset=0])
    elif mine:
        var a = c // D
        var b = c - a * D
        cov[unsafe_offset=k * nch + c] = cov_final(acc, nk[unsafe_offset=k], reg, a == b)


# FAST ONLY (lane/cluster-apple): the moments split over row slices. Each
# block (k, slice) sums its rows' addends per chain in a fixed thread layout
# and writes one partial per chain; a second kernel adds the partials over
# the slices. The same addends and finals as 5110/5121, another summation
# order: bits move, quality is the paired check's.
comptime MOMF_ROWS = 2048  # rows per slice


@always_inline
def _momf_term(resp: FPtr, x: FPtr, i: Int, D: Int, K: Int, k: Int, c: Int, cov_pass: Int32, means: FPtr) -> Float32:
    var r = resp[unsafe_offset=i * K + k]
    if cov_pass == Int32(0):
        return r if c == D else xk_term(r, x[unsafe_offset=i * D + c])
    var a = c // D
    var b = c - a * D
    return cov_term(r, x[unsafe_offset=i * D + a], x[unsafe_offset=i * D + b], means[unsafe_offset=k * D + a], means[unsafe_offset=k * D + b])


def _momf_partial_kernel(
    resp: FPtr, x: FPtr, n: Int32, d: Int32, kc: Int32, means: FPtr, part: FPtr, n_slices: Int32, cov_pass: Int32,
):
    var tid = Int(thread_idx.x)
    var N = Int(n)
    var D = Int(d)
    var K = Int(kc)
    var S = Int(n_slices)
    var k = Int(block_idx.x) // S
    var sl = Int(block_idx.x) - k * S
    var nch = D + 1 if cov_pass == Int32(0) else D * D
    var r0 = sl * MOMF_ROWS
    var r1 = r0 + MOMF_ROWS
    if r1 > N:
        r1 = N
    var red = stack_allocation[MOM_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var c0 = 0
    while c0 < nch:
        var cc = nch - c0
        if cc > MOM_TPB:
            cc = MOM_TPB
        var groups = MOM_TPB // cc
        var mine = tid < groups * cc
        var g = tid // cc
        var c = c0 + (tid - g * cc)
        var acc = Float32(0)
        if mine:
            var i = r0 + g
            while i < r1:
                acc = acc + _momf_term(resp, x, i, D, K, k, c, cov_pass, means)
                i += groups
        red[unsafe_offset=tid] = acc
        barrier()
        if mine and g == 0:
            var tot = Float32(0)
            for gg in range(groups):
                tot = tot + red[unsafe_offset=gg * cc + tid]
            part[unsafe_offset=(k * S + sl) * nch + c] = tot
        barrier()
        c0 += cc


def _momf_final_kernel(
    part: FPtr, n_slices: Int32, d: Int32, kc: Int32, reg: Float32, nk: FPtr, means: FPtr, cov: FPtr, cov_pass: Int32,
):
    var t = _tid()
    var D = Int(d)
    var K = Int(kc)
    var S = Int(n_slices)
    var nch = D + 1 if cov_pass == Int32(0) else D * D
    if t >= K * nch:
        return
    var k = t // nch
    var c = t - k * nch
    var acc = Float32(0)
    for sl in range(S):
        acc = acc + part[unsafe_offset=(k * S + sl) * nch + c]
    if cov_pass == Int32(0):
        var nkacc = Float32(0)
        for sl in range(S):
            nkacc = nkacc + part[unsafe_offset=(k * S + sl) * nch + D]
        var nkv = nk_final(nkacc)
        if c == D:
            nk[unsafe_offset=k] = nkv
        else:
            means[unsafe_offset=k * D + c] = mean_final(acc, nkv)
    else:
        var a = c // D
        var b = c - a * D
        cov[unsafe_offset=k * nch + c] = cov_final(acc, nk[unsafe_offset=k], reg, a == b)


# TOMBSTONE: MOJOLEARN_BGMM_ESTEP1 (DROPPED-noise) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: _estep_row_kernel (row i's whole E-step on one thread).
# Restore: git apply experiments/removed/MOJOLEARN_BGMM_ESTEP1.patch; record in docs/TOMBSTONES.md.


def _dot_groups_kernel(a: FPtr, b: FPtr, n: Int32, g: Int32, parts: FPtr):
    """FAST (lane cluster-apple3): thread q sums a * b over its run of `g`
    consecutive cells."""
    var q = _tid()
    var N = Int(n)
    var G = Int(g)
    var t0 = q * G
    if t0 >= N:
        return
    var t1 = t0 + G
    if t1 > N:
        t1 = N
    var acc = Float32(0)
    for t in range(t0, t1):
        acc = acc + a[unsafe_offset=t] * b[unsafe_offset=t]
    parts[unsafe_offset=q] = acc


# TOMBSTONE: MOJOLEARN_MOMENTS_ROWS (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 0625274b10.
# Restore: git apply experiments/removed/MOJOLEARN_MOMENTS_ROWS.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_MOMENTS_ROWS: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch


def _pdist_kernel[METRIC: Int](a: FPtr, na: Int32, b: FPtr, nb: Int32, d: Int32, p: Float32, dst: FPtr):
    var t = _tid()
    if t < Int(na) * Int(nb):
        pdist_cell[METRIC](a, Int(na), b, Int(nb), Int(d), p, dst, t)


def _nearest_mask_kernel(ds: FPtr, n: Int32, k: Int32, dst: FPtr):
    """One thread a row (`bodies.nearest_mask_row`)."""
    var i = _tid()
    if i < Int(n):
        nearest_mask_row(ds, Int(n), Int(k), dst, i)


def _descend_kernel(x: FPtr, n: Int32, d: Int32, centers: FPtr, nodes: IPtr, labels: IPtr):
    var t = _tid()
    if t < Int(n):
        tree_descend(x, Int(d), centers, nodes, labels, t)


comptime KF_TPB = 256  # threads of a block, and the bins of a byte
comptime KF_VPT = 64  # values per thread


# Lane cluster-apple3: the radix select of `_kth_kernel` for ONE long row,
# over every block of the grid. The same integer counts, so the same value.
def _kthf_hist_kernel(m: FPtr, n: Int32, prefix: Int32, shift: Int32, first: Int32, part: IPtr):
    """Block `b` counts its KF_TPB * KF_VPT values whose bits above `shift +
    8` equal `prefix` by their byte at `shift`, in threadgroup memory
    (integer atomics: every interleaving gives the same counts), then writes
    its 256 counts to `part[b]`."""
    var blk = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var N = Int(n)
    var hist = stack_allocation[256, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    hist[unsafe_offset=tid] = Int32(0)
    barrier()
    var pre = UInt32(prefix)
    var sh = UInt32(shift)
    var base = blk * (KF_TPB * KF_VPT)
    for j in range(KF_VPT):
        var t = base + j * KF_TPB + tid
        if t < N:
            var bits = bitcast[DType.uint32](m[unsafe_offset=t]) & UInt32(0x7FFFFFFF)
            var above = UInt32(0)
            if first == Int32(0):
                above = (bits >> (sh + UInt32(8))) << (sh + UInt32(8))
            if above == pre:
                _ = Atomic.fetch_add(hist.unsafe_offset(Int((bits >> sh) & UInt32(0xFF))), Int32(1))
    barrier()
    part[unsafe_offset=blk * 256 + tid] = hist[unsafe_offset=tid]


def _kthf_sum_kernel(part: IPtr, n_blocks: Int32, hist: IPtr):
    """Thread `b` of the one block: bin b summed over the blocks."""
    var b = Int(thread_idx.x)
    var acc = Int32(0)
    for q in range(Int(n_blocks)):
        acc += part[unsafe_offset=q * 256 + b]
    hist[unsafe_offset=b] = acc


def _diag_kernel(src: FPtr, n: Int32, dst: FPtr):
    var t = _tid()
    if t < Int(n):
        dst[unsafe_offset=t] = src[unsafe_offset=t * Int(n) + t]


comptime APF_TPB = 256
comptime APF_ROWS = 64  # rows per slice


# FAST ONLY (lane cluster-apple3): the availability update with the column
# sums folded over row slices on every block of the grid, then every cell
# its own thread. The addends and the cell update are `ap_availability_col`'s;
# the column sum's order is not (bits move; the paired quality check).
def _apf_part_kernel(r: FPtr, n: Int32, n_tiles: Int32, part: FPtr):
    """Block (slice s, tile c), thread t: column c * APF_TPB + t summed over
    the slice's rows (`Rp`: the positive part off the diagonal, the value
    on it). Adjacent threads read adjacent cells of each row."""
    var N = Int(n)
    var T = Int(n_tiles)
    var s = Int(block_idx.x) // T
    var c = Int(block_idx.x) - s * T
    var k = c * APF_TPB + Int(thread_idx.x)
    if k >= N:
        return
    var i0 = s * APF_ROWS
    var i1 = i0 + APF_ROWS
    if i1 > N:
        i1 = N
    var acc = Float32(0)
    for i in range(i0, i1):
        var v = r[unsafe_offset=i * N + k]
        if i == k or v > Float32(0):
            acc = acc + v
    part[unsafe_offset=s * N + k] = acc


def _apf_sum_kernel(part: FPtr, n: Int32, n_slices: Int32, colsum: FPtr):
    var k = _tid()
    var N = Int(n)
    if k >= N:
        return
    var acc = Float32(0)
    for s in range(Int(n_slices)):
        acc = acc + part[unsafe_offset=s * N + k]
    colsum[unsafe_offset=k] = acc


def _apf_update_kernel(r: FPtr, a: FPtr, colsum: FPtr, n: Int32, n_tiles: Int32, damping: Float32):
    """Block (row i, tile c), thread t: cell (i, c * APF_TPB + t)."""
    var N = Int(n)
    var T = Int(n_tiles)
    var i = Int(block_idx.x) // T
    var c = Int(block_idx.x) - i * T
    var k = c * APF_TPB + Int(thread_idx.x)
    if k >= N:
        return
    var one_minus = ftz(Float32(1) - damping)
    var v = r[unsafe_offset=i * N + k]
    var rp = v if (i == k or v > Float32(0)) else Float32(0)
    var nw = ftz(colsum[unsafe_offset=k] - rp)
    if i != k and nw > Float32(0):
        nw = Float32(0)
    var old = a[unsafe_offset=i * N + k]
    a[unsafe_offset=i * N + k] = ftz(ftz(identical_mul(old, damping)) + ftz(identical_mul(nw, one_minus)))


# Lane cluster2 (lane/apple-fast-cluster2, 2026-10-02), FAST + Apple only.
#: BGMM_FAST_MOMENTS_GEMM is the FAST + Apple default since 2026-10-05 (Andrew's call): M3 A/B rab21-bgmmgemm
#: (afc_ab_def, full board size, 1 run per arm) bayesian-gmm istella 51968.5 -> 19600.4 ms (-62.3%), mean_log_likelihood
#: 175.576 -> 175.322 (-0.14%, accepted); taxi 478.5 -> 479.2 ms, identical.
# OPTICS_FAST_DEVICE_ORDER is the default (below).
comptime XC2_FAST = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_COLUMN == COLUMN_APPLE
# TOMBSTONE: MOJOLEARN_BGMM_FAST_MOMENTS_GEMM_OFF (old path beside the FAST + Apple default (EXP:500 HOLD-quality); no A/B recorded for the old path) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 82c9546196.
# Restore: git apply experiments/removed/MOJOLEARN_BGMM_FAST_MOMENTS_GEMM_OFF.patch; record in docs/TOMBSTONES.md.
comptime BGMM_FAST_MOMENTS_GEMM = XC2_FAST
# TOMBSTONE: MOJOLEARN_OPTICS_FAST_DEVICE_ORDER_OFF (old path beside the FAST + Apple default (M3 A/B optics istella 432.7 -> 260.7 ms)) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at ad83b86093.
# Restore: git apply experiments/removed/MOJOLEARN_OPTICS_FAST_DEVICE_ORDER_OFF.patch; record in docs/TOMBSTONES.md.
comptime OPTICS_FAST_DEVICE_ORDER = XC2_FAST


# TOMBSTONE: MOJOLEARN_AFFINITY_FAST_LOOP (DROPPED-noise) deleted 2026-10-02 by c5d0ef805; code recoverable at c5d0ef805^.
# Restore: git apply experiments/removed/MOJOLEARN_AFFINITY_FAST_LOOP.patch; record in docs/TOMBSTONES.md.
# Lane cluster2 (lane/apple-fast-cluster2, 2026-10-02), FAST + Apple only,
# OPTICS_FAST_DEVICE_ORDER (DEFAULT ON since the M3 A/B: optics istella
# 432.7 -> 260.7 ms, n=1, quality identical; asked by x_cluster/optics.mojo): sklearn's
# `compute_optics_graph` ordering loop on the device. The n steps stay serial
# by construction (each pick depends on the last relaxation); every step is
# ONE grid launch of ceil(n / OPT_ORD_PER) blocks, block b owning the rows
# [b * OPT_ORD_PER, (b + 1) * OPT_ORD_PER): it folds the previous launch's
# partial keys to the step's point (the min of `_opt_key`: the lowest
# reachability, the lowest index on a tie, exactly the host's strict `<`
# scan over `processed == 0`), marks the point processed and writes the
# ordering, relaxes its own rows from the point's distance row (max(dist,
# core) when it improves, the predecessor set), then scans its rows for
# the next step's partial key. The partials are double-buffered (launch s
# reads half s & 1, writes half (s + 1) & 1), so no block reads what
# another writes in the same launch; the n + 1 launches (step -1 is the
# init and the first scan) go out without a host wait. Nothing n^2 crosses
# to the host. Same picks, same reachability and predecessors.
comptime OPT_ORD_TPB = 256
comptime OPT_ORD_PER = OPT_ORD_TPB * 2
"""Rows per block (two per thread): 20 blocks at the board's 10,000 rows."""


@always_inline
def _opt_key(v: Float32, j: Int) -> UInt64:
    """An integer whose order is the host loop's pick: the reachability's
    bits in the high word (every reachability is >= +0 or +inf; -0.0 folded
    onto +0.0), the index in the low word so the LOWEST index wins a tie."""
    var b = bitcast[DType.uint32](v)
    if b == UInt32(0x80000000):
        b = UInt32(0)
    return (UInt64(b) << 32) | UInt64(UInt32(j))
# TOMBSTONE: MOJOLEARN_BISECT_FAST_RESIDENT (DROPPED-slower) deleted 2026-10-02 by 50cb0d970; code recoverable at 50cb0d970^.
# Restore: git apply experiments/removed/MOJOLEARN_BISECT_FAST_RESIDENT.patch; record in docs/TOMBSTONES.md.


@always_inline
def _opt_pick_kern(part: MutPointer[UInt64, MutAnyOrigin], nb: Int) -> UInt64:
    """The min of the nb partial keys (every thread folds them itself: nb is
    the block count, tens at the board's rows). Device code, called from the
    kernels only (the `_kern` suffix names it so)."""
    var k = UInt64(0xFFFFFFFFFFFFFFFF)
    for b in range(nb):
        k = min(k, part[unsafe_offset=b])
    return k


def _optics_step_kernel(
    dist: FPtr, core: FPtr, n: Int32, max_eps: Float32, ordering: IPtr, reach: FPtr, pred: IPtr, proc: IPtr,
    part: MutPointer[UInt64, MutAnyOrigin], nb: Int32, step: Int32,
):
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var N = Int(n)
    var NB = Int(nb)
    var s = Int(step)
    var r0 = b * OPT_ORD_PER
    var r1 = r0 + OPT_ORD_PER
    if r1 > N:
        r1 = N
    var inf = Float32.MAX * Float32(2)
    var red = stack_allocation[OPT_ORD_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    if s < 0:
        for o in range(r0 + tid, r1, OPT_ORD_TPB):
            reach[unsafe_offset=o] = inf
            pred[unsafe_offset=o] = Int32(-1)
            proc[unsafe_offset=o] = Int32(0)
    else:
        var key = _opt_pick_kern(part.unsafe_offset((s & 1) * NB), NB)
        var point = Int(UInt32(key & UInt64(0xFFFFFFFF)))
        if b == 0 and tid == 0:
            ordering[unsafe_offset=s] = Int32(point)
        var cp = core[unsafe_offset=point]
        # the host's `core[point] != inf` after its clamp of core > max_eps
        var relax = cp <= max_eps and cp != inf
        for o in range(r0 + tid, r1, OPT_ORD_TPB):
            if o == point:
                proc[unsafe_offset=o] = Int32(1)
            elif relax and proc[unsafe_offset=o] == Int32(0):
                var dd = dist[unsafe_offset=point * N + o]
                if dd <= max_eps:
                    var rd = dd if dd > cp else cp
                    if rd < reach[unsafe_offset=o]:
                        reach[unsafe_offset=o] = rd
                        pred[unsafe_offset=o] = Int32(point)
    # this thread's rows again (the same stride): the next step's candidate
    var mine = UInt64(0xFFFFFFFFFFFFFFFF)
    for o in range(r0 + tid, r1, OPT_ORD_TPB):
        if proc[unsafe_offset=o] == Int32(0):
            mine = min(mine, _opt_key(reach[unsafe_offset=o], o))
    red[unsafe_offset=tid] = mine
    barrier()
    var off = OPT_ORD_TPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = min(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        barrier()
        off //= 2
    if tid == 0:
        part[unsafe_offset=((s + 1) & 1) * NB + b] = red[unsafe_offset=0]


@always_inline
def _grid(n: Int) -> Int:
    return (n + TPB - 1) // TPB if n > 0 else 1


# ---------------------------------------------------------------------------
# THE AGGLOMERATIVE MERGE LOOP ON THE DEVICE (lane hr2-mds-agglo, 2026-10-02).
# `agglo.agglo_tree`'s unconstrained loop, every step as parallel kernels on
# the resident n x n matrix: no host step between two merges. Every pick is a
# min of `_agg_key` (the value's order in the high word, the index in the low
# word), so the reduction's shape cannot move it: the lowest value, the
# lowest index on a tie, exactly the host loop's strict `<` scans.
#   state ints:   [0] a  [1] b  [2] rescan list length  [3] error
#   state floats: [0] dab  [1] size a  [2] size b
comptime AGG_TPB = 256
comptime AGG_PER = AGG_TPB * 4
comptime AGG_RESCAN_BLOCKS = 128
comptime AGG_NONE = UInt64(0xFFFFFFFFFFFFFFFF)


from x_cluster.post_bodies import order_key as _agg_key  # ascending in the value (both zeros one), then in the index


@always_inline
def _agg_block_min(red: Pointer[UInt64, MutUntrackedOrigin, address_space=AddressSpace.SHARED], mine: UInt64) -> UInt64:
    var tid = Int(thread_idx.x)
    red[unsafe_offset=tid] = mine
    barrier()
    var off = AGG_TPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = min(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        barrier()
        off //= 2
    var r = red[unsafe_offset=0]
    barrier()
    return r


# TOMBSTONE: MOJOLEARN_C42_ACTIVE_TRIANGLE (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-05-base); code recoverable at d73c9660dc.
# Restore: git apply experiments/removed/MOJOLEARN_C42_ACTIVE_TRIANGLE.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.


def _agg_init_kernel(live: IPtr, nn: IPtr, md: FPtr, sz: FPtr, node: IPtr, lst: IPtr, st: IPtr, n: Int32):
    var i = _tid()
    if i < Int(n):
        live[unsafe_offset=i] = 1
        nn[unsafe_offset=i] = -1
        md[unsafe_offset=i] = Float32.MAX * Float32(2)
        sz[unsafe_offset=i] = Float32(1)
        node[unsafe_offset=i] = Int32(i)
        lst[unsafe_offset=i] = Int32(i)
    if i == 0:
        st[unsafe_offset=0] = 0
        st[unsafe_offset=1] = 0
        st[unsafe_offset=2] = n


def _agg_mirror_kernel[SQUARE: Bool](x: FPtr, dm: FPtr, n: Int32, condensed: Int32, bad: IPtr):
    """dm (n x n) from the given distances: the upper cell (lo, hi) of the precomputed n x n matrix, or (condensed
    != 0, lane w530-t9) entry lo n - lo (lo + 1) / 2 + hi - lo - 1 of SciPy's condensed vector, mirrored, the diagonal
    zero; SQUARE (the squared linkages) squares each (`bodies.agglo_distance_square`). bad[0] = 1 for a distance that
    is negative, infinite or NaN, bad[1] = 1 for a square that overflows (`bodies.agglo_distance_ok`, the host loop's checks)."""
    var t = _tid()
    var N = Int(n)
    if t < N * N:
        var i = t // N
        var j = t % N
        if i == j:
            dm[unsafe_offset=t] = Float32(0)
        else:
            var lo = i if i < j else j
            var hi = j if i < j else i
            var at = lo * N + hi
            if condensed != 0:
                at = lo * N - (lo * (lo + 1)) // 2 + hi - lo - 1
            var v = x[unsafe_offset=at]
            if not agglo_distance_ok(v):
                if i < j:
                    bad[unsafe_offset=0] = 1
            else:
                comptime if SQUARE:
                    v = agglo_distance_square(v)
                    if i < j and not agglo_distance_ok(v):
                        bad[unsafe_offset=1] = 1
            dm[unsafe_offset=t] = v


def _agg_argmin_part_kernel(md: FPtr, nn: IPtr, live: IPtr, n: Int32, part: MutPointer[UInt64, MutAnyOrigin], st: IPtr):
    """part[block] = the min key of (md[i], i) over the block's live rows
    with a partner."""
    var red = stack_allocation[AGG_TPB, UInt64, address_space = AddressSpace.SHARED]()
    var mine = AGG_NONE
    var base = Int(block_idx.x) * AGG_PER
    var end = min(base + AGG_PER, Int(n))
    for i in range(base + Int(thread_idx.x), end, AGG_TPB):
        if live[unsafe_offset=i] != 0 and nn[unsafe_offset=i] >= 0:
            mine = min(mine, _agg_key(md[unsafe_offset=i], i))
    var r = _agg_block_min(red, mine)
    if thread_idx.x == 0:
        part[unsafe_offset=Int(block_idx.x)] = r


@always_inline
def _agg_pick_kern(part: MutPointer[UInt64, MutAnyOrigin], nb: Int) -> UInt64:
    """The step's pick from the argmin partials (a few per thousand rows),
    read by every thread that needs it. Device code, called from the kernels
    only (the `_kern` suffix names it so)."""
    var r = AGG_NONE
    for q in range(nb):
        r = min(r, part[unsafe_offset=q])
    return r


def _agg_lw_kernel[LINK: Int](
    part: MutPointer[UInt64, MutAnyOrigin], nb: Int32, dm: FPtr, nn: IPtr, live: IPtr, sz: FPtr, n: Int32,
    st: IPtr, stf: FPtr, adj: IPtr, con: Int32,
):
    """The merge (a, b = nn[a]) from the partials, then row and column a of
    the matrix: the Lance-Williams value of (a u b) to every live k other
    than a and b. Thread 0 records a, b, dab and the two sizes for the
    kernels after it. LINK, the linkage, is a compile-time parameter (lane w530-t9: one variant per launch, AGENTS.md
    part 6), so each thread runs only its own formula."""
    var k = _tid()
    var N = Int(n)
    if st[unsafe_offset=3] != 0:
        return
    var r = _agg_pick_kern(part, Int(nb))
    if r == AGG_NONE:
        if k == 0:
            st[unsafe_offset=3] = 1
        return
    var a = Int(UInt32(r & UInt64(0xFFFFFFFF)))
    var b = Int(nn[unsafe_offset=a])
    var dab = dm[unsafe_offset=a * N + b]
    var na = sz[unsafe_offset=a]
    var nbs = sz[unsafe_offset=b]
    if k == 0:
        st[unsafe_offset=0] = Int32(a)
        st[unsafe_offset=1] = Int32(b)
        st[unsafe_offset=2] = 0
        stf[unsafe_offset=0] = dab
        stf[unsafe_offset=1] = na
        stf[unsafe_offset=2] = nbs
    if k >= N or k == a or k == b or live[unsafe_offset=k] == 0:
        return
    var ha = True
    var hb = True
    if con != 0:
        ha = adj[unsafe_offset=a * N + k] != 0
        hb = adj[unsafe_offset=b * N + k] != 0
    if link_squared(LINK) or ha or hb:
        var v = lance_williams[LINK](dm[unsafe_offset=a * N + k], dm[unsafe_offset=b * N + k], dab, na, nbs, sz[unsafe_offset=k], ha, hb)
        dm[unsafe_offset=a * N + k] = v
        dm[unsafe_offset=k * N + a] = v
    if con != 0 and (ha or hb):
        adj[unsafe_offset=a * N + k] = 1
        adj[unsafe_offset=k * N + a] = 1


@always_inline
def _agg_lw_launch[LINK: Int](
    ctx: DeviceContext, part: MutPointer[UInt64, MutAnyOrigin], nb: Int, dm: FPtr, nn: IPtr, live: IPtr, sz: FPtr,
    n: Int, st: IPtr, stf: FPtr, adj: IPtr, con: Int32,
) raises:
    ctx.enqueue_function[_agg_lw_kernel[LINK]](
        part, Int32(nb), dm, nn, live, sz, Int32(n), st, stf, adj, con, grid_dim=_grid(n), block_dim=TPB,
    )


def _agg_lw_enqueue(
    linkage: Int, ctx: DeviceContext, part: MutPointer[UInt64, MutAnyOrigin], nb: Int, dm: FPtr, nn: IPtr,
    live: IPtr, sz: FPtr, n: Int, st: IPtr, stf: FPtr, adj: IPtr, con: Int32,
) raises:
    """One step's Lance-Williams launch, its variant chosen by the linkage once per launch (lane w530-t9; was one
    kernel reading the code per thread)."""
    if linkage == LINK_WARD:
        _agg_lw_launch[LINK_WARD](ctx, part, nb, dm, nn, live, sz, n, st, stf, adj, con)
    elif linkage == LINK_COMPLETE:
        _agg_lw_launch[LINK_COMPLETE](ctx, part, nb, dm, nn, live, sz, n, st, stf, adj, con)
    elif linkage == LINK_AVERAGE:
        _agg_lw_launch[LINK_AVERAGE](ctx, part, nb, dm, nn, live, sz, n, st, stf, adj, con)
    elif linkage == LINK_SINGLE:
        _agg_lw_launch[LINK_SINGLE](ctx, part, nb, dm, nn, live, sz, n, st, stf, adj, con)
    elif linkage == LINK_WEIGHTED:
        _agg_lw_launch[LINK_WEIGHTED](ctx, part, nb, dm, nn, live, sz, n, st, stf, adj, con)
    elif linkage == LINK_CENTROID:
        _agg_lw_launch[LINK_CENTROID](ctx, part, nb, dm, nn, live, sz, n, st, stf, adj, con)
    elif linkage == LINK_MEDIAN:
        _agg_lw_launch[LINK_MEDIAN](ctx, part, nb, dm, nn, live, sz, n, st, stf, adj, con)
    else:
        raise Error("x_cluster: unknown linkage code " + String(linkage))


def _agg_flag_kernel(
    dm: FPtr, live: IPtr, nn: IPtr, md: FPtr, sz: FPtr, node: IPtr, n: Int32, step: Int32, linkage: Int32,
    ch: IPtr, dist: FPtr, st: IPtr, stf: FPtr, lst: IPtr, adj: IPtr, con: Int32,
):
    """Thread a books the merge (the children pair and value; b dies; a
    takes the merged size and node id n + step) and joins the rescan list
    with every live row below b whose partner was a or b; a live row below
    a otherwise takes a when it is nearer (or as near with a lower index)."""
    var i = _tid()
    var N = Int(n)
    if i >= N or st[unsafe_offset=3] != 0:
        return
    var a = Int(st[unsafe_offset=0])
    var b = Int(st[unsafe_offset=1])
    var go = False
    if i == a:
        go = True
        var dab = stf[unsafe_offset=0]
        var x = node[unsafe_offset=a]
        var y = node[unsafe_offset=b]
        var s = Int(step)
        ch[unsafe_offset=2 * s] = x if x < y else y
        ch[unsafe_offset=2 * s + 1] = y if x < y else x
        dist[unsafe_offset=s] = identical_sqrt(dab) if link_squared(Int(linkage)) else dab
        live[unsafe_offset=b] = 0
        nn[unsafe_offset=b] = -1
        sz[unsafe_offset=a] = ftz(stf[unsafe_offset=1] + stf[unsafe_offset=2])
        node[unsafe_offset=a] = Int32(N + s)
    elif i < b and live[unsafe_offset=i] != 0:
        var q = Int(nn[unsafe_offset=i])
        if q == a or q == b:
            go = True
        elif i < a and (con == 0 or adj[unsafe_offset=i * N + a] != 0):
            var v = dm[unsafe_offset=i * N + a]
            if q < 0 or v < md[unsafe_offset=i] or (v == md[unsafe_offset=i] and a < q):
                nn[unsafe_offset=i] = Int32(a)
                md[unsafe_offset=i] = v
    if go:
        var at = Atomic.fetch_add(st.unsafe_offset(2), Int32(1))
        lst[unsafe_offset=Int(at)] = Int32(i)


def _agg_rescan_kernel(dm: FPtr, live: IPtr, nn: IPtr, md: FPtr, n: Int32, st: IPtr, lst: IPtr, adj: IPtr, con: Int32):
    """nn[i], md[i] for each listed row: the live column j > i at the lowest
    value, the lowest j on a tie (-1, +inf when none). One block a row."""
    var red = stack_allocation[AGG_TPB, UInt64, address_space = AddressSpace.SHARED]()
    var N = Int(n)
    var cnt = Int(st[unsafe_offset=2])
    if st[unsafe_offset=3] != 0:
        cnt = 0
    var e = Int(block_idx.x)
    while e < cnt:
        var i = Int(lst[unsafe_offset=e])
        var mine = AGG_NONE
        for j in range(i + 1 + Int(thread_idx.x), N, AGG_TPB):
            if live[unsafe_offset=j] != 0 and (con == 0 or adj[unsafe_offset=i * N + j] != 0):
                mine = min(mine, _agg_key(dm[unsafe_offset=i * N + j], j))
        var r = _agg_block_min(red, mine)
        if thread_idx.x == 0:
            if r == AGG_NONE:
                nn[unsafe_offset=i] = -1
                md[unsafe_offset=i] = Float32.MAX * Float32(2)
            else:
                var j = Int(UInt32(r & UInt64(0xFFFFFFFF)))
                nn[unsafe_offset=i] = Int32(j)
                md[unsafe_offset=i] = dm[unsafe_offset=i * N + j]
        e += Int(grid_dim.x)


def _single_walk_kernel(
    dm: FPtr, best: FPtr, seen: IPtr, visited: IPtr, reached: FPtr, part: MutPointer[UInt64, MutAnyOrigin], n: Int32,
    nb: Int32, step: Int32,
):
    """Step `step` of the single-linkage walk (`single_walk_cell`; x_cluster/single_order.mojo): the row to visit from
    the last step's block minima (row 0 at step 0), then every unvisited row's distance and this step's minima. The
    minima of two steps lie in two halves of `part` (2 nb keys), so no block reads a half another one writes; thread 0
    of block 0 records the row and its distance, which no thread changes in its own step (n words each, reached[n - 1]
    unused). The key orders by distance, then row: the reduction's shape cannot move the pick."""
    var red = stack_allocation[AGG_TPB, UInt64, address_space = AddressSpace.SHARED]()
    var N = Int(n)
    var NB = Int(nb)
    var s = Int(step)
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var cur = 0
    if s > 0:
        cur = Int(UInt32(_agg_pick_kern(part.unsafe_offset((s & 1) * NB), NB) & UInt64(0xFFFFFFFF)))
    if b == 0 and tid == 0:
        visited[unsafe_offset=s] = Int32(cur)
        if s > 0:
            reached[unsafe_offset=s - 1] = best[unsafe_offset=cur]
    var row = dm.unsafe_offset(cur * N)
    var mine = AGG_NONE
    var base = b * AGG_PER
    for o in range(base + tid, min(base + AGG_PER, N), AGG_TPB):
        mine = min(mine, single_walk_cell(row, best, seen, cur, s == 0, o))
    var r = _agg_block_min(red, mine)
    if tid == 0:
        part[unsafe_offset=((s + 1) & 1) * NB + b] = r



# fam2-cluster (2026-10-04), IDENTICAL, default ON: `_moments_gemm` (every EM
# iteration of the x_cluster mixtures) allocated four buffers (two of them
# n x d) and DRAINED the stream before returning so they could die. The
# buffers now live in the ops object and the call returns with its work
# enqueued: one allocation per fit, one drain less per EM iteration.
# Scheduling only, no bit moves. FAST keeps the per-call buffers and the drain.
# TOMBSTONE: MOJOLEARN_IDN_BGMM_MOMENTS_POOL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 0fd51e8785.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_BGMM_MOMENTS_POOL_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_BGMM_MOMENTS_POOL` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_BGMM_MOMENTS_POOL = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_BGMM_MOMENTS_POOL


struct _ClusterContext(Defaultable, Movable):
    """ONE process-lifetime DeviceContext for every x_cluster entry (the
    x_cnn `_Global` pattern: one DeviceContext per process). A context per call hung the SECOND
    `x_cluster_call` in a process on an RTX 4090 (futex wait): the context
    was a field declared BEFORE the call's buffers, so it was torn down
    while they still held its allocations; on Metal a context per call also
    exhausts the per-process command queues. The slot keeps a reference for
    the life of the process, so every call's buffers die inside it. One slot
    per numeric tier, so a FAST and an IDENTICAL .so never share it."""
    var ctx: Optional[DeviceContext]
    #: Lane fx-gil (2026-11-21): the first creation was serialized by the
    #: GIL, which a door releases around its kernels and a member's worker
    #: never holds. Held for the test, the creation and the handle copy.
    var ctx_lock: List[Int64]

    def __init__(out self):
        self.ctx = Optional[DeviceContext]()
        # word 1: the published word (core/shared_slot.mojo THE PUBLISHED WORD; a layout extension, lane concurrency)
        self.ctx_lock = List[Int64](length=SHARED_SLOT_PUBLISHED + 1, fill=Int64(0))


comptime _CTX_NAME = "MojolearnXClusterContextIdenticalV4" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXClusterContextFastV4"
# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime X_CLUSTER_CONTEXT = SharedSlot[_ClusterContext, _CTX_NAME, 4]


def x_cluster_ctx() raises -> DeviceContext:
    """The shared context, created on first use."""
    var slot = X_CLUSTER_CONTEXT.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].ctx_lock.unsafe_ptr())
    # lane concurrency: lock-free after the first creation (was the slot's spin lock on every call)
    if shared_slot_published(word, len(slot[].ctx_lock)):
        return slot[].ctx.value().copy()
    shared_slot_lock(word)
    try:
        if not slot[].ctx:
            slot[].ctx = DeviceContext()
        shared_slot_publish(word, len(slot[].ctx_lock))
        return slot[].ctx.value().copy()
    finally:
        shared_slot_unlock(word)


def x_cluster_fn_ctx() raises -> DeviceContext:
    """The context of the cluster FUNCTIONS (lane w913b): the session's (core/session_queue.mojo), because they read a
    session's tensor where it lies and leave their answers there. The estimators keep `x_cluster_ctx`."""
    comptime assert on_session_queue(CLUSTER_FN_CTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    return process_ctx[CLUSTER_FN_CTX_SLOT]()


# An upload of at least this many values synchronizes instead of keeping a
# host copy alive (the one-off upload of X at a fit's start); smaller uploads
# and every `zeros` (a device memset) enqueue without a synchronize.
comptime _PUT_SYNC_MIN = 1 << 20


struct DeviceOps(ClusterOps):
    """Kernels and uploads are only ENQUEUED: the stream runs them in order,
    and the one synchronize is where the host reads (`get`, `get_i`, `gets`,
    `get_if`). An upload's source is a COPY held in `pend_f` / `pend_i` until
    that synchronize, so the caller's List may change or die at once; `zeros`
    is a device memset. A sync per call cost a host round trip each (on Metal
    the dominant cost: about 4 ms per sync with pending work on the M4).
    Scheduling only: every kernel sees the same bytes in the same order."""
    var ctx: DeviceContext
    var f: List[DeviceBuffer[DType.float32]]
    var i: List[DeviceBuffer[DType.int32]]
    var pend_f: List[List[Float32]]
    var pend_i: List[List[Int32]]
    var mpart: DeviceBuffer[DType.float32]
    """FAST moments' per-slice partials, grown once per fit."""
    var mpart_n: Int
    var ph_on: Bool
    """MOJOLEARN_XC_PHASES=1 (a diagnostic, lane cluster-apple3): every
    primitive drains the stream when it returns and its wall time is added to
    its name; the time between two primitives is the driver's (`host`). The
    table prints when the fit's ops die. Off, nothing changes."""
    var ph_t: Int
    var ph_names: List[String]
    var ph_ns: List[Int]
    var ph_calls: List[Int]
    var u: List[DeviceBuffer[DType.uint64]]
    """The post-processing primitives' 64-bit key buffers (lane cgr2-cluster)."""
    var mom_raw: DeviceBuffer[DType.float32]
    """`_moments_gemm`'s scratch (fam2-cluster, IDN_BGMM_MOMENTS_POOL): the
    GEMM output, its workspace, the centered and the scaled rows and the nk
    levels, kept for the fit; `mom_n` their sizes (raw, ws, diff/scaled, nk)."""
    var mom_ws: DeviceBuffer[DType.float32]
    var mom_diff: DeviceBuffer[DType.float32]
    var mom_scaled: DeviceBuffer[DType.float32]
    var mom_nk: DeviceBuffer[DType.float32]
    var mom_n: List[Int]
    var kpp_work: List[KppWork]
    """lane w520-s3a: the k-means++ seeding's loop buffers, made once per seeding (`kpp_prepare`)."""
    var leave_word: Int
    """`leave_to`'s word: below 0 until `leave_i` wrote the slot it names, 1 from then on; 0 for a fit that names none."""

    def __init__(out self) raises:
        self = Self(x_cluster_ctx())

    def __init__(out self, var ctx: DeviceContext) raises:
        """The primitives on `ctx` (`x_cluster_ctx`, or a function's `x_cluster_fn_ctx`)."""
        self.ctx = ctx^
        self.f = List[DeviceBuffer[DType.float32]]()
        self.i = List[DeviceBuffer[DType.int32]]()
        self.pend_f = List[List[Float32]]()
        self.pend_i = List[List[Int32]]()
        self.mpart = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.mpart_n = 1
        self.ph_on = XC_PHASES_ON
        self.ph_t = Int(perf_counter_ns())
        self.ph_names = List[String]()
        self.ph_ns = List[Int]()
        self.ph_calls = List[Int]()
        self.u = List[DeviceBuffer[DType.uint64]]()
        self.mom_raw = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.mom_ws = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.mom_diff = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.mom_scaled = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.mom_nk = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.mom_n = [0, 0, 0, 0]
        self.kpp_work = List[KppWork]()
        self.leave_word = 0

    def __deinit__(deinit self):
        # the buffers and the pending sources die with this value: drain first
        try:
            self.ctx.synchronize()
        except:
            pass
        if self.ph_on:
            var now = Int(perf_counter_ns())
            print("XCPHASE host_tail " + String(Float64(now - self.ph_t) / 1.0e6) + " ms")
            for q in range(len(self.ph_names)):
                print(
                    "XCPHASE " + self.ph_names[q] + " " + String(Float64(self.ph_ns[q]) / 1.0e6) + " ms calls="
                    + String(self.ph_calls[q])
                )

    def _ph_add(mut self, name: String, ns: Int):
        for q in range(len(self.ph_names)):  # small-loop(ph_names: phase timer names): a few dozen named phases, debug timing
            if self.ph_names[q] == name:
                self.ph_ns[q] += ns
                self.ph_calls[q] += 1
                return
        self.ph_names.append(name)
        self.ph_ns.append(ns)
        self.ph_calls.append(1)

    def _ph0(mut self):
        """A primitive starts: the time since the last mark was the driver's."""
        if self.ph_on:
            var now = Int(perf_counter_ns())
            self._ph_add("host", now - self.ph_t)
            self.ph_t = now

    def _ph1(mut self, name: String) raises:
        """A primitive returns: drain, and the time since `_ph0` is its own."""
        if self.ph_on:
            self.ctx.synchronize()
            var now = Int(perf_counter_ns())
            self._ph_add(name, now - self.ph_t)
            self.ph_t = now

    def _sync(mut self) raises:
        self.ctx.synchronize()
        self.pend_f = List[List[Float32]]()
        self.pend_i = List[List[Int32]]()

    def _fp(mut self, slot: Int) -> FPtr:
        return self.f[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def _ip(mut self, slot: Int) -> IPtr:
        return self.i[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def _upload(mut self, buf: DeviceBuffer[DType.float32], v: List[Float32]) raises:
        var n = len(v)
        if n == 0:
            return
        if n >= _PUT_SYNC_MIN:
            self.ctx.enqueue_copy(dst_buf=buf, src_ptr=v.unsafe_ptr())
            self._sync()
            return
        self.pend_f.append(v.copy())
        self.ctx.enqueue_copy(dst_buf=buf, src_ptr=self.pend_f[len(self.pend_f) - 1].unsafe_ptr())

    def _upload_i(mut self, buf: DeviceBuffer[DType.int32], v: List[Int32]) raises:
        var n = len(v)
        if n == 0:
            return
        if n >= _PUT_SYNC_MIN:
            self.ctx.enqueue_copy(dst_buf=buf, src_ptr=v.unsafe_ptr())
            self._sync()
            return
        self.pend_i.append(v.copy())
        self.ctx.enqueue_copy(dst_buf=buf, src_ptr=self.pend_i[len(self.pend_i) - 1].unsafe_ptr())

    def put(mut self, v: List[Float32]) raises -> Int:
        self._ph0()
        var n = len(v)
        var buf = self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        self._upload(buf, v)
        self.f.append(buf^)
        self._ph1("put")
        return len(self.f) - 1

    def put_addr(mut self, addr: Int, n: Int) raises -> Int:
        """A new float slot holding the `n` float32 words at host `addr`,
        uploaded straight from the caller's memory (lane fb2-neighbors: the
        bisect predict copied the whole query block into a fresh List first,
        one serial memcpy plus first-touch page faults over every byte, only
        to upload it). The upload is synchronised before return, so the
        caller's words are read before it can release them."""
        self._ph0()
        var buf = self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        if n > 0:
            if addr < 0:
                # THE FOLD X WORD (core/fold_x_device.mojo; lane vdf-scope-cluster3): a model-selection fold's
                # rows taken on the device into an x_prep store slot by the member (core/member_fold_x.mojo):
                # one device copy, the same bytes as the host gather's upload. A host address is never negative.
                fold_x_fill(self.ctx, buf, addr, n)
            else:
                self.ctx.enqueue_copy(dst_buf=buf, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=addr))
            self._sync()
        self.f.append(buf^)
        self._ph1("put_addr")
        return len(self.f) - 1

    def put_i(mut self, v: List[Int32]) raises -> Int:
        self._ph0()
        var n = len(v)
        var buf = self.ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1)
        self._upload_i(buf, v)
        self.i.append(buf^)
        self._ph1("put_i")
        return len(self.i) - 1

    def zeros(mut self, n: Int) raises -> Int:
        self._ph0()
        var buf = self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        self.ctx.enqueue_memset(buf, Float32(0))
        self.f.append(buf^)
        self._ph1("zeros")
        return len(self.f) - 1

    def zeros_i(mut self, n: Int) raises -> Int:
        self._ph0()
        var buf = self.ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1)
        self.ctx.enqueue_memset(buf, Int32(0))
        self.i.append(buf^)
        self._ph1("zeros_i")
        return len(self.i) - 1

    def _enq_get(mut self, slot: Int, n: Int, mut output: List[Float32]) raises:
        output = List[Float32](length=n, fill=Float32(0))
        if n > 0:
            var view = self.f[slot].create_sub_buffer[DType.float32](0, n)
            self.ctx.enqueue_copy(dst_ptr=output.unsafe_ptr(), src_buf=view)

    def _enq_get_i(mut self, slot: Int, n: Int, mut output: List[Int32]) raises:
        output = List[Int32](length=n, fill=Int32(0))
        if n > 0:
            var view = self.i[slot].create_sub_buffer[DType.int32](0, n)
            self.ctx.enqueue_copy(dst_ptr=output.unsafe_ptr(), src_buf=view)

    def get(mut self, slot: Int, n: Int) raises -> List[Float32]:
        self._ph0()
        var out = List[Float32]()
        self._enq_get(slot, n, out)
        self._sync()
        self._ph1("get")
        return out^

    def emit(mut self, slot: Int, n: Int, word: Int) raises:
        self._ph0()
        fold_x_store_into(self.ctx, word, self.f[slot], n)
        self._ph1("emit")

    def emit_i(mut self, slot: Int, n: Int, word: Int) raises:
        self._ph0()
        fold_x_store_into(self.ctx, word, self.i[slot], n)
        self._ph1("emit_i")

    def leave_to(mut self, word: Int):
        self.leave_word = word

    def leave_i(mut self, slot: Int, n: Int) raises:
        if self.leave_word < 0:
            self.emit_i(slot, n, self.leave_word)
            self.leave_word = 1  # (`left`)

    def leave_rows(mut self, n: Int, each: Bool) raises:
        if self.leave_word < 0:
            var rows = self.zeros_i(n)
            if each:
                self.ctx.enqueue_function[_iota_i_kernel](self._ip(rows), Int32(n), grid_dim=pgrid(n), block_dim=PTPB)
            self.leave_i(rows, n)

    def left(self) -> Bool:
        return self.leave_word > 0

    def get_i(mut self, slot: Int, n: Int) raises -> List[Int32]:
        self._ph0()
        var out = List[Int32]()
        self._enq_get_i(slot, n, out)
        self._sync()
        self._ph1("get_i")
        return out^

    def gets(mut self, slots: List[Int], ns: List[Int]) raises -> List[List[Float32]]:
        self._ph0()
        var outs = List[List[Float32]](capacity=len(slots))
        for q in range(len(slots)):  # small-loop(slots: requested slots): a handful of readback destinations per call
            outs.append(List[Float32](length=ns[q], fill=Float32(0)))
        for q in range(len(slots)):
            if ns[q] > 0:
                var view = self.f[slots[q]].create_sub_buffer[DType.float32](0, ns[q])
                self.ctx.enqueue_copy(dst_ptr=outs[q].unsafe_ptr(), src_buf=view)
        self._sync()
        self._ph1("gets")
        return outs^

    def get_if(
        mut self, islot: Int, ni: Int, fslot: Int, nf: Int, mut oi: List[Int32], mut of: List[Float32]
    ) raises:
        self._ph0()
        self._enq_get_i(islot, ni, oi)
        self._enq_get(fslot, nf, of)
        self._sync()
        self._ph1("get_if")

    def set(mut self, slot: Int, v: List[Float32]) raises:
        self._ph0()
        var n = len(v)
        if n == 0:
            self._ph1("set")
            return
        var view = self.f[slot].create_sub_buffer[DType.float32](0, n)
        if n >= _PUT_SYNC_MIN:
            self.ctx.enqueue_copy(dst_buf=view, src_ptr=v.unsafe_ptr())
            self._sync()
            self._ph1("set")
            return
        self.pend_f.append(v.copy())
        self.ctx.enqueue_copy(dst_buf=view, src_ptr=self.pend_f[len(self.pend_f) - 1].unsafe_ptr())
        self._ph1("set")

    def sqdist(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, dst: Int) raises:
        self._ph0()
        sqdist_enqueue(self.ctx, self._fp(a), na, self._fp(b), nb, d, self._fp(dst))  # x_cluster/kpp_device.mojo
        self._ph1("sqdist")

    def nearest(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, labels: Int, dist: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_nearest_kernel](
            self._fp(a), Int32(na), self._fp(b), Int32(nb), Int32(d), self._ip(labels), self._fp(dist),
            grid_dim=_grid(na), block_dim=TPB,
        )
        self._ph1("nearest")

    def sqrt(mut self, x: Int, n: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_sqrt_kernel](
            self._fp(x), Int32(n), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("sqrt")

    def sqrt_within(mut self, x: Int, n: Int, bound2: Float32) raises:
        self._ph0()
        self.ctx.enqueue_function[_sqrt_within_kernel](
            self._fp(x), Int32(n), bound2, grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("sqrt_within")

    def core_ties(mut self, dm: Int, n: Int, k: Int, max_eps: Float32, core: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_core_ties_kernel](
            self._fp(dm), Int32(n), Int32(k), max_eps, self._fp(core), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("core_ties")

    def settle(mut self) raises:
        """The queue drained (and the held upload sources released)."""
        self._sync()

    def flush(mut self, x: Int, n: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_flush_kernel](
            self._fp(x), Int32(n), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("flush")

    def kth(mut self, m: Int, n_rows: Int, n_cols: Int, k: Int, dst: Int) raises:
        self._ph0()
        if n_rows <= 0:
            self._ph1("kth")
            return
        self.ctx.enqueue_function[_kth_kernel](
            self._fp(m), Int32(n_rows), Int32(n_cols), Int32(k), self._fp(dst),
            grid_dim=n_rows if n_rows > 0 else 1, block_dim=KTH_TPB,
        )
        self._ph1("kth")

    def meanshift(
        mut self, x: Int, n: Int, d: Int, bw2: Float32, stop: Float32, max_iter: Int,
        centers: Int, ns: Int, scratch: Int, intensity: Int, iters: Int,
    ) raises:
        self._ph0()
        # lane/apple-fast-cluster (2026-10-02), FAST on Apple, ON by default (see
        # x_cluster/meanshift_fast.mojo for the M3 A/B): MEANSHIFT_FAST_GRID runs
        # every shift on a grid of (seed, row chunk) blocks
        # (x_cluster/meanshift_fast.mojo) instead of `_meanshift_team_kernel`
        # below, ONE block per seed walking all n rows (Istella 10k x 220 with
        # bin seeding: 18 blocks for the whole fit).
        comptime if MEANSHIFT_FAST_GRID:
            from x_cluster.meanshift_fast import meanshift_fast_grid
            if meanshift_fast_grid(
                self.ctx, self._fp(x), n, d, bw2, stop, max_iter, self._fp(centers), ns,
                self._ip(intensity), self._ip(iters),
            ):
                self._ph1("meanshift")
                return
        # K6 (IDENTICAL, every vendor): the (seed, row chunk) grid with the
        # blocked fold (x_cluster/meanshift_idn.mojo); False falls through to
        # `_meanshift_kernel`, whose body is the same fold
        comptime if IDN_MEANSHIFT_GRID:
            if meanshift_idn_grid(
                self.ctx, self._fp(x), n, d, bw2, stop, max_iter, self._fp(centers), ns,
                self._ip(intensity), self._ip(iters),
            ):
                self._ph1("meanshift")
                return
        comptime if MEANSHIFT_TEAM:
            if d <= MST_MAX_D and ns > 0:
                self.ctx.enqueue_function[_meanshift_team_kernel](
                    self._fp(x), Int32(n), Int32(d), bw2, stop, Int32(max_iter),
                    self._fp(centers), self._ip(intensity), self._ip(iters),
                    grid_dim=ns, block_dim=MST_TPB,
                )
                self._ph1("meanshift")
                return
        self.ctx.enqueue_function[_meanshift_kernel](
            self._fp(x), Int32(n), Int32(d), bw2, stop, Int32(max_iter),
            self._fp(centers), Int32(ns), self._fp(scratch), self._ip(intensity), self._ip(iters),
            grid_dim=_grid(ns), block_dim=TPB,
        )
        self._ph1("meanshift")

    def ap_r(mut self, s: Int, a: Int, r: Int, n: Int, damping: Float32) raises:
        self._ph0()
        comptime if AP_R_TOP2:
            self.ctx.enqueue_function[_ap_r_top2_kernel](
                self._fp(s), self._fp(a), self._fp(r), Int32(n), damping, grid_dim=n if n > 0 else 1,
                block_dim=AP_TPB,
            )
        else:
            self.ctx.enqueue_function[_ap_r_kernel](
                self._fp(s), self._fp(a), self._fp(r), Int32(n), damping, grid_dim=n if n > 0 else 1,
                block_dim=AP_TPB,
            )
        self._ph1("ap_r")

    def ap_a(mut self, r: Int, a: Int, n: Int, damping: Float32) raises:
        self._ph0()
        self.ctx.enqueue_function[_ap_a_kernel](
            self._fp(r), self._fp(a), Int32(n), damping, grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("ap_a")

    def ap_noise(mut self, s: Int, m: Int, seed: UInt64) raises:
        self._ph0()
        if m <= 0:
            self._ph1("ap_noise")
            return
        self.ctx.enqueue_function[_ap_noise_kernel](self._fp(s), Int64(m), seed, grid_dim=_grid(m), block_dim=TPB)
        self._ph1("ap_noise")

    def ap_e(mut self, a: Int, r: Int, n: Int, e: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_ap_e_kernel](
            self._fp(a), self._fp(r), Int32(n), self._ip(e), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("ap_e")

    def descend(mut self, x: Int, n: Int, d: Int, centers: Int, nodes: Int, labels: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_descend_kernel](
            self._fp(x), Int32(n), Int32(d), self._fp(centers), self._ip(nodes), self._ip(labels),
            grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("descend")

    def kmeans(
        mut self, x: List[Float32], n: Int, d: Int, k: Int, max_iter: Int, tol: Float64,
        seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32], mut labels: List[Int32],
        weights: List[Float32] = List[Float32](),
    ) raises -> Float64:
        self._ph0()
        var xc = x.copy()
        centers = List[Float32](length=k * d, fill=Float32(0))
        # the fit's UInt32 labels land in the Int32 list's own words (labels
        # are < 2^31, so the bits are the Int32 values): no host conversion
        labels = List[Int32](length=n, fill=Int32(0))
        var w = weights.copy() if len(weights) > 0 else List[Float32](length=1, fill=Float32(1))
        var r = kmeans_fit(
            self.ctx, xc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n, d, k,
            centers.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            labels.unsafe_ptr().unsafe_bitcast[UInt32]().unsafe_origin_cast[MutUntrackedOrigin](),
            w.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), len(weights),
            max_iter=max_iter, tol=tol, seed=seed, n_init=n_init, init=init, metric=METRIC_L2_EXPANDED,
        )
        # KEEP THE TWO INPUTS ALIVE THROUGH THE CALL: Mojo ends a value's life
        # at its last use, which for `xc` and `w` is `unsafe_ptr()`, so without
        # these lines the fit uploads freed memory (measured 2026-09-27: run-to-
        # run drift and CUDA_ERROR_ILLEGAL_ADDRESS on the bisecting lane).
        _ = xc^
        _ = w^
        self._ph1("kmeans")
        return r.inertia

    def kmeans_slot(
        mut self, xs: Int, n: Int, d: Int, k: Int, max_iter: Int, tol: Float64,
        seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32], mut labels: List[Int32], ws: Int = -1,
    ) raises -> Float64:
        """`kmeans` over the words already in float slot `xs`: `kmeans_fit_device` (cluster/estimator.mojo,
        statement for statement `kmeans_fit` after its upload, so the same bits), no host X and no upload. `ws`: the
        slot of the sample weights, read alone."""
        self._ph0()
        centers = List[Float32](length=k * d, fill=Float32(0))
        labels = List[Int32](length=n, fill=Int32(0))
        var head = self.f[xs].create_sub_buffer[DType.float32](0, n * d)
        var w = (self.f[ws].create_sub_buffer[DType.float32](0, n) if ws >= 0
                 else self.ctx.enqueue_create_buffer[DType.float32](max(n, 1)))
        var r = kmeans_fit_device(
            self.ctx, head, w, ws >= 0, n, d, k,
            centers.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            labels.unsafe_ptr().unsafe_bitcast[UInt32]().unsafe_origin_cast[MutUntrackedOrigin](),
            max_iter, tol, seed, n_init, init, METRIC_L2_EXPANDED, 2.0,
        )
        _ = head^
        _ = w^
        self._ph1("kmeans_slot")
        return r.inertia

    def gather_rows(mut self, src: Int, d: Int, idx: Int, m: Int, dst: Int) raises:
        self._ph0()
        gather_rows_enqueue(self.ctx, self._fp(src), d, self._ip(idx), m, self._fp(dst))  # x_cluster/kpp_device.mojo
        self._ph1("gather_rows")

    def kmeans_rows(
        mut self, sub: Int, x: List[Float32], rows: List[Int], d: Int, k: Int, max_iter: Int,
        tol: Float64, seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32],
        mut labels: List[Int32],
    ) raises -> Float64:
        self._ph0()
        var n = len(rows)
        centers = List[Float32](length=k * d, fill=Float32(0))
        # UInt32 labels straight into the Int32 list's words (labels < 2^31)
        labels = List[Int32](length=n, fill=Int32(0))
        var r = kmeans_fit_rows(
            self.ctx, self.f[sub], MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(x.unsafe_ptr())), rows, d, k,
            centers.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            labels.unsafe_ptr().unsafe_bitcast[UInt32]().unsafe_origin_cast[MutUntrackedOrigin](),
            max_iter=max_iter, tol=tol, seed=seed, n_init=n_init, init=init, metric=METRIC_L2_EXPANDED,
        )
        _ = x[0]
        _ = rows[0]
        self._ph1("kmeans")
        return r.inertia

    def kmeans_sub(
        mut self, sub: Int, m: Int, d: Int, k: Int, max_iter: Int, tol: Float64, seed: UInt64, n_init: Int,
        init: Int, mut centers: List[Float32], mut labels: DeviceBuffer[DType.uint32],
    ) raises -> Float64:
        """`kmeans_rows` on the m gathered rows of slot `sub` with the labels
        left on the device in `labels` (m words): the same fit, so the same
        words (lane cpu3-core: the FAST bisecting split)."""
        self._ph0()
        centers = List[Float32](length=k * d, fill=Float32(0))
        var r = kmeans_fit_rows_resident(
            self.ctx, self.f[sub], m, d, k, centers.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), labels,
            max_iter=max_iter, tol=tol, seed=seed, n_init=n_init, init=init, metric=METRIC_L2_EXPANDED,
        )
        self._ph1("kmeans")
        return r.inertia

    def shrink(mut self, slot: Int) raises:
        self.f[slot] = self.ctx.enqueue_create_buffer[DType.float32](1)

    def empty(mut self, n: Int) raises -> Int:
        self.f.append(self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1))
        return len(self.f) - 1

    def lend(mut self, address: Int, n: Int, there: Bool) raises -> Int:
        self._ph0()
        if there or n <= 0 or n >= _PUT_SYNC_MIN:
            # the lent words' view, or `put`'s one upload of a large array, from the caller's own words
            self.f.append(lent_words[DType.float32](self.ctx, address, n, there))
            if n >= _PUT_SYNC_MIN and not there:
                self._sync()
        else:  # a small array: one host copy where there were two
            var buf = self.ctx.enqueue_create_buffer[DType.float32](n)
            self.pend_f.append(read_f32(address, n))
            self.ctx.enqueue_copy(dst_buf=buf, src_ptr=self.pend_f[len(self.pend_f) - 1].unsafe_ptr())
            self.f.append(buf^)
        self._ph1("lend")
        return len(self.f) - 1

    def lend_i(mut self, address: Int, n: Int, there: Bool) raises -> Int:
        self._ph0()
        if there or n <= 0 or n >= _PUT_SYNC_MIN:
            self.i.append(lent_words[DType.int32](self.ctx, address, n, there))
            if n >= _PUT_SYNC_MIN and not there:
                self._sync()
        else:
            var buf = self.ctx.enqueue_create_buffer[DType.int32](n)
            self.pend_i.append(read_i32(address, n))
            self.ctx.enqueue_copy(dst_buf=buf, src_ptr=self.pend_i[len(self.pend_i) - 1].unsafe_ptr())
            self.i.append(buf^)
        self._ph1("lend_i")
        return len(self.i) - 1

    def at(mut self, slot: Int) -> Int:
        return Int(self.f[slot].unsafe_ptr())

    def at_i(mut self, slot: Int) -> Int:
        return Int(self.i[slot].unsafe_ptr())

    def gauss_q(mut self, x: Int, n: Int, d: Int, means: Int, pchol: Int, kc: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_gauss_q_kernel](
            self._fp(x), Int32(n), Int32(d), self._fp(means), self._fp(pchol), Int32(kc), self._fp(dst),
            grid_dim=_grid(n * kc), block_dim=TPB,
        )
        self._ph1("gauss_q")

    def resp(mut self, q: Int, c: Int, n: Int, kc: Int, lpn: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_resp_kernel](
            self._fp(q), self._fp(c), Int32(n), Int32(kc), self._fp(lpn), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("resp")

    def exp(mut self, src: Int, dst: Int, n: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_exp_kernel](
            self._fp(src), self._fp(dst), Int32(n), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("exp")

    # ---------------------------------------------------------------- Harmony (lane sc-stats-1, 2026-11-28)
    # Each primitive is one kernel of x_cluster/harmony_kernels.mojo over its cells (hm_solve: two); a sum over the
    # cells is a part kernel into the `parts` slot and a fold kernel (`hm_parts`, the host column's chunks).

    def hm_codes(mut self, raw: Int, offsets: Int, n: Int, c: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[hm_codes_kernel](
            self._ip(raw), self._ip(offsets), Int32(n), Int32(c), self._ip(dst), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("hm_codes")

    def hm_rownorm(mut self, src: Int, n: Int, d: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[hm_rownorm_kernel](
            self._fp(src), self._fp(dst), Int32(n), Int32(d), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("hm_rownorm")

    def hm_counts(mut self, codes: Int, n: Int, c: Int, nb: Int, dst: Int, parts: Int) raises:
        self._ph0()
        var np = hm_parts(n, nb)
        self.ctx.enqueue_function[hm_count_part_kernel](
            self._ip(codes), Int32(n), Int32(c), Int32(nb), Int32(np), self._fp(parts), grid_dim=_grid(np * nb),
            block_dim=TPB,
        )
        self.ctx.enqueue_function[hm_count_fold_kernel](
            self._fp(parts), Int32(nb), Int32(np), self._fp(dst), grid_dim=_grid(nb), block_dim=TPB,
        )
        self._ph1("hm_counts")

    def hm_scale(mut self, dist: Int, n: Int, k: Int, sigma: Float32, dst: Int, normalize: Bool) raises:
        self._ph0()
        self.ctx.enqueue_function[hm_scale_kernel](
            self._fp(dist), Int32(n), Int32(k), sigma, self._fp(dst), Int32(1 if normalize else 0),
            grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("hm_scale")

    def hm_eo(
        mut self, r: Int, codes: Int, pr: Int, n: Int, k: Int, c: Int, nb: Int, e: Int, o: Int, parts: Int
    ) raises:
        self._ph0()
        var np = hm_parts(n, k * nb)
        self.ctx.enqueue_function[hm_eo_part_kernel](
            self._fp(r), self._ip(codes), Int32(n), Int32(k), Int32(c), Int32(nb), Int64(1), Int64(0), Int32(0),
            Int32(n), Int32(np), self._fp(parts), grid_dim=_grid(np * k * nb), block_dim=TPB,
        )
        self.ctx.enqueue_function[hm_eo_fold_kernel](
            self._fp(parts), self._fp(pr), Int32(k), Int32(nb), Int32(np), self._fp(e), self._fp(o),
            grid_dim=_grid(k * nb), block_dim=TPB,
        )
        self._ph1("hm_eo")

    def hm_block_eo(
        mut self, r: Int, codes: Int, pr: Int, n: Int, k: Int, c: Int, nb: Int, a: Int, c0: Int, lo: Int, hi: Int,
        sign: Float32, e: Int, o: Int, parts: Int,
    ) raises:
        self._ph0()
        var np = hm_parts(hi - lo, k * nb)
        self.ctx.enqueue_function[hm_eo_part_kernel](
            self._fp(r), self._ip(codes), Int32(n), Int32(k), Int32(c), Int32(nb), Int64(a), Int64(c0), Int32(lo),
            Int32(hi), Int32(np), self._fp(parts), grid_dim=_grid(np * k * nb), block_dim=TPB,
        )
        self.ctx.enqueue_function[hm_block_eo_fold_kernel](
            self._fp(parts), self._fp(pr), Int32(k), Int32(nb), Int32(np), sign, self._fp(e), self._fp(o),
            grid_dim=_grid(k * nb), block_dim=TPB,
        )
        self._ph1("hm_block_eo")

    def hm_block_r(
        mut self, sd: Int, e: Int, o: Int, codes: Int, theta: Int, n: Int, k: Int, c: Int, nb: Int, a: Int,
        c0: Int, lo: Int, hi: Int, r: Int,
    ) raises:
        self._ph0()
        self.ctx.enqueue_function[hm_block_r_kernel](
            self._fp(sd), self._fp(e), self._fp(o), self._ip(codes), self._fp(theta), Int32(n), Int32(k), Int32(c),
            Int32(nb), Int64(a), Int64(c0), Int32(lo), Int32(hi), self._fp(r), grid_dim=_grid(hi - lo),
            block_dim=TPB,
        )
        self._ph1("hm_block_r")

    def hm_objective_cells(
        mut self, r: Int, dist: Int, e: Int, o: Int, codes: Int, theta: Int, n: Int, k: Int, c: Int, nb: Int,
        sigma: Float32, dst: Int,
    ) raises:
        self._ph0()
        self.ctx.enqueue_function[hm_objective_kernel](
            self._fp(r), self._fp(dist), self._fp(e), self._fp(o), self._ip(codes), self._fp(theta), Int32(n),
            Int32(k), Int32(c), Int32(nb), sigma, self._fp(dst), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("hm_objective_cells")

    def hm_ridge(
        mut self, r: Int, z: Int, codes: Int, lamb: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, am: Int,
        rhs: Int, parts: Int,
    ) raises:
        self._ph0()
        # one parts slot for both systems: the stream runs the four launches in order
        var npa = hm_parts(n, k * b1 * b1)
        self.ctx.enqueue_function[hm_ridge_a_part_kernel](
            self._fp(r), self._ip(codes), Int32(n), Int32(k), Int32(c), Int32(b1), Int32(npa), self._fp(parts),
            grid_dim=_grid(npa * k * b1 * b1), block_dim=TPB,
        )
        self.ctx.enqueue_function[hm_ridge_a_fold_kernel](
            self._fp(parts), self._fp(lamb), Int32(k), Int32(b1), Int32(npa), self._fp(am),
            grid_dim=_grid(k * b1 * b1), block_dim=TPB,
        )
        var npr = hm_parts(n, k * b1 * d)
        self.ctx.enqueue_function[hm_ridge_rhs_part_kernel](
            self._fp(r), self._fp(z), self._ip(codes), Int32(n), Int32(k), Int32(d), Int32(c), Int32(b1),
            Int32(npr), self._fp(parts), grid_dim=_grid(npr * k * b1 * d), block_dim=TPB,
        )
        self.ctx.enqueue_function[hm_ridge_rhs_fold_kernel](
            self._fp(parts), Int32(k), Int32(d), Int32(b1), Int32(npr), self._fp(rhs), grid_dim=_grid(k * b1 * d),
            block_dim=TPB,
        )
        self._ph1("hm_ridge")

    def hm_reference(mut self, codes: Int, reflev: Int, n: Int, c: Int, moe: Int, refc: Int) raises:
        # lane flowsom-1: a fit given reference values only
        self._ph0()
        self.ctx.enqueue_function[hm_reference_kernel](
            self._ip(codes), self._ip(reflev), Int32(n), Int32(c), self._ip(moe), self._ip(refc), grid_dim=_grid(n),
            block_dim=TPB,
        )
        self._ph1("hm_reference")

    def hm_ridge_ref(
        mut self, r: Int, z: Int, moe: Int, refc: Int, lamb: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, am: Int,
        rhs: Int, parts: Int,
    ) raises:
        # lane flowsom-1: `hm_ridge` with the reference design's part kernels (a fit given reference values only)
        self._ph0()
        var npa = hm_parts(n, k * b1 * b1)
        self.ctx.enqueue_function[hm_ridge_a_part_ref_kernel](
            self._fp(r), self._ip(moe), self._ip(refc), Int32(n), Int32(k), Int32(c), Int32(b1), Int32(npa),
            self._fp(parts), grid_dim=_grid(npa * k * b1 * b1), block_dim=TPB,
        )
        self.ctx.enqueue_function[hm_ridge_a_fold_kernel](
            self._fp(parts), self._fp(lamb), Int32(k), Int32(b1), Int32(npa), self._fp(am),
            grid_dim=_grid(k * b1 * b1), block_dim=TPB,
        )
        var npr = hm_parts(n, k * b1 * d)
        self.ctx.enqueue_function[hm_ridge_rhs_part_ref_kernel](
            self._fp(r), self._fp(z), self._ip(moe), self._ip(refc), Int32(n), Int32(k), Int32(d), Int32(c),
            Int32(b1), Int32(npr), self._fp(parts), grid_dim=_grid(npr * k * b1 * d), block_dim=TPB,
        )
        self.ctx.enqueue_function[hm_ridge_rhs_fold_kernel](
            self._fp(parts), Int32(k), Int32(d), Int32(b1), Int32(npr), self._fp(rhs), grid_dim=_grid(k * b1 * d),
            block_dim=TPB,
        )
        self._ph1("hm_ridge_ref")

    def hm_solve(mut self, am: Int, rhs: Int, k: Int, b1: Int, d: Int, w: Int, y: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[hm_chol_kernel](
            self._fp(am), Int32(k), Int32(b1), grid_dim=_grid(k), block_dim=TPB,
        )
        self.ctx.enqueue_function[hm_solve_kernel](
            self._fp(am), self._fp(rhs), Int32(k), Int32(b1), Int32(d), self._fp(w), self._fp(y),
            grid_dim=_grid(k * d), block_dim=TPB,
        )
        self._ph1("hm_solve")

    def hm_correct(
        mut self, z: Int, r: Int, w: Int, codes: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, dst: Int
    ) raises:
        self._ph0()
        self.ctx.enqueue_function[hm_correct_kernel](
            self._fp(z), self._fp(r), self._fp(w), self._ip(codes), Int32(n), Int32(k), Int32(d), Int32(c),
            Int32(b1), self._fp(dst), grid_dim=_grid(n * d), block_dim=TPB,
        )
        self._ph1("hm_correct")

    # ---------------------------------------------------------------- FlowSOM (lane flowsom-1, 2026-11-29)
    # Each primitive enqueues the kernels of x_cluster/flowsom_kernels.mojo over its cells; fs_online, fs_mst and
    # fs_pca_grid are one-block kernels over steps that are sequential by their algorithm. Only the FlowSOM driver
    # (x_cluster/flowsom.mojo) calls them.

    def fs_scale(mut self, src: Int, n: Int, d: Int, w: Int, divide: Bool, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[fs_scale_kernel](
            self._fp(src), Int32(d), self._fp(w), Int32(1 if divide else 0), self._fp(dst), Int32(n * d),
            grid_dim=_grid(n * d), block_dim=TPB,
        )
        self._ph1("fs_scale")

    def fs_grid(mut self, xdim: Int, m: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[fs_grid_kernel](
            Int32(xdim), Int32(m), self._fp(dst), grid_dim=_grid(m * m), block_dim=TPB,
        )
        self._ph1("fs_grid")

    def fs_online(
        mut self, x: Int, n: Int, d: Int, codes: Int, m: Int, nhbr: Int, distf: Int, gauss: Bool, s0: Int, s1: Int,
        niter: Int, seed: UInt64, a0: Float32, a1: Float32, r0: Float32, r1: Float32,
    ) raises:
        self._ph0()
        # the steps in launches of at most FS_ONLINE_STEPS (a long single launch can trip a display watchdog);
        # the stream runs them in order, so the steps are the one sequence
        var s = s0
        while s < s1:  # driver-loop: over launches of FS_ONLINE_STEPS steps (sizes only)
            var e = min(s1, s + FS_ONLINE_STEPS)
            self.ctx.enqueue_function[fs_online_kernel](
                self._fp(x), Int32(n), Int32(d), self._fp(codes), Int32(m), self._fp(nhbr), Int32(distf),
                Int32(1 if gauss else 0), Int64(s), Int64(e), Int64(niter), seed, a0, a1, r0, r1,
                grid_dim=1, block_dim=FS_TPB,
            )
            s = e
        self._ph1("fs_online")

    def fs_assign(
        mut self, x: Int, n: Int, d: Int, codes: Int, m: Int, distf: Int, labels: Int, dist: Int, report: Bool
    ) raises:
        self._ph0()
        self.ctx.enqueue_function[fs_assign_kernel](
            self._fp(x), Int32(n), Int32(d), self._fp(codes), Int32(m), Int32(distf), self._ip(labels),
            self._fp(dist), Int32(1 if report else 0), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("fs_assign")

    def fs_spread(mut self, x: Int, n: Int, d: Int, m: Int, first: Int, near: Int, picks: Int) raises:
        self._ph0()
        var nb = (n + FS_SPREAD_PER - 1) // FS_SPREAD_PER
        var part = self._keys(2 * nb)
        for s in range(m):  # driver-loop: over the picks (each one's rows depend on the one before)
            self.ctx.enqueue_function[fs_spread_kernel](
                self._fp(x), Int32(n), Int32(d), Int32(first), Int32(s), self._fp(near), part, Int32(nb),
                self._ip(picks), grid_dim=nb, block_dim=FS_TPB,
            )
        self._ph1("fs_spread")

    def fs_code_sums(mut self, x: Int, n: Int, d: Int, labels: Int, m: Int, sums: Int, parts: Int) raises:
        self._ph0()
        var np = fs_sums_chunks(n, m, d)
        var outs = m * (d + 1)
        self.ctx.enqueue_function[fs_sums_part_kernel](
            self._fp(x), Int32(n), Int32(d), self._ip(labels), Int32(m), Int32(np), self._fp(parts),
            grid_dim=_grid(np * (d + 1)), block_dim=TPB,
        )
        self.ctx.enqueue_function[fs_fold_kernel](
            self._fp(parts), Int32(outs), Int32(np), self._fp(sums), grid_dim=_grid(outs), block_dim=TPB,
        )
        self._ph1("fs_code_sums")

    def fs_batch(mut self, sums: Int, m: Int, d: Int, nhbr: Int, thr: Float32, gauss: Bool, codes: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[fs_batch_kernel](
            self._fp(sums), Int32(m), Int32(d), self._fp(nhbr), thr, Int32(1 if gauss else 0), self._fp(codes),
            grid_dim=_grid(m * d), block_dim=TPB,
        )
        self._ph1("fs_batch")

    def fs_moments(mut self, x: Int, n: Int, d: Int, mean: Int, cov: Int, parts: Int) raises:
        self._ph0()
        var npm = hm_parts(n, d)
        self.ctx.enqueue_function[fs_colsum_part_kernel](
            self._fp(x), Int32(n), Int32(d), Int32(npm), self._fp(parts), grid_dim=_grid(npm * d), block_dim=TPB,
        )
        self.ctx.enqueue_function[fs_scaled_fold_kernel](
            self._fp(parts), Int32(d), Int32(npm), Float32(n), self._fp(mean), grid_dim=_grid(d), block_dim=TPB,
        )
        var npc = hm_parts(n, d * d)
        self.ctx.enqueue_function[fs_cov_part_kernel](
            self._fp(x), Int32(n), Int32(d), self._fp(mean), Int32(npc), self._fp(parts),
            grid_dim=_grid(npc * d * d), block_dim=TPB,
        )
        self.ctx.enqueue_function[fs_scaled_fold_kernel](
            self._fp(parts), Int32(d * d), Int32(npc), Float32(n - 1), self._fp(cov), grid_dim=_grid(d * d),
            block_dim=TPB,
        )
        self._ph1("fs_moments")

    def fs_pca_grid(mut self, cov: Int, mean: Int, d: Int, xdim: Int, ydim: Int, work: Int, codes: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[fs_pca_kernel](
            self._fp(cov), self._fp(mean), Int32(d), Int32(xdim), Int32(ydim), self._fp(work), self._fp(codes),
            grid_dim=1, block_dim=FS_TPB,
        )
        self._ph1("fs_pca_grid")

    def fs_mst(mut self, codes: Int, m: Int, d: Int, parent: Int, order: Int, key: Int, intree: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[fs_mst_kernel](
            self._fp(codes), Int32(m), Int32(d), self._ip(parent), self._ip(order), self._fp(key), self._ip(intree),
            grid_dim=1, block_dim=FS_TPB,
        )
        self._ph1("fs_mst")

    def fs_hops(mut self, parent: Int, m: Int, depth: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[fs_depth_kernel](
            self._ip(parent), Int32(m), self._ip(depth), grid_dim=_grid(m), block_dim=TPB,
        )
        self.ctx.enqueue_function[fs_hops_kernel](
            self._ip(parent), self._ip(depth), Int32(m), self._fp(dst), grid_dim=_grid(m * m), block_dim=TPB,
        )
        self._ph1("fs_hops")

    def fs_consensus(
        mut self, codes: Int, m: Int, d: Int, reps: Int, ms: Int, k: Int, linkage: Int, seed: UInt64, cons: Int,
        dist: Int,
    ) raises:
        self._ph0()
        var idx = self.zeros_i(reps * ms)
        var pos = self.zeros_i(reps * m)
        var perm = self.zeros_i(reps * m)
        var lab = self.zeros_i(reps * ms)
        var dm = self.alloc(reps * ms * ms)
        var size = self.alloc(reps * ms)
        self.ctx.enqueue_function[fs_cc_sample_kernel](
            Int32(m), Int32(ms), Int32(reps), seed, self._ip(idx), self._ip(pos), self._ip(perm),
            grid_dim=_grid(reps), block_dim=TPB,
        )
        self.ctx.enqueue_function[fs_cc_dist_kernel](
            self._fp(codes), Int32(d), self._ip(idx), Int32(ms), Int32(reps), Int32(1 if linkage == LINK_WARD else 0),
            self._fp(dm), grid_dim=_grid(reps * ms * ms), block_dim=TPB,
        )
        # the Lance-Williams variant picked once per call (AGENTS.md part 6: no run-time formula code in a kernel);
        # any code but ward, complete and single is average, as the run-time choice this replaces had it
        if linkage == LINK_WARD:
            self.ctx.enqueue_function[fs_cc_merge_kernel[LINK_WARD]](
                self._fp(dm), Int32(ms), Int32(k), Int32(reps), self._ip(lab), self._fp(size), grid_dim=reps,
                block_dim=FS_TPB,
            )
        elif linkage == LINK_COMPLETE:
            self.ctx.enqueue_function[fs_cc_merge_kernel[LINK_COMPLETE]](
                self._fp(dm), Int32(ms), Int32(k), Int32(reps), self._ip(lab), self._fp(size), grid_dim=reps,
                block_dim=FS_TPB,
            )
        elif linkage == LINK_SINGLE:
            self.ctx.enqueue_function[fs_cc_merge_kernel[LINK_SINGLE]](
                self._fp(dm), Int32(ms), Int32(k), Int32(reps), self._ip(lab), self._fp(size), grid_dim=reps,
                block_dim=FS_TPB,
            )
        else:
            self.ctx.enqueue_function[fs_cc_merge_kernel[LINK_AVERAGE]](
                self._fp(dm), Int32(ms), Int32(k), Int32(reps), self._ip(lab), self._fp(size), grid_dim=reps,
                block_dim=FS_TPB,
            )
        self.ctx.enqueue_function[fs_cc_consensus_kernel](
            self._ip(pos), self._ip(lab), Int32(reps), Int32(ms), Int32(m), self._fp(cons), self._fp(dist),
            grid_dim=_grid(m * m), block_dim=TPB,
        )
        self._ph1("fs_consensus")

    def fs_gather_i(mut self, src: Int, idx: Int, n: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[fs_gather_kernel](
            self._ip(src), self._ip(idx), Int32(n), self._ip(dst), grid_dim=_grid(n), block_dim=TPB,
        )
        self._ph1("fs_gather_i")

    def argmax_rows(mut self, src: Int, n: Int, kc: Int, labels: Int) raises:
        self._ph0()
        if n > 0 and kc > 0:
            self.ctx.enqueue_function[_argmax_kernel](
                self._fp(src), Int32(n), Int32(kc), self._ip(labels), grid_dim=_grid(n), block_dim=TPB,
            )
        self._ph1("argmax_rows")

    def moments(
        mut self, resp: Int, x: Int, n: Int, d: Int, kc: Int, reg: Float32, nk: Int, means: Int, cov: Int
    ) raises:
        self._ph0()
        if kc <= 0:
            self._ph1("moments")
            return
        # DEVIATION 5110 (revised 2026-09-29): under IDENTICAL the means and
        # covariances fold the sample axis through the identical GEMM, as
        # `mixture/` does (x_cluster/host/moments_gemm.mojo says why)
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            self._moments_gemm(resp, x, n, d, kc, reg, nk, means, cov)
            self._ph1("moments")
            return
        # Lane cluster2 (lane/apple-fast-cluster2, 2026-10-02), FAST + Apple,
        # `-D MOJOLEARN_BGMM_FAST_MOMENTS_GEMM=1` (BGMM_FAST_MOMENTS_GEMM):
        # past MOM_MAX_D features
        # (Istella-S: 200) FAST fell through every grid path below to the
        # three ONE-THREAD-PER-CELL kernels (`_nk_kernel`, `_xk_kernel`,
        # `_cov_kernel`: kc d^2 threads each walking all n rows, n kc d^2 =
        # 3e10 dependent loads an iteration at 100,000 x 200 x 8). The
        # IDENTICAL column's `_moments_gemm` (resp^T X and the kc centered
        # Grams through `identical_gemm_into`, whose FAST arm is the vendor
        # GEMM) is taken instead: the same addends, the GEMM's fold order.
        comptime if BGMM_FAST_MOMENTS_GEMM:
            if d > MOM_MAX_D:
                self._moments_gemm(resp, x, n, d, kc, reg, nk, means, cov)
                self._ph1("moments")
                return
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
            if d <= MOM_MAX_D and n > 0:
                var S = (n + MOMF_ROWS - 1) // MOMF_ROWS
                var need = kc * S * (d * d if d * d > d + 1 else d + 1)
                if need > self.mpart_n:
                    self.mpart = self.ctx.enqueue_create_buffer[DType.float32](need)
                    self.mpart_n = need
                var pp = self.mpart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                for cp in range(2):
                    var nch = d + 1 if cp == 0 else d * d
                    self.ctx.enqueue_function[_momf_partial_kernel](
                        self._fp(resp), self._fp(x), Int32(n), Int32(d), Int32(kc), self._fp(means), pp,
                        Int32(S), Int32(cp), grid_dim=kc * S, block_dim=MOM_TPB,
                    )
                    self.ctx.enqueue_function[_momf_final_kernel](
                        pp, Int32(S), Int32(d), Int32(kc), reg, self._fp(nk), self._fp(means), self._fp(cov),
                        Int32(cp), grid_dim=_grid(kc * nch), block_dim=TPB,
                    )
                self._ph1("moments")
                return
        if d <= MOM_MAX_D:
            self.ctx.enqueue_function[_moments_pass_kernel](
                self._fp(resp), self._fp(x), Int32(n), Int32(d), Int32(kc), reg, self._fp(nk), self._fp(means),
                self._fp(cov), Int32(0), grid_dim=kc, block_dim=MOM_TPB,
            )
            var g_per_k = (d * d + MOM_COV_CPB - 1) // MOM_COV_CPB
            self.ctx.enqueue_function[_moments_pass_kernel](
                self._fp(resp), self._fp(x), Int32(n), Int32(d), Int32(kc), reg, self._fp(nk), self._fp(means),
                self._fp(cov), Int32(1), grid_dim=kc * g_per_k, block_dim=MOM_TPB,
            )
            self._ph1("moments")
            return
        self.ctx.enqueue_function[_nk_kernel](
            self._fp(resp), Int32(n), Int32(kc), self._fp(nk), grid_dim=_grid(kc), block_dim=TPB,
        )
        self.ctx.enqueue_function[_xk_kernel](
            self._fp(resp), self._fp(x), Int32(n), Int32(d), Int32(kc), self._fp(nk), self._fp(means),
            grid_dim=_grid(kc * d), block_dim=TPB,
        )
        self.ctx.enqueue_function[_cov_kernel](
            self._fp(resp), self._fp(x), Int32(n), Int32(d), Int32(kc), self._fp(means), self._fp(nk), reg,
            self._fp(cov), grid_dim=_grid(kc * d * d), block_dim=TPB,
        )
        self._ph1("moments")

    def _moments_gemm(
        mut self, resp: Int, x: Int, n: Int, d: Int, kc: Int, reg: Float32, nk: Int, means: Int, cov: Int
    ) raises:
        """nk by its row-ascending chain; means = (resp^T . X) / nk and, per
        component, cov = ((resp * diff)^T . diff) / nk + reg on the diagonal,
        both products through `identical_gemm_into` at OP_TN
        (`mixture/checks/mstep.mojo`'s kernels around them)."""
        var wsn = identical_gemm_workspace_max_floats(kc, d, n)
        var w2 = identical_gemm_workspace_max_floats(d, d, n)
        if w2 > wsn:
            wsn = w2
        if wsn < 1:
            wsn = 1
        var rawn = kc * d if kc * d > d * d else d * d
        # C53 default OFF, source-only: four components share each input
        # load when eight centered/scaled planes fit the 16 MiB scratch
        # budget. Full-workload reach must record whether admission occurs.
        var c53_group = C53_BGMM_STATS and n*d <= (16*1024*1024)//(8*4)
        var nd = max(n*d,1)*(4 if c53_group else 1)
        var pooled = False
        comptime if IDN_BGMM_MOMENTS_POOL:
            pooled = True
        var nkn = 1
        comptime if IDN_BGMM_NK_LEVELS:
            nkn = gmm_nk_levels_floats(n, kc)
            if nkn < 1:
                nkn = 1
        if pooled:
            # the scratch lives in the ops object: grown (after a drain, the
            # stream may still hold the old buffers' pointers) only when a
            # call needs more, so an EM loop allocates once and never drains
            if rawn > self.mom_n[0] or wsn > self.mom_n[1] or nd > self.mom_n[2] or nkn > self.mom_n[3]:
                self.ctx.synchronize()
                if rawn > self.mom_n[0]:
                    self.mom_raw = self.ctx.enqueue_create_buffer[DType.float32](rawn)
                    self.mom_n[0] = rawn
                if wsn > self.mom_n[1]:
                    self.mom_ws = self.ctx.enqueue_create_buffer[DType.float32](wsn)
                    self.mom_n[1] = wsn
                if nd > self.mom_n[2]:
                    self.mom_diff = self.ctx.enqueue_create_buffer[DType.float32](nd)
                    self.mom_scaled = self.ctx.enqueue_create_buffer[DType.float32](nd)
                    self.mom_n[2] = nd
                if nkn > self.mom_n[3]:
                    self.mom_nk = self.ctx.enqueue_create_buffer[DType.float32](nkn)
                    self.mom_n[3] = nkn
        # handle copies when pooled (the same device memory as the fields)
        var raw: DeviceBuffer[DType.float32]
        var ws: DeviceBuffer[DType.float32]
        var diff: DeviceBuffer[DType.float32]
        var scaled: DeviceBuffer[DType.float32]
        var nks: DeviceBuffer[DType.float32]
        if pooled:
            raw = self.mom_raw.copy()
            ws = self.mom_ws.copy()
            diff = self.mom_diff.copy()
            scaled = self.mom_scaled.copy()
            nks = self.mom_nk.copy()
        else:
            raw = self.ctx.enqueue_create_buffer[DType.float32](rawn)
            ws = self.ctx.enqueue_create_buffer[DType.float32](wsn)
            diff = self.ctx.enqueue_create_buffer[DType.float32](nd)
            scaled = self.ctx.enqueue_create_buffer[DType.float32](nd)
            nks = self.ctx.enqueue_create_buffer[DType.float32](nkn)
        comptime if IDN_BGMM_NK_LEVELS:
            # `mixture/checks/mstep.mojo::gmm_nk_levels_launch`'s launches
            var pr = self._fp(resp)
            var pk = self._fp(nk)
            var psc = nks.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var ten_eps = Float32(1.1920929e-06)
            var grid_k = (kc + 255) // 256
            if n <= GMM_NK_CHUNK:
                self.ctx.enqueue_function[nk_finish_kernel](
                    pr, Int32(0), Int32(n), Int32(1), pk, Int32(kc), ten_eps, grid_dim=grid_k, block_dim=256,
                )
            else:
                var p1 = (n + GMM_NK_CHUNK - 1) // GMM_NK_CHUNK
                self.ctx.enqueue_function[nk_level1_kernel](
                    pr, psc, Int32(0), Int32(n), Int32(kc), grid_dim=(p1 * kc + 255) // 256, block_dim=256,
                )
                var src_off = 0
                var off = p1 * kc
                var cnt = p1
                while cnt > GMM_NK_CHUNK:
                    var pl = (cnt + GMM_NK_CHUNK - 1) // GMM_NK_CHUNK
                    self.ctx.enqueue_function[nk_level_kernel](
                        psc, Int32(src_off), Int32(off), Int32(cnt), Int32(kc),
                        grid_dim=(pl * kc + 255) // 256, block_dim=256,
                    )
                    src_off = off
                    off += pl * kc
                    cnt = pl
                self.ctx.enqueue_function[nk_finish_kernel](
                    psc, Int32(src_off), Int32(cnt), Int32(0), pk, Int32(kc), ten_eps, grid_dim=grid_k, block_dim=256,
                )
        else:
            self.ctx.enqueue_function[_nk_kernel](
                self._fp(resp), Int32(n), Int32(kc), self._fp(nk), grid_dim=_grid(kc), block_dim=TPB,
            )
        # handle copies: the same device memory as the slots
        var rb = self.f[resp].copy()
        var xb = self.f[x].copy()
        identical_gemm_into(self.ctx, raw, rb, xb, ws, kc, d, n, OP_TN)
        self.ctx.enqueue_function[means_divide_kernel](
            raw.unsafe_ptr(), self._fp(nk), self._fp(means), Int32(kc), Int32(d),
            grid_dim=_grid(kc * d), block_dim=TPB,
        )
        if c53_group:
            for first in range(0,kc,4):
                var count=min(4,kc-first)
                self.ctx.enqueue_function[center_pair_kernel[4]](self._fp(x),self._fp(means),self._fp(resp),diff.unsafe_ptr(),scaled.unsafe_ptr(),Int32(n),Int32(d),Int32(first),Int32(kc),Int32(count),grid_dim=_grid(n*d),block_dim=TPB)
                for local in range(count):
                    var ds=diff.create_sub_buffer[DType.float32](local*n*d,n*d)
                    var ss=scaled.create_sub_buffer[DType.float32](local*n*d,n*d)
                    identical_gemm_into(self.ctx,raw,ss,ds,ws,d,d,n,OP_TN)
                    self.ctx.enqueue_function[cov_finish_kernel](raw.unsafe_ptr(),self._fp(nk),self._fp(cov),Int32(d),Int32(first+local),reg,grid_dim=_grid(d*d),block_dim=TPB)
        else:
            for k in range(kc):
                self.ctx.enqueue_function[center_scale_kernel](
                    self._fp(x), self._fp(means), self._fp(resp), diff.unsafe_ptr(), scaled.unsafe_ptr(),
                    Int32(n), Int32(d), Int32(k), Int32(kc), grid_dim=_grid(n * d), block_dim=TPB,
                )
                identical_gemm_into(self.ctx, raw, scaled, diff, ws, d, d, n, OP_TN)
                self.ctx.enqueue_function[cov_finish_kernel](
                    raw.unsafe_ptr(), self._fp(nk), self._fp(cov), Int32(d), Int32(k), reg,
                    grid_dim=_grid(d * d), block_dim=TPB,
                )
            # the scratch buffers die with this call: drain first (pooled: they
            # are handles of the ops object's buffers, nothing dies)
        if not pooled:
            self.ctx.synchronize()
        _ = raw^
        _ = ws^
        _ = diff^
        _ = scaled^
        _ = nks^
        _ = rb^
        _ = xb^

    def pdist(
        mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, metric: Int, p: Float32, dst: Int
    ) raises:
        self._ph0()
        # lane w530-t3: the metric picks its compile-time instance once per launch
        var pa = self._fp(a)
        var pb = self._fp(b)
        var po = self._fp(dst)
        var grid = _grid(na * nb)
        if metric == METRIC_EUCLIDEAN:
            self.ctx.enqueue_function[_pdist_kernel[METRIC_EUCLIDEAN]](
                pa, Int32(na), pb, Int32(nb), Int32(d), p, po, grid_dim=grid, block_dim=TPB,
            )
        elif metric == METRIC_MANHATTAN:
            self.ctx.enqueue_function[_pdist_kernel[METRIC_MANHATTAN]](
                pa, Int32(na), pb, Int32(nb), Int32(d), p, po, grid_dim=grid, block_dim=TPB,
            )
        elif metric == METRIC_CHEBYSHEV:
            self.ctx.enqueue_function[_pdist_kernel[METRIC_CHEBYSHEV]](
                pa, Int32(na), pb, Int32(nb), Int32(d), p, po, grid_dim=grid, block_dim=TPB,
            )
        elif metric == METRIC_MINKOWSKI:
            self.ctx.enqueue_function[_pdist_kernel[METRIC_MINKOWSKI]](
                pa, Int32(na), pb, Int32(nb), Int32(d), p, po, grid_dim=grid, block_dim=TPB,
            )
        elif metric == METRIC_COSINE:
            self.ctx.enqueue_function[_pdist_kernel[METRIC_COSINE]](
                pa, Int32(na), pb, Int32(nb), Int32(d), p, po, grid_dim=grid, block_dim=TPB,
            )
        elif metric_pair_served(metric):
            comptime for code in range(METRIC_PAIR, METRIC_PAIR_END):  # the metric's kernel, chosen once per launch
                comptime if metric_pair_served(code):
                    if metric == code:
                        self.ctx.enqueue_function[_pdist_kernel[code]](
                            pa, Int32(na), pb, Int32(nb), Int32(d), p, po, grid_dim=grid, block_dim=TPB,
                        )
        else:
            raise Error("RuntimeError: x_cluster pdist: unknown metric " + String(metric))
        self._ph1("pdist")

    def nearest_mask(mut self, ds: Int, n: Int, k: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_nearest_mask_kernel](
            self._fp(ds), Int32(n), Int32(k), self._fp(dst), grid_dim=pgrid(n), block_dim=PTPB,
        )
        self._ph1("nearest_mask")

    def spectral_discretize(
        mut self, x_word: Int, n: Int, k: Int, seed: UInt64, max_svd_restarts: Int, n_iter_max: Int,
        mut n_iter: Int, labels_there: Int,
    ) raises -> List[Int32]:
        return discretize_df64_device(self.ctx, x_word, n, k, seed, max_svd_restarts, n_iter_max, n_iter, labels_there)

    def spectral_cluster_qr(mut self, x_word: Int, n: Int, k: Int, labels_there: Int) raises -> List[Int32]:
        return cluster_qr_df64_device(self.ctx, x_word, n, k, labels_there)

    def fast_device(self) -> Bool:
        return GLOBAL_NUMERIC_MODE == NUMERIC_FAST

    def kth_flat(mut self, m: Int, n: Int, k: Int) raises -> Float32:
        self._ph0()
        var per = KF_TPB * KF_VPT
        var n_blocks = (n + per - 1) // per
        if n_blocks < 1:
            n_blocks = 1
        var part = self.ctx.enqueue_create_buffer[DType.int32](n_blocks * 256)
        var hist = self.ctx.enqueue_create_buffer[DType.int32](256)
        var pp = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var hp = hist.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var prefix = UInt32(0)
        var rem = k
        var short = False
        for step in range(4):
            var shift = 24 - 8 * step
            self.ctx.enqueue_function[_kthf_hist_kernel](
                self._fp(m), Int32(n), Int32(Int(prefix)), Int32(shift), Int32(1 if step == 0 else 0), pp,
                grid_dim=n_blocks, block_dim=KF_TPB,
            )
            self.ctx.enqueue_function[_kthf_sum_kernel](pp, Int32(n_blocks), hp, grid_dim=1, block_dim=256)
            var h = List[Int32](length=256, fill=Int32(0))
            self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=hist)
            self._sync()
            var acc = 0
            var chosen = -1
            for b in range(256):
                var c = Int(h[b])
                if acc + c >= rem:
                    chosen = b
                    break
                acc += c
            if chosen < 0:
                short = True
                chosen = 255
            prefix = prefix | (UInt32(chosen) << UInt32(shift))
            rem = rem - acc
        # the two buffers outlive every launch that holds their pointers
        _ = part^
        _ = hist^
        var r = prefix
        if short or r > UInt32(0x7F800000):
            r = UInt32(0x7F800000)
        self._ph1("kth_flat")
        return bitcast[DType.float32](r)

    def get_diag(mut self, slot: Int, n: Int) raises -> List[Float32]:
        self._ph0()
        var dbuf = self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        var dp = dbuf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var out = List[Float32](length=n, fill=Float32(0))
        if n > 0:
            self.ctx.enqueue_function[_diag_kernel](self._fp(slot), Int32(n), dp, grid_dim=_grid(n), block_dim=TPB)
            self.ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=dbuf)
        self._sync()
        _ = dbuf^
        self._ph1("get_diag")
        return out^

    def ap_a_split(mut self, r: Int, a: Int, n: Int, damping: Float32) raises:
        self._ph0()
        var n_tiles = (n + APF_TPB - 1) // APF_TPB
        var n_slices = (n + APF_ROWS - 1) // APF_ROWS
        var need = n_slices * n + n
        if need > self.mpart_n:
            self.mpart = self.ctx.enqueue_create_buffer[DType.float32](need)
            self.mpart_n = need
        # the slices' partial sums, then the n column sums, in the one scratch buffer
        var pp = self.mpart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cp = pp.unsafe_offset(n_slices * n)
        self.ctx.enqueue_function[_apf_part_kernel](
            self._fp(r), Int32(n), Int32(n_tiles), pp, grid_dim=n_slices * n_tiles, block_dim=APF_TPB,
        )
        self.ctx.enqueue_function[_apf_sum_kernel](pp, Int32(n), Int32(n_slices), cp, grid_dim=_grid(n), block_dim=TPB)
        self.ctx.enqueue_function[_apf_update_kernel](
            self._fp(r), self._fp(a), cp, Int32(n), Int32(n_tiles), damping, grid_dim=n * n_tiles, block_dim=APF_TPB,
        )
        self._ph1("ap_a_split")

    def dot_groups(mut self, a: Int, b: Int, n: Int, g: Int, parts: Int) raises:
        self._ph0()
        if n > 0 and g > 0:
            self.ctx.enqueue_function[_dot_groups_kernel](
                self._fp(a), self._fp(b), Int32(n), Int32(g), self._fp(parts),
                grid_dim=_grid((n + g - 1) // g), block_dim=TPB,
            )
        self._ph1("dot_groups")

    def loop_check_every(self, n: Int, k: Int, d: Int) -> Int:
        return em_loop_check_every(n, k, d)

    def agglo_on_device(self) -> Bool:
        return True

    def agglo_mirror(mut self, x: Int, n: Int, dst: Int, condensed: Bool, square: Bool) raises:
        if n * n > 2147483647:
            raise Error("AgglomerativeClustering: n * n exceeds the Int32 index bound")
        self._ph0()
        var bad = self.ctx.enqueue_create_buffer[DType.int32](2)
        self.ctx.enqueue_memset(bad, Int32(0))
        var pbad = bad.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cond = Int32(1) if condensed else Int32(0)
        if square:
            self.ctx.enqueue_function[_agg_mirror_kernel[True]](
                self._fp(x), self._fp(dst), Int32(n), cond, pbad, grid_dim=_grid(n * n), block_dim=TPB,
            )
        else:
            self.ctx.enqueue_function[_agg_mirror_kernel[False]](
                self._fp(x), self._fp(dst), Int32(n), cond, pbad, grid_dim=_grid(n * n), block_dim=TPB,
            )
        var h = List[Int32](length=2, fill=Int32(0))
        self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=bad)
        self._sync()
        _ = bad^
        self._ph1("agglo_mirror")
        if h[0] != 0:
            raise Error(AGGLO_DISTANCE_TEXT)
        if h[1] != 0:
            raise Error(AGGLO_SQUARE_TEXT)

    def agglo_merge(
        mut self, dm: Int, adj: Int, n: Int, linkage: Int, n_merges: Int, mut children: List[Int32],
        mut dist: List[Float32], ch_slot: Int, h_slot: Int,
    ) raises:
        if n * n > 2147483647:
            raise Error("AgglomerativeClustering: n * n exceeds the Int32 index bound")
        self._ph0()
        var ctx = self.ctx.copy()
        var live = ctx.enqueue_create_buffer[DType.int32](n)
        var nn = ctx.enqueue_create_buffer[DType.int32](n)
        var node = ctx.enqueue_create_buffer[DType.int32](n)
        var lst = ctx.enqueue_create_buffer[DType.int32](n)
        var st = ctx.enqueue_create_buffer[DType.int32](4)
        ctx.enqueue_memset(st, Int32(0))
        var md = ctx.enqueue_create_buffer[DType.float32](n)
        var sz = ctx.enqueue_create_buffer[DType.float32](n)
        var stf = ctx.enqueue_create_buffer[DType.float32](3)
        var kept = ch_slot >= 0  # the merges stay in the caller's slots
        var nch = 1 if kept else max(2 * n_merges, 1)
        var ndv = 1 if kept else max(n_merges, 1)
        var ch = ctx.enqueue_create_buffer[DType.int32](nch)
        var dv = ctx.enqueue_create_buffer[DType.float32](ndv)
        var nb = (n + AGG_PER - 1) // AGG_PER
        var part = ctx.enqueue_create_buffer[DType.uint64](nb)
        var p_live = live.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_nn = nn.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_node = node.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_lst = lst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_st = st.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_md = md.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_sz = sz.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_stf = stf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_ch = ch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_dv = dv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if kept:
            p_ch = self._ip(ch_slot)
            p_dv = self._fp(h_slot)
        var p_part = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_dm = self._fp(dm)
        var con = Int32(1) if adj >= 0 else Int32(0)
        var p_adj = self._ip(adj) if adj >= 0 else p_lst
        var rb = n if n < AGG_RESCAN_BLOCKS else AGG_RESCAN_BLOCKS
        ctx.enqueue_function[_agg_init_kernel](
            p_live, p_nn, p_md, p_sz, p_node, p_lst, p_st, Int32(n), grid_dim=_grid(n), block_dim=TPB,
        )
        # every row's first nearest partner: the rescan of the full list
        ctx.enqueue_function[_agg_rescan_kernel](
            p_dm, p_live, p_nn, p_md, Int32(n), p_st, p_lst, p_adj, con, grid_dim=rb, block_dim=AGG_TPB,
        )
        for step in range(n_merges):
            ctx.enqueue_function[_agg_argmin_part_kernel](
                p_md,p_nn,p_live,Int32(n),p_part,p_st,grid_dim=nb,block_dim=AGG_TPB,
            )
            _agg_lw_enqueue(linkage, ctx, p_part, nb, p_dm, p_nn, p_live, p_sz, n, p_st, p_stf, p_adj, con)
            ctx.enqueue_function[_agg_flag_kernel](
                p_dm, p_live, p_nn, p_md, p_sz, p_node, Int32(n), Int32(step), Int32(linkage), p_ch, p_dv,
                p_st, p_stf, p_lst, p_adj, con, grid_dim=_grid(n), block_dim=TPB,
            )
            ctx.enqueue_function[_agg_rescan_kernel](
                p_dm, p_live, p_nn, p_md, Int32(n), p_st, p_lst, p_adj, con, grid_dim=rb, block_dim=AGG_TPB,
            )
        var h_st = List[Int32](length=4, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=h_st.unsafe_ptr(), src_buf=st)
        if not kept:
            children = List[Int32](length=nch, fill=Int32(0))
            dist = List[Float32](length=ndv, fill=Float32(0))
            ctx.enqueue_copy(dst_ptr=children.unsafe_ptr(), src_buf=ch)
            ctx.enqueue_copy(dst_ptr=dist.unsafe_ptr(), src_buf=dv)
        self._sync()
        _ = live^
        _ = nn^
        _ = node^
        _ = lst^
        _ = st^
        _ = md^
        _ = sz^
        _ = stf^
        _ = ch^
        _ = dv^
        _ = part^
        self._ph1("agglo_merge")
        if h_st[3] != 0:
            raise Error("AgglomerativeClustering: no connected pair is left to merge")
        if not kept:
            children.resize(2 * n_merges, Int32(0))
            dist.resize(n_merges, Float32(0))

    def single_walk(mut self, dm: Int, n: Int, mut order: List[Int32], mut step: List[Float32]) raises:
        self._ph0()
        var ctx = self.ctx.copy()
        var nb = (n + AGG_PER - 1) // AGG_PER
        var best = ctx.enqueue_create_buffer[DType.float32](n)
        var seen = ctx.enqueue_create_buffer[DType.int32](n)
        var visited = ctx.enqueue_create_buffer[DType.int32](n)
        var reached = ctx.enqueue_create_buffer[DType.float32](n)
        var part = ctx.enqueue_create_buffer[DType.uint64](2 * nb)
        var p_best = best.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_seen = seen.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_visited = visited.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_reached = reached.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_part = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var p_dm = self._fp(dm)
        for s in range(n):  # driver-loop: over the walk's steps (one launch each, no host step between two)
            ctx.enqueue_function[_single_walk_kernel](
                p_dm, p_best, p_seen, p_visited, p_reached, p_part, Int32(n), Int32(nb), Int32(s),
                grid_dim=nb, block_dim=AGG_TPB,
            )
        order = List[Int32](length=n, fill=Int32(0))
        step = List[Float32](length=n, fill=Float32(0))
        ctx.enqueue_copy(dst_ptr=order.unsafe_ptr(), src_buf=visited)
        ctx.enqueue_copy(dst_ptr=step.unsafe_ptr(), src_buf=reached)
        self._sync()
        step.resize(n - 1, Float32(0))
        _ = best^
        _ = seen^
        _ = visited^
        _ = reached^
        _ = part^
        self._ph1("single_walk")

    def alloc(mut self, n: Int) raises -> Int:
        self._ph0()
        var buf = self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        self.f.append(buf^)
        self._ph1("alloc")
        return len(self.f) - 1

    def optics_order_fast(
        mut self, dm: Int, core: Int, n: Int, max_eps: Float32, ordering: Int, reach: Int, pred: Int, proc: Int
    ) raises:
        self._ph0()
        comptime if OPTICS_FAST_DEVICE_ORDER:
            var nb = (n + OPT_ORD_PER - 1) // OPT_ORD_PER
            if nb < 1:
                nb = 1
            var part = self.ctx.enqueue_create_buffer[DType.uint64](2 * nb)
            var p_part = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            # step -1 initialises and scans; steps 0 .. n-1 pick, relax, scan
            for s in range(-1, n):
                self.ctx.enqueue_function[_optics_step_kernel](
                    self._fp(dm), self._fp(core), Int32(n), max_eps, self._ip(ordering), self._fp(reach),
                    self._ip(pred), self._ip(proc), p_part, Int32(nb), Int32(s), grid_dim=nb, block_dim=OPT_ORD_TPB,
                )
            # one wait per fit, after the whole loop: the driver reads the
            # ordering next anyway, and the partials buffer goes out of scope
            self.ctx.synchronize()
            _ = part^
        else:
            raise Error("x_cluster: optics_order is the FAST Apple device path (MOJOLEARN_OPTICS_FAST_DEVICE_ORDER)")
        self._ph1("optics_order")

    def minibatch_fast(
        mut self, xs: Int, n: Int, d: Int, k: Int, batch: Int, n_steps: Int, max_no_improvement: Int,
        ratio: Float64, seed: UInt64, mut rng: SplitMix64, mut c: List[Float32], mut w: List[Float32],
        mut steps_done: Int, tol: Float64, cum: Int,
    ) raises -> Bool:
        # lane/apple-fast-cluster (2026-10-02), FAST on Apple only, ON by
        # default (MINIBATCH_FAST_DEV); the driver (x_cluster/minibatch.mojo) asks
        # under the same flag
        comptime if MINIBATCH_FAST_DEV:
            from x_cluster.minibatch_fast import minibatch_fast_steps
            self._ph0()
            # (unit weights: one word the steps never read, as n_cum is 0)
            var table = cum if cum >= 0 else self.zeros_i(1)
            var took = minibatch_fast_steps(
                self.ctx, self._fp(xs), n, d, k, batch, n_steps, max_no_improvement, ratio, seed, rng, c, w,
                steps_done, tol, self._ip(table), n if cum >= 0 else 0,
            )
            self._ph1("minibatch_fast")
            return took
        return False

    def mb_cum_weights(mut self, w: Int, n: Int, cum: Int) raises -> Float64:
        self._ph0()
        var above = List[Int]()  # the slots of the levels over the rows, lowest first
        var sizes: List[Int] = [n]
        while sizes[len(sizes) - 1] > MB_CUM_RUN:  # driver-loop: over the levels (log_1024 n)
            sizes.append(mb_cum_runs(sizes[len(sizes) - 1]))
            above.append(self.zeros_i(2 * sizes[len(sizes) - 1]))
        var flag = self.zeros_i(3)
        for level in range(len(sizes)):  # driver-loop: over the levels, up
            var runs = mb_cum_runs(sizes[level])
            if level == 0:
                self.ctx.enqueue_function[_mb_cum_run_kernel[True]](
                    self._fp(w), self._ip(cum), Int32(0), self._ip(cum), Int32(n), self._ip(flag),
                    grid_dim=_grid(runs), block_dim=TPB,
                )
            else:
                var under = cum if level == 1 else above[level - 2]
                self.ctx.enqueue_function[_mb_cum_run_kernel[False]](
                    self._fp(w), self._ip(under), Int32(sizes[level - 1]), self._ip(above[level - 1]),
                    Int32(sizes[level]), self._ip(flag), grid_dim=_grid(runs), block_dim=TPB,
                )
        for back in range(1, len(sizes)):  # driver-loop: over the levels, down
            var level = len(sizes) - 1 - back
            self.ctx.enqueue_function[_mb_cum_base_kernel](
                self._ip(cum if level == 0 else above[level - 1]), self._ip(above[level]), Int32(sizes[level]),
                grid_dim=_grid(sizes[level] - MB_CUM_RUN), block_dim=TPB,
            )
        # the total beside the flag, on the device: one read of three words
        var end = self.i[cum].create_sub_buffer[DType.int32](2 * (n - 1), 2)
        var beside = self.i[flag].create_sub_buffer[DType.int32](1, 2)
        self.ctx.enqueue_copy(dst_buf=beside, src_buf=end)
        var said = self.get_i(flag, 3)
        _ = end^  # read and written by the copy the wait above ended
        _ = beside^
        self._ph1("mb_cum_weights")
        if said[0] != Int32(0):
            return -1.0
        return bitcast[DType.float64](
            UInt64(bitcast[DType.uint32](said[1])) | (UInt64(bitcast[DType.uint32](said[2])) << 32))

    def mb_zero_at(mut self, w: Int, idx: Int, m: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_mb_zero_at_kernel](self._fp(w), self._ip(idx), Int32(m), grid_dim=_grid(m),
                                                      block_dim=TPB)
        self._ph1("mb_zero_at")

    def set_i(mut self, slot: Int, v: List[Int32]) raises:
        self._ph0()
        var n = len(v)
        if n == 0:
            self._ph1("set_i")
            return
        var view = self.i[slot].create_sub_buffer[DType.int32](0, n)
        self.pend_i.append(v.copy())
        self.ctx.enqueue_copy(dst_buf=view, src_ptr=self.pend_i[len(self.pend_i) - 1].unsafe_ptr())
        self._ph1("set_i")

    def mb_assign(mut self, src: Int, d: Int, idx: Int, m: Int, c: Int, k: Int, labels: Int, dist: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[_mb_assign_kernel](
            self._fp(src), Int32(d), self._ip(idx), Int32(m), self._fp(c), Int32(k), self._ip(labels),
            self._fp(dist), self._fp(dst), grid_dim=_grid(m), block_dim=TPB,
        )
        self._ph1("mb_assign")

    def mb_update(mut self, b: Int, batch: Int, labels: Int, c: Int, w: Int, k: Int, d: Int, bw: Int) raises:
        self._ph0()
        if bw >= 0:
            self._mb_update_enqueue[True](b, batch, labels, c, w, k, d, bw)
        else:
            self._mb_update_enqueue[False](b, batch, labels, c, w, k, d, b)  # (unit weights: the last slot is not read)
        self._ph1("mb_update")

    def _mb_update_enqueue[WEIGHTED: Bool](
        mut self, b: Int, batch: Int, labels: Int, c: Int, w: Int, k: Int, d: Int, bw: Int
    ) raises:
        comptime if MB_BLOCK_FITS:
            self.ctx.enqueue_function[_mb_centers_block_kernel[WEIGHTED]](
                self._fp(b), Int32(batch), self._ip(labels), self._fp(c), self._fp(w), Int32(d), self._fp(bw),
                grid_dim=k, block_dim=MB_TPB,
            )
        else:
            self.ctx.enqueue_function[_mb_centers_kernel[WEIGHTED]](
                self._fp(b), Int32(batch), self._ip(labels), self._fp(c), self._fp(w), Int32(k), Int32(d),
                self._fp(bw), grid_dim=_grid(k * d), block_dim=TPB,
            )
            self.ctx.enqueue_function[_mb_counts_kernel[WEIGHTED]](
                Int32(batch), self._ip(labels), self._fp(w), Int32(k), self._fp(bw), grid_dim=_grid(k), block_dim=TPB,
            )

    def dist_sel(mut self, a: Int, n: Int, c: Int, d: Int, lab: Int, j: Int, dst: Int) raises:
        self._ph0()
        if n > 0:
            self.ctx.enqueue_function[_dist_sel_kernel](
                self._fp(a), Int32(n), self._fp(c), Int32(d), self._ip(lab), Int32(j), self._fp(dst),
                grid_dim=_grid(n), block_dim=TPB,
            )
        self._ph1("dist_sel")

    def mb_draw(mut self, idx: Int, m: Int, n: Int, state: UInt64) raises:
        self._ph0()
        self.ctx.enqueue_function[_mb_draw_kernel](
            self._ip(idx), Int32(m), Int32(n), state, grid_dim=_grid(m), block_dim=TPB,
        )
        self._ph1("mb_draw")

    def spread_squares(mut self, x: Int, n: Int, d: Int) raises -> List[Float32]:
        self._ph0()
        var held = List[DeviceBuffer[DType.float32]]()
        var squares = List[Float32]()
        spread_enqueue(self.ctx, self.f[x], n, d, held, squares)
        self._sync()
        _ = len(held)  # used by the launches the wait above ended
        self._ph1("spread_squares")
        return squares^

    def mb_wdraw(mut self, idx: Int, m: Int, cum: Int, n: Int, state: UInt64) raises:
        self._ph0()
        self.ctx.enqueue_function[_mb_wdraw_kernel](
            self._ip(idx), Int32(m), self._ip(cum), Int32(n), state, grid_dim=_grid(m), block_dim=TPB,
        )
        self._ph1("mb_wdraw")

    def fold_sqdiff_at(
        mut self, a: Int, a_off: Int, b: Int, b_off: Int, n: Int, dst: Int, off: Int, th: Int, tl: Int
    ) raises:
        self._ph0()
        self._fold_at2(FM_SQDIFF, self._fp(a).unsafe_offset(a_off), self._fp(b).unsafe_offset(b_off), n, dst, off, th, tl)
        self._ph1("fold_sqdiff_at")

    def fold_at(mut self, a: Int, n: Int, mode: Int, dst: Int, off: Int, th: Int, tl: Int) raises:
        self._ph0()
        var pa = self._fp(a)
        self._fold_at2(mode, pa, pa, n, dst, off, th, tl)
        self._ph1("fold_at")

    def _fold_at2(mut self, mode: Int, pa: FPtr, pb: FPtr, n: Int, dst: Int, off: Int, th: Int, tl: Int) raises:
        """`fold_at`'s levels over the element pair (pa[t], pb[t])."""
        var po = self._fp(dst)
        if n <= FOLD_CHUNK:
            # one chunk (or none): `_fold` allocates nothing
            self._fold(mode, pa, pb, pa, n, po, po.unsafe_offset(1), off)
        else:
            # `_fold`'s levels with the partials in the caller's two scratch
            # slots (level by level, each after the last) and no allocation
            var ph = self._fp(th)
            var pl = self._fp(tl)
            var nch = (n + FOLD_CHUNK - 1) // FOLD_CHUNK
            var md = mode
            var xa = pa
            var xb = pb
            var cnt = n
            var so = 0
            while nch > 1:
                self.ctx.enqueue_function[ff_chunk_kernel](
                    Int32(md), xa, xb, xa, Int32(cnt), ph.unsafe_offset(so), pl.unsafe_offset(so), Int32(0), grid_dim=nch, block_dim=RTPB,
                )
                md = FM_FF
                xa = ph.unsafe_offset(so)
                xb = pl.unsafe_offset(so)
                cnt = nch
                so += nch
                nch = (nch + FOLD_CHUNK - 1) // FOLD_CHUNK
            self.ctx.enqueue_function[ff_chunk_kernel](
                Int32(md), xa, xb, xa, Int32(cnt), po, po.unsafe_offset(1), Int32(off), grid_dim=1, block_dim=RTPB,
            )

    def copy_from(mut self, src: Int, off: Int, n: Int, dst: Int) raises:
        # C39 restore the accepted history state without a host round trip.
        if n > 0:
            self.ctx.enqueue_function[_copy_at_kernel](
                self._fp(src).unsafe_offset(off),Int32(n),self._fp(dst),Int32(0),grid_dim=_grid(n),block_dim=TPB,
            )

    def copy_at(mut self, src: Int, n: Int, dst: Int, off: Int) raises:
        self._ph0()
        if n > 0:
            self.ctx.enqueue_function[_copy_at_kernel](
                self._fp(src), Int32(n), self._fp(dst), Int32(off), grid_dim=_grid(n), block_dim=TPB,
            )
        self._ph1("copy_at")

    # ------------------------------------------------------------------
    # lane cgr2-cluster: the post-processing primitives on the device
    def _keys(mut self, n: Int) raises -> UPtr:
        """A new uninitialized 64-bit key buffer that lives as long as the ops."""
        self.u.append(self.ctx.enqueue_create_buffer[DType.uint64](n if n > 0 else 1))
        return self.u[len(self.u) - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def _int1(mut self, slot: Int) raises -> Int:
        """Read word 0 of an int slot (the device waits)."""
        var h = List[Int32](length=1, fill=Int32(0))
        self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=self.i[slot])
        self._sync()
        return Int(h[0])

    def _scan(mut self, flags: IPtr, n: Int) raises -> Tuple[Int, Int]:
        """The exclusive integer scan of n flags: (int slot of the prefix
        counts, int slot whose word 0 is the total). Enqueued only."""
        var nb = (n + SCAN_PER - 1) // SCAN_PER
        if nb < 1:
            nb = 1
        var part = self.zeros_i(nb)
        var out = self.zeros_i(n)
        var tot = self.zeros_i(1)
        self.ctx.enqueue_function[scan_part_kernel](flags, Int32(n), self._ip(part), grid_dim=nb, block_dim=RTPB)
        self.ctx.enqueue_function[scan_out_kernel](
            flags, Int32(n), self._ip(part), Int32(nb), self._ip(out), self._ip(tot), grid_dim=nb, block_dim=RTPB,
        )
        return (out, tot)

    def _flag_true(mut self, bad: Int) raises -> Bool:
        return self._int1(bad) != 0

    def _fold(mut self, mode: Int, pa: FPtr, pb: FPtr, pc: FPtr, n: Int, oh: FPtr, ol: FPtr, idx: Int) raises:
        """The float-float fold of n elements into oh/ol[idx], enqueued."""
        # lane w520-s3a: the schedule is x_cluster/kpp_device.mojo `ff_fold_enqueue` (KMeans's k-means++ runs it too);
        # its partial totals are slots of this value, as `alloc` made them
        ff_fold_enqueue(self.ctx, mode, pa, pb, pc, n, oh, ol, idx, self.f)

    def agglo_connect(
        mut self, edges: Int, n_edges: Int, n: Int, dm: Int, linkage: Int, adj: Int, edge_mode: Int
    ) raises -> Int:
        self._ph0()
        var bad = self.zeros_i(1)
        var pa = self._ip(adj)
        if n_edges > 0 and edge_mode != 0:
            # the dense matrix or the COO triples, filtered on the device
            # (lane apple-fast-py2mojo-cluster; Python built the pair list)
            self.ctx.enqueue_function[agc_edges_mode_kernel](
                self._fp(edges), Int32(n_edges), Int32(n), Int32(edge_mode), pa, self._ip(bad),
                grid_dim=pgrid(n_edges), block_dim=PTPB,
            )
        elif n_edges > 0:
            self.ctx.enqueue_function[agc_edges_kernel](
                self._fp(edges), Int32(n_edges), Int32(n), pa, self._ip(bad), grid_dim=pgrid(n_edges), block_dim=PTPB,
            )
        if self._flag_true(bad):
            raise Error("AgglomerativeClustering: a connectivity edge is outside [0, n)")
        # the components: min-label propagation to the fixed point
        var lab = self.zeros_i(n)
        self.ctx.enqueue_function[_iota_i_kernel](self._ip(lab), Int32(n), grid_dim=pgrid(n), block_dim=PTPB)
        var changed = self.zeros_i(1)
        while True:
            self.ctx.enqueue_function[agc_prop_kernel](
                pa, Int32(n), self._ip(lab), self._ip(changed), grid_dim=pgrid(n), block_dim=PTPB,
            )
            self.ctx.enqueue_memset(self.i[changed], Int32(0))
            self.ctx.enqueue_function[agc_prop_kernel](
                pa, Int32(n), self._ip(lab), self._ip(changed), grid_dim=pgrid(n), block_dim=PTPB,
            )
            if not self._flag_true(changed):
                break
            self.ctx.enqueue_memset(self.i[changed], Int32(0))
        var isroot = self.zeros_i(n)
        self.ctx.enqueue_function[agc_root_kernel](self._ip(lab), Int32(n), self._ip(isroot), grid_dim=pgrid(n), block_dim=PTPB)
        var sc = self._scan(self._ip(isroot), n)
        var cid = sc[0]
        var C = self._int1(sc[1])
        if C <= 1:
            self._ph1("agglo_connect")
            return 1
        var comp = self.zeros_i(n)
        var start = self.zeros_i(C)
        var members = self.zeros_i(n)
        self.ctx.enqueue_function[agc_comp_kernel](
            self._ip(lab), self._ip(cid), Int32(n), self._ip(comp), grid_dim=pgrid(n), block_dim=PTPB,
        )
        self.ctx.enqueue_function[agc_start_kernel](
            self._ip(isroot), self._ip(cid), self._ip(comp), Int32(n), self._ip(start), grid_dim=pgrid(n), block_dim=PTPB,
        )
        self.ctx.enqueue_function[agc_members_kernel](
            self._ip(comp), self._ip(start), Int32(n), self._ip(members), grid_dim=pgrid(n), block_dim=PTPB,
        )
        var cc = (1 << 24) // n
        if cc < 1:
            cc = 1
        if cc > C:
            cc = C
        var rowbest = self._keys(n * cc)
        var ward = Int32(1) if link_squared(linkage) else Int32(0)
        var c0 = 0
        while c0 < C:
            var k = min(cc, C - c0)
            self.ctx.enqueue_function[agc_rowbest_kernel](
                self._fp(dm), self._ip(comp), self._ip(start), self._ip(members), Int32(n), Int32(C), Int32(c0),
                Int32(k), ward, rowbest, grid_dim=pgrid(n * k), block_dim=PTPB,
            )
            self.ctx.enqueue_function[agc_join_kernel](
                rowbest, self._ip(comp), self._ip(start), self._ip(members), Int32(n), Int32(C), Int32(c0), Int32(k),
                pa, grid_dim=pgrid(C * k), block_dim=PTPB,
            )
            c0 += k
        self._ph1("agglo_connect")
        return C

    def tree_parent(mut self, children: Int, n: Int, m: Int, parent: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[tree_parent_init_kernel](
            Int32(n + m), self._ip(parent), grid_dim=pgrid(n + m), block_dim=PTPB,
        )
        if m > 0:
            self.ctx.enqueue_function[tree_parent_kernel](
                self._ip(children), Int32(n), Int32(m), self._ip(parent), grid_dim=pgrid(m), block_dim=PTPB,
            )
        self._ph1("tree_parent")

    def merge_falls(mut self, hgt: Int, m: Int) raises -> Bool:
        self._ph0()
        var fell = self.zeros_i(1)
        self.ctx.enqueue_function[merge_fall_kernel](
            self._fp(hgt), Int32(m), self._ip(fell), grid_dim=pgrid(m), block_dim=PTPB,
        )
        var falls = self._flag_true(fell)
        self._ph1("merge_falls")
        return falls

    def merge_sort(mut self, children: Int, hgt: Int, n: Int, m: Int, dst: Int, dst_hgt: Int) raises:
        self._ph0()
        var order = self.zeros_i(m)
        var work = self.zeros_i(2 * (n + m))
        self.ctx.enqueue_function[merge_rank_kernel](
            self._fp(hgt), Int32(m), self._ip(order), grid_dim=pgrid(m), block_dim=PTPB,
        )
        self.ctx.enqueue_function[merge_label_kernel](
            self._ip(children), self._fp(hgt), self._ip(order), Int32(n), Int32(m), self._ip(work), self._ip(dst),
            self._fp(dst_hgt), grid_dim=1, block_dim=1,
        )
        self._ph1("merge_sort")

    def merge_rows(mut self, children: Int, hgt: Int, sizes: Int, turned: Int, m: Int, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[merge_row_kernel](
            self._ip(children), self._fp(hgt), self._ip(sizes), self._ip(turned if turned >= 0 else sizes),
            Int32(1) if turned >= 0 else Int32(0), Int32(m), self._fp(dst), grid_dim=pgrid(m), block_dim=PTPB,
        )
        self._ph1("merge_rows")

    def tree_roots(mut self, parent: Int, total: Int, rank1: Int) raises -> Int:
        self._ph0()
        var flags = self.zeros_i(total)
        self.ctx.enqueue_function[tree_root_flag_kernel](
            self._ip(parent), Int32(total), self._ip(flags), grid_dim=pgrid(total), block_dim=PTPB,
        )
        var sc = self._scan(self._ip(flags), total)
        self.ctx.enqueue_function[tree_root_rank_kernel](
            self._ip(flags), self._ip(sc[0]), Int32(total), self._ip(rank1), grid_dim=pgrid(total), block_dim=PTPB,
        )
        var c = self._int1(sc[1])
        self._ph1("tree_roots")
        return c

    def tree_scatter(mut self, nodes: Int, c: Int, rank1: Int) raises:
        self._ph0()
        if c > 0:
            self.ctx.enqueue_function[tree_scatter_kernel](
                self._ip(nodes), Int32(c), self._ip(rank1), grid_dim=pgrid(c), block_dim=PTPB,
            )
        self._ph1("tree_scatter")

    def tree_leaf_label(mut self, parent: Int, rank1: Int, n: Int, labels: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[tree_leaf_kernel](
            self._ip(parent), self._ip(rank1), Int32(n), self._ip(labels), grid_dim=pgrid(n), block_dim=PTPB,
        )
        self._ph1("tree_leaf_label")

    def count_ge(mut self, x: Int, n: Int, thr: Float32) raises -> Int:
        self._ph0()
        var cnt = self.zeros_i(1)
        if n > 0:
            self.ctx.enqueue_function[count_ge_kernel](
                self._fp(x), Int32(n), thr, self._ip(cnt), grid_dim=pgrid(n), block_dim=PTPB,
            )
        var c = self._int1(cnt)
        self._ph1("count_ge")
        return c

    def tree_walk(
        mut self, kind: Int, children: Int, parent: Int, hgt: Int, val: Int, vstride: Int, voff: Int, n: Int,
        limit: Int, dsti: Int, dstf: Int,
    ) raises:
        self._ph0()
        var m = n - 1
        if m > 0:
            if kind == TREE_WALK_SIZE:
                self.ctx.enqueue_function[tree_walk_kernel[TREE_WALK_SIZE]](
                    self._ip(children), self._ip(parent), self._fp(hgt), self._fp(val), Int32(vstride), Int32(voff),
                    Int32(n), Int32(m), Int32(limit), self._ip(dsti), self._fp(dstf), grid_dim=pgrid(m), block_dim=PTPB,
                )
            elif kind == TREE_WALK_MAX:
                self.ctx.enqueue_function[tree_walk_kernel[TREE_WALK_MAX]](
                    self._ip(children), self._ip(parent), self._fp(hgt), self._fp(val), Int32(vstride), Int32(voff),
                    Int32(n), Int32(m), Int32(limit), self._ip(dsti), self._fp(dstf), grid_dim=pgrid(m), block_dim=PTPB,
                )
            else:
                self.ctx.enqueue_function[tree_walk_kernel[TREE_WALK_STATS]](
                    self._ip(children), self._ip(parent), self._fp(hgt), self._fp(val), Int32(vstride), Int32(voff),
                    Int32(n), Int32(m), Int32(limit), self._ip(dsti), self._fp(dstf), grid_dim=pgrid(m), block_dim=PTPB,
                )
        self._ph1("tree_walk")

    def tree_order(
        mut self, children: Int, parent: Int, sizes: Int, n: Int, pos: Int, start: Int, order: Int
    ) raises:
        self._ph0()
        self.ctx.enqueue_function[tree_order_kernel](
            self._ip(children), self._ip(parent), self._ip(sizes), Int32(n), self._ip(pos), self._ip(start),
            self._ip(order), grid_dim=pgrid(n), block_dim=PTPB,
        )
        self._ph1("tree_order")

    def tree_cophenet(
        mut self, children: Int, sizes: Int, pos: Int, start: Int, order: Int, hgt: Int, n: Int, dst: Int
    ) raises:
        self._ph0()
        var m = n - 1
        if m > 0:
            # one block per merge, its threads over the merge's pairs
            self.ctx.enqueue_function[tree_cophenet_kernel](
                self._ip(children), self._ip(sizes), self._ip(pos), self._ip(start), self._ip(order), self._fp(hgt),
                Int32(n), self._fp(dst), grid_dim=m, block_dim=PTPB,
            )
        self._ph1("tree_cophenet")

    def tree_flat(
        mut self, children: Int, parent: Int, sizes: Int, mc: Int, thr: Float32, n: Int, labels: Int
    ) raises -> Int:
        self._ph0()
        var m = n - 1
        var ent = self.zeros_i(max(m, 1))
        var ext = self.zeros_i(max(m, 1))
        var keys = self.zeros_i(n)
        var flags = self.zeros_i(4 * max(m, 1))
        if m > 0:
            self.ctx.enqueue_function[tree_tour_kernel](
                self._ip(children), self._ip(parent), self._ip(sizes), Int32(n), Int32(m), self._ip(ent),
                self._ip(ext), grid_dim=pgrid(m), block_dim=PTPB,
            )
        self.ctx.enqueue_function[tree_flat_key_kernel](
            self._ip(children), self._ip(parent), self._fp(mc), thr, Int32(n), self._ip(ent), self._ip(ext),
            self._ip(keys), self._ip(flags), grid_dim=pgrid(n), block_dim=PTPB,
        )
        var sc = self._scan(self._ip(flags), 4 * max(m, 1))
        if labels >= 0:
            self.ctx.enqueue_function[tree_flat_label_kernel](
                self._ip(keys), self._ip(sc[0]), Int32(n), self._ip(labels), grid_dim=pgrid(n), block_dim=PTPB,
            )
        var c = self._int1(sc[1])
        self._ph1("tree_flat")
        return c

    def tree_leaders(
        mut self, children: Int, parent: Int, sizes: Int, start: Int, order: Int, numbers: Int, n: Int, nodes: Int,
        clusters: Int,
    ) raises -> Int:
        self._ph0()
        var m = n - 1
        var ent = self.zeros_i(m)
        var ext = self.zeros_i(m)
        var keys = self.zeros_i(2 * n - 1)
        var flags = self.zeros_i(4 * m)
        var changes = self.zeros_i(n + 1)
        self.ctx.enqueue_function[tree_tour_kernel](
            self._ip(children), self._ip(parent), self._ip(sizes), Int32(n), Int32(m), self._ip(ent), self._ip(ext),
            grid_dim=pgrid(m), block_dim=PTPB,
        )
        self.ctx.enqueue_function[tree_change_kernel](
            self._ip(order), self._ip(numbers), Int32(n), self._ip(changes), grid_dim=pgrid(n), block_dim=PTPB,
        )
        var changed = self._scan(self._ip(changes), n + 1)
        self.ctx.enqueue_function[tree_leader_key_kernel](
            self._ip(children), self._ip(parent), self._ip(sizes), self._ip(start), self._ip(ext), self._ip(changed[0]),
            Int32(n), self._ip(keys), self._ip(flags), grid_dim=pgrid(2 * n - 1), block_dim=PTPB,
        )
        var rank = self._scan(self._ip(flags), 4 * m)
        self.ctx.enqueue_function[tree_leader_kernel](
            self._ip(start), self._ip(order), self._ip(numbers), self._ip(keys), self._ip(rank[0]), Int32(n),
            self._ip(nodes), self._ip(clusters), grid_dim=pgrid(2 * n - 1), block_dim=PTPB,
        )
        var c = self._int1(rank[1])
        self._ph1("tree_leaders")
        return c

    def vq_means(mut self, sums: Int, k: Int, d: Int, codes: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[vq_mean_kernel](
            self._fp(sums), Int32(k), Int32(d), self._fp(codes), grid_dim=_grid(k * d), block_dim=TPB,
        )
        self._ph1("vq_means")

    def vq_spread(mut self, z: Int, n: Int, d: Int, dst: Int) raises:
        self._ph0()
        var np = hm_parts(n, d)
        var parts = self.alloc(np * d)
        self.ctx.enqueue_function[vq_square_part_kernel](
            self._fp(z), Int32(n), Int32(d), Int32(np), self._fp(parts), grid_dim=_grid(np * d), block_dim=TPB,
        )
        self.ctx.enqueue_function[vq_spread_kernel](
            self._fp(parts), Int32(n), Int32(d), Int32(np), self._fp(dst), grid_dim=_grid(d), block_dim=TPB,
        )
        self._ph1("vq_spread")

    def tree_cut(mut self, parent: Int, rank: Int, low: Int, applied: Int, n: Int, cols: Int, labels: Int) raises:
        self._ph0()
        var cells = n * cols
        var keys = self.zeros_i(cells)
        var flags = self.zeros_i(cells)
        self.ctx.enqueue_function[tree_cut_key_kernel](
            self._ip(parent), self._ip(rank), self._ip(low), self._ip(applied), Int32(n), Int64(cells), self._ip(keys),
            self._ip(flags), grid_dim=pgrid(cells), block_dim=PTPB,
        )
        var sc = self._scan(self._ip(flags), cells)
        self.ctx.enqueue_function[tree_cut_label_kernel](
            self._ip(keys), self._ip(sc[0]), Int32(n), Int64(cells), self._ip(labels), grid_dim=pgrid(cells),
            block_dim=PTPB,
        )
        self._ph1("tree_cut")

    def tree_optimal(
        mut self, children: Int, parent: Int, sizes: Int, start: Int, order: Int, d: Int, n: Int, turned: Int,
    ) raises:
        # The tree stays here: one read brings each level's number of cells, the size of its two launches, and nothing
        # else comes to the host (tree_bodies.mojo THE DEVICE LAYS A LEVEL). A launch whose thread's work grows with n
        # holds a bounded number of steps on Apple, with a wait between two parts of one (gemm/launch_slices.mojo);
        # elsewhere each is whole.
        self._ph0()
        var m = n - 1
        var depth = self.zeros_i(m)
        var count = self.zeros_i(m)
        var width = self.zeros_i(2 * m)
        var some = launch_slice_cells(m, m, SLICE_STEPS_INTEGER, PTPB)
        for begin in range(0, m, some):  # driver-loop: over the parts of one launch (one but on Apple)
            if begin > 0:
                self.ctx.synchronize()
            self.ctx.enqueue_function[olo_depth_kernel](
                self._ip(children), self._ip(sizes), self._ip(parent), Int32(n), Int32(m), Int32(begin), self._ip(depth),
                self._ip(count), self._ip(width), grid_dim=pgrid(min(some, m - begin)), block_dim=PTPB,
            )
        var places = self._scan(self._ip(count), m)
        var taken = self.zeros_i(m)
        var listed = self.zeros_i(m)
        var low = self.zeros_i(m)
        var high = self.zeros_i(m)
        self.ctx.enqueue_function[olo_place_kernel](
            self._ip(children), self._ip(sizes), self._ip(depth), self._ip(places[0]), self._ip(taken), Int32(n), Int32(m),
            self._ip(listed), self._ip(low), self._ip(high), grid_dim=pgrid(m), block_dim=PTPB,
        )
        var lows = self._scan(self._ip(low), m)
        var highs = self._scan(self._ip(high), m)
        var before = self._keys(m)
        self.ctx.enqueue_function[olo_before_kernel](
            self._ip(lows[0]), self._ip(highs[0]), Int32(m), before, grid_dim=pgrid(m), block_dim=PTPB,
        )
        var cells = self.get_i(width, 2 * m)
        var levels = 0
        while levels < m and (cells[2 * levels] != 0 or cells[2 * levels + 1] != 0):  # small-loop(the tree's levels)
            levels += 1
        var cost = self.alloc(n * n)
        var arg = self.zeros_i(n * n)
        var stop = n * m // 2  # the cells of all levels; a level's stop where the next deeper one's begin
        for back in range(levels):  # driver-loop: over the tree's levels, the deepest first (each reads the ones below)
            var level = levels - 1 - back
            var total = Int(cells[2 * level]) + (Int(cells[2 * level + 1]) << OLO_LOW)
            var base = stop - total
            var part = launch_slice_cells(total, n, SLICE_STEPS_INTEGER, PTPB)
            for begin in range(base, stop, part):  # driver-loop: over the parts of one launch (one but on Apple)
                if begin > base:
                    self.ctx.synchronize()
                self.ctx.enqueue_function[olo_reach_kernel](
                    self._ip(children), self._ip(sizes), self._ip(start), self._ip(order), self._fp(d), Int32(n),
                    Int32(level), Int64(begin), Int64(stop), self._ip(listed), before, self._ip(places[0]),
                    self._ip(count), self._fp(cost), self._ip(arg), grid_dim=pgrid(min(part, stop - begin)), block_dim=PTPB,
                )
            for begin in range(base, stop, part):  # driver-loop: over the parts of one launch (one but on Apple)
                if begin > base:
                    self.ctx.synchronize()
                self.ctx.enqueue_function[olo_cost_kernel](
                    self._ip(children), self._ip(sizes), self._ip(start), Int32(n), Int32(level), Int64(begin),
                    Int64(stop), self._ip(listed), before, self._ip(places[0]), self._ip(count), self._fp(cost),
                    self._ip(arg), grid_dim=pgrid(min(part, stop - begin)), block_dim=PTPB,
                )
            stop = base
        var best = self.alloc(n)
        var end = self.zeros_i(n)
        self.ctx.enqueue_function[olo_end_kernel](
            self._ip(children), self._ip(sizes), self._fp(cost), Int32(n), self._fp(best), self._ip(end),
            grid_dim=pgrid(n), block_dim=PTPB,
        )
        var first = self.zeros_i(m)
        var last = self.zeros_i(m)
        self.ctx.enqueue_function[olo_trace_kernel](
            Int32(n), self._ip(children), self._ip(sizes), self._ip(start), self._fp(best), self._ip(end),
            self._ip(arg), self._ip(first), self._ip(last), self._ip(turned), grid_dim=1, block_dim=1,
        )
        self._ph1("tree_optimal")

    def check_nonneg(mut self, x: Int, n: Int) raises -> Bool:
        self._ph0()
        var bad = self.zeros_i(1)
        if n > 0:
            self.ctx.enqueue_function[nonneg_kernel](self._fp(x), Int32(n), self._ip(bad), grid_dim=pgrid(n), block_dim=PTPB)
        var r = not self._flag_true(bad)
        self._ph1("check_nonneg")
        return r

    def optics_order(
        mut self, dm: Int, core: Int, n: Int, max_eps: Float32, ordering: Int, reach: Int, pred: Int
    ) raises:
        self._ph0()
        var done = self.zeros_i(n)
        var nb = (n + SCAN_PER - 1) // SCAN_PER
        comptime if IDN_OPTICS_FUSED_STEP:
            # one launch a step; the partial keys are double-buffered
            var part2 = self._keys(2 * nb)
            self.ctx.enqueue_function[optics_init_kernel](
                self._fp(core), Int32(n), max_eps, self._fp(reach), self._ip(pred), self._ip(done),
                grid_dim=pgrid(n), block_dim=PTPB,
            )
            for fstep in range(-1, n):
                self.ctx.enqueue_function[optics_fused_kernel](
                    part2, Int32(nb), self._fp(dm), self._fp(core), Int32(n), max_eps, self._ip(done),
                    self._fp(reach), self._ip(pred), self._ip(ordering), Int32(fstep),
                    grid_dim=nb, block_dim=RTPB,
                )
        else:
            var part = self._keys(nb)
            self.ctx.enqueue_function[optics_init_kernel](
                self._fp(core), Int32(n), max_eps, self._fp(reach), self._ip(pred), self._ip(done),
                grid_dim=pgrid(n), block_dim=PTPB,
            )
            for step in range(n):
                self.ctx.enqueue_function[optics_part_kernel](
                    self._fp(reach), self._ip(done), Int32(n), part, grid_dim=nb, block_dim=RTPB,
                )
                self.ctx.enqueue_function[optics_step_kernel](
                    part, Int32(nb), self._fp(dm), self._fp(core), Int32(n), max_eps, self._ip(done), self._fp(reach),
                    self._ip(pred), self._ip(ordering), Int32(step), grid_dim=pgrid(n), block_dim=PTPB,
                )
        self._ph1("optics_order")

    def optics_dbscan(mut self, ordering: Int, reach: Int, core: Int, n: Int, eps: Float32, labels: Int) raises:
        self._ph0()
        var flag = self.zeros_i(n)
        self.ctx.enqueue_function[optics_flag_kernel](
            self._ip(ordering), self._fp(reach), self._fp(core), Int32(n), eps, self._ip(flag),
            grid_dim=pgrid(n), block_dim=PTPB,
        )
        var sc = self._scan(self._ip(flag), n)
        self.ctx.enqueue_function[optics_label_kernel](
            self._ip(ordering), self._fp(reach), self._fp(core), Int32(n), eps, self._ip(flag), self._ip(sc[0]),
            self._ip(labels), grid_dim=pgrid(n), block_dim=PTPB,
        )
        self._ph1("optics_dbscan")

    def optics_xi(
        mut self, ordering: Int, reach: Int, pred: Int, n: Int, xc: Float32, min_samples: Int,
        min_cluster_size: Int, predecessor_correction: Bool, labels: Int,
    ) raises -> List[Int32]:
        self._ph0()
        var cl = optics_xi_device(
            self.ctx, self._ip(ordering), self._fp(reach), self._ip(pred), n, xc, min_samples, min_cluster_size,
            predecessor_correction, self._ip(labels),
        )
        self._ph1("optics_xi")
        return cl^

    def sum_ff(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int) raises -> Float64:
        self._ph0()
        var o = self.zeros(2)
        var po = self._fp(o)
        self._fold(mode, self._fp(a), self._fp(b if b >= 0 else a), self._fp(c if c >= 0 else a), n, po, po.unsafe_offset(1), 0)
        var h = self.get(o, 2)
        self._ph1("sum_ff")
        return Float64(h[0]) + Float64(h[1])

    def fold_into(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int, dst: Int) raises:
        self._ph0()
        var po = self._fp(dst)
        self._fold(mode, self._fp(a), self._fp(b if b >= 0 else a), self._fp(c if c >= 0 else a), n, po, po.unsafe_offset(1), 0)
        self._ph1("fold_into")

    def center_cols(mut self, x: Int, n: Int, d: Int, mean: Int, dst: Int) raises:
        self._ph0()
        # level 1: column f's rows in chunks of FOLD_CHUNK, one block per
        # (column, chunk) cell of a 1-D grid
        var nch = (n + FOLD_CHUNK - 1) // FOLD_CHUNK
        var th = self.alloc(d * nch)
        var tl = self.alloc(d * nch)
        self.ctx.enqueue_function[ff_cols_chunk_kernel](
            Int32(0), self._fp(x), self._fp(x), Int32(n), Int32(1), Int32(d),
            self._fp(th), self._fp(tl), Int32(nch), Int32(d),
            grid_dim=d * nch, block_dim=RTPB,
        )
        # the chunk totals of each column, the same way, until one is left
        var cnt = nch
        while cnt > 1:
            var m = (cnt + FOLD_CHUNK - 1) // FOLD_CHUNK
            var nh = self.alloc(d * m)
            var nl = self.alloc(d * m)
            self.ctx.enqueue_function[ff_cols_chunk_kernel](
                Int32(1), self._fp(th), self._fp(tl), Int32(cnt), Int32(cnt), Int32(1),
                self._fp(nh), self._fp(nl), Int32(m), Int32(d),
                grid_dim=d * m, block_dim=RTPB,
            )
            th = nh
            tl = nl
            cnt = m
        self.ctx.enqueue_function[ff_col_mean_kernel](
            self._fp(th), self._fp(tl), Int32(d), Int32(n), self._fp(mean),
            grid_dim=_grid(d), block_dim=TPB,
        )
        self.ctx.enqueue_function[center_cols_kernel](
            self._fp(x), Int64(n * d), Int32(d), self._fp(mean), self._fp(dst),
            grid_dim=_grid(n * d), block_dim=TPB,
        )
        self._ph1("center_cols")

    def bgmm_step(
        mut self, step: Int, kc: Int, d: Int, cfg: Int, aux: Int, w: Int, p1: Int, p2: Int, p3: Int
    ) raises:
        self._ph0()
        bgmm_launch(
            self.ctx, step, self._fp(w), self._fp(p1 if p1 >= 0 else w), self._fp(p2 if p2 >= 0 else w),
            self._fp(p3 if p3 >= 0 else w), kc, d, cfg, aux,
        )
        self._ph1("bgmm_step")

    def bin_seeds(mut self, x: Int, n: Int, d: Int, bin_size: Float32, min_bin_freq: Int, dst: Int) raises -> Int:
        self._ph0()
        var keys = self.alloc(n * d)
        var rep = self.zeros_i(n)
        var kept = self.zeros_i(n)
        self.ctx.enqueue_function[bin_key_kernel](
            self._fp(x), Int32(n * d), bin_size, self._fp(keys), grid_dim=pgrid(n * d), block_dim=PTPB,
        )
        self.ctx.enqueue_function[first_equal_kernel](
            self._fp(keys), self._ip(rep), Int32(0), Int32(d), Int32(n), self._ip(rep), grid_dim=pgrid(n), block_dim=PTPB,
        )
        self.ctx.enqueue_function[bin_count_kernel](
            self._ip(rep), Int32(n), Int32(min_bin_freq), self._ip(kept), grid_dim=pgrid(n), block_dim=PTPB,
        )
        var sc = self._scan(self._ip(kept), n)
        self.ctx.enqueue_function[bin_scatter_kernel](
            self._fp(keys), self._ip(kept), self._ip(sc[0]), Int32(n), Int32(d), bin_size, self._fp(dst),
            grid_dim=pgrid(n), block_dim=PTPB,
        )
        var k = self._int1(sc[1])
        self._ph1("bin_seeds")
        return k

    def ms_unique(
        mut self, centers: Int, inten: Int, iters: Int, ns: Int, d: Int, dst: Int, mut n_iter: Int
    ) raises -> Int:
        self._ph0()
        var nb = (ns + RTPB - 1) // RTPB
        if nb < 1:
            nb = 1
        var part = self.zeros_i(nb)
        self.ctx.enqueue_function[max_part_kernel](self._ip(iters), Int32(ns), self._ip(part), grid_dim=nb, block_dim=RTPB)
        var rep = self.zeros_i(ns)
        var rv = self.zeros_i(ns)
        var cnt = self.zeros_i(1)
        self.ctx.enqueue_function[first_equal_kernel](
            self._fp(centers), self._ip(inten), Int32(1), Int32(d), Int32(ns), self._ip(rep), grid_dim=pgrid(ns), block_dim=PTPB,
        )
        self.ctx.enqueue_function[ms_last_kernel](
            self._ip(rep), self._ip(inten), Int32(ns), self._ip(rv), grid_dim=pgrid(ns), block_dim=PTPB,
        )
        self.ctx.enqueue_function[ms_rank_kernel](
            self._fp(centers), self._ip(rep), self._ip(rv), Int32(ns), Int32(d), self._fp(dst), self._ip(cnt),
            grid_dim=pgrid(ns), block_dim=PTPB,
        )
        # the partials' max folded on the device; one word comes back
        var mx = self.zeros_i(1)
        self.ctx.enqueue_function[_words_reduce_kernel](
            self._ip(part), Int32(nb), Int32(1), self._ip(mx), grid_dim=1, block_dim=RTPB,
        )
        n_iter = self._int1(mx)
        var m = self._int1(cnt)
        self._ph1("ms_unique")
        return m

    def ms_suppress(mut self, sorted: Int, dd: Int, m: Int, d: Int, bw2: Float32, dst: Int) raises -> Int:
        self._ph0()
        var und = self.zeros_i(m)
        var uni = self.zeros_i(m)
        self.ctx.enqueue_function[fill_i_kernel](self._ip(und), Int32(m), Int32(1), grid_dim=pgrid(m), block_dim=PTPB)
        var nb = (m + SCAN_PER - 1) // SCAN_PER
        if nb < 1:
            nb = 1
        var part = self.zeros_i(nb)
        var lo = self.zeros_i(1)
        # rounds: the lowest undecided center is kept and drops every
        # undecided one within the bandwidth; the batch ends with a check
        while True:
            for _r in range(32):
                self.ctx.enqueue_function[lowest_part_kernel](
                    self._ip(und), Int32(m), self._ip(part), grid_dim=nb, block_dim=RTPB,
                )
                self.ctx.enqueue_function[ms_mark_kernel](
                    self._ip(part), Int32(nb), self._fp(dd), Int32(m), bw2, self._ip(und), self._ip(uni),
                    grid_dim=pgrid(m), block_dim=PTPB,
                )
            self.ctx.enqueue_function[lowest_part_kernel](
                self._ip(und), Int32(m), self._ip(part), grid_dim=nb, block_dim=RTPB,
            )
            # the partials' min folded on the device; one word comes back
            self.ctx.enqueue_function[_words_reduce_kernel](
                self._ip(part), Int32(nb), Int32(0), self._ip(lo), grid_dim=1, block_dim=RTPB,
            )
            if self._int1(lo) >= m:
                break
        var sc = self._scan(self._ip(uni), m)
        self.ctx.enqueue_function[compact_rows_kernel](
            self._fp(sorted), self._ip(uni), self._ip(sc[0]), Int32(m), Int32(d), self._fp(dst),
            grid_dim=pgrid(m), block_dim=PTPB,
        )
        var kc = self._int1(sc[1])
        self._ph1("ms_suppress")
        return kc

    def ms_noise(mut self, labels: Int, dist: Int, n: Int, bw2: Float32) raises:
        self._ph0()
        self.ctx.enqueue_function[ms_noise_kernel](
            self._ip(labels), self._fp(dist), Int32(n), bw2, grid_dim=pgrid(n), block_dim=PTPB,
        )
        self._ph1("ms_noise")

    def negate(mut self, src: Int, dst: Int, n: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[negate_kernel](self._fp(src), self._fp(dst), Int32(n), grid_dim=pgrid(n), block_dim=PTPB)
        self._ph1("negate")

    def count_neg(mut self, x: Int, n: Int) raises -> Int:
        self._ph0()
        var cnt = self.zeros_i(1)
        self.ctx.enqueue_function[count_neg_kernel](self._fp(x), Int32(n), self._ip(cnt), grid_dim=pgrid(n), block_dim=PTPB)
        var c = self._int1(cnt)
        self._ph1("count_neg")
        return c

    def sign_side(mut self, src: Int, n: Int, neg: Bool, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[sign_side_kernel](
            self._fp(src), Int32(n), Int32(1) if neg else Int32(0), self._fp(dst), grid_dim=pgrid(n), block_dim=PTPB,
        )
        self._ph1("sign_side")

    def ap_equal(mut self, s: Int, pref: Int, n: Int) raises -> Bool:
        self._ph0()
        var bad = self.zeros_i(1)
        self.ctx.enqueue_function[ap_equal_kernel](
            self._fp(s), self._fp(pref), Int32(n), self._ip(bad), grid_dim=pgrid(n * n), block_dim=PTPB,
        )
        var r = not self._flag_true(bad)
        self._ph1("ap_equal")
        return r

    def set_diag(mut self, s: Int, v: Int, n: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[set_diag_kernel](self._fp(s), self._fp(v), Int32(n), grid_dim=pgrid(n), block_dim=PTPB)
        self._ph1("set_diag")

    def ap_conv(mut self, e: Int, ring: Int, n: Int, conv_iter: Int, it: Int) raises -> Bool:
        self._ph0()
        var st = self.zeros_i(2)
        self.ctx.enqueue_function[ap_conv_kernel](
            self._ip(e), self._ip(ring), Int32(n), Int32(conv_iter), Int32(it), self._ip(st),
            grid_dim=pgrid(n), block_dim=PTPB,
        )
        var h = self.get_i(st, 2)
        self._ph1("ap_conv")
        return it >= conv_iter and h[1] == 0 and h[0] > 0

    def ap_loop(
        mut self, s: Int, a: Int, r: Int, e: Int, ring: Int, n: Int, damping: Float32, max_iter: Int,
        conv_iter: Int,
    ) raises -> Int:
        var res = -1
        comptime if IDN_AP_DEVICE_CONV:
            if n > 0 and conv_iter > 0:
                self._ph0()
                var st = self.zeros_i(4)
                res = max_iter
                var it = 0
                while it < max_iter:
                    var stop = it + AP_CONV_CHUNK
                    if stop > max_iter:
                        stop = max_iter
                    while it < stop:
                        self.ctx.enqueue_function[_ap_r_gated_kernel](
                            self._fp(s), self._fp(a), self._fp(r), Int32(n), damping, self._ip(st),
                            grid_dim=n, block_dim=AP_TPB,
                        )
                        self.ctx.enqueue_function[_ap_a_gated_kernel](
                            self._fp(r), self._fp(a), Int32(n), damping, self._ip(st), grid_dim=_grid(n), block_dim=TPB,
                        )
                        self.ctx.enqueue_function[_ap_e_conv_gated_kernel](
                            self._fp(a), self._fp(r), Int32(n), self._ip(e), self._ip(ring), Int32(conv_iter), Int32(it),
                            self._ip(st), grid_dim=_grid(n), block_dim=TPB,
                        )
                        self.ctx.enqueue_function[_ap_decide_kernel](
                            Int32(conv_iter), Int32(it), self._ip(st), grid_dim=1, block_dim=TPB,
                        )
                        it += 1
                    var h = self.get_i(st, 2)
                    if h[0] != 0:
                        res = Int(h[1])
                        break
                self._ph1("ap_loop")
        return res

    def ap_exemplars(mut self, s: Int, e: Int, n: Int, centers: Int, labels: Int) raises -> Int:
        self._ph0()
        var sc = self._scan(self._ip(e), n)
        var K = self._int1(sc[1])
        if K == 0:
            self.ctx.enqueue_function[fill_i_kernel](self._ip(labels), Int32(n), Int32(-1), grid_dim=pgrid(n), block_dim=PTPB)
            self._ph1("ap_exemplars")
            return 0
        var ex = self.zeros_i(K)
        var inv = self.zeros_i(n)
        var c = self.zeros_i(n)
        var acc = self.alloc(n)
        self.ctx.enqueue_function[ap_exsc_kernel](
            self._ip(e), self._ip(sc[0]), Int32(n), self._ip(ex), grid_dim=pgrid(n), block_dim=PTPB,
        )
        for rnd in range(2):
            self.ctx.enqueue_function[fill_i_kernel](self._ip(inv), Int32(n), Int32(-1), grid_dim=pgrid(n), block_dim=PTPB)
            self.ctx.enqueue_function[ap_inv_kernel](self._ip(ex), Int32(K), self._ip(inv), grid_dim=pgrid(K), block_dim=PTPB)
            self.ctx.enqueue_function[ap_c_kernel](
                self._fp(s), self._ip(ex), Int32(K), Int32(n), self._ip(inv), self._ip(c), grid_dim=pgrid(n), block_dim=PTPB,
            )
            if rnd == 0:
                self.ctx.enqueue_function[ap_acc_kernel](
                    self._fp(s), self._ip(c), Int32(n), self._fp(acc), grid_dim=pgrid(n), block_dim=PTPB,
                )
                self.ctx.enqueue_function[ap_best_kernel](
                    self._fp(acc), self._ip(c), Int32(n), self._ip(ex), grid_dim=K, block_dim=RTPB,
                )
        var isc = self.zeros_i(n)
        self.ctx.enqueue_function[ap_isc_kernel](self._ip(ex), self._ip(c), Int32(n), self._ip(isc), grid_dim=pgrid(n), block_dim=PTPB)
        var sc2 = self._scan(self._ip(isc), n)
        self.ctx.enqueue_function[ap_label_kernel](
            self._ip(ex), self._ip(c), self._ip(isc), self._ip(sc2[0]), Int32(n), self._ip(centers), self._ip(labels),
            grid_dim=pgrid(n), block_dim=PTPB,
        )
        var nc = self._int1(sc2[1])
        self._ph1("ap_exemplars")
        return nc

    def onehot(mut self, idx: Int, m: Int, kc: Int, by_row: Bool, dst: Int) raises:
        self._ph0()
        self.ctx.enqueue_function[onehot_kernel](
            self._ip(idx), Int32(m), Int32(kc), Int32(1) if by_row else Int32(0), self._fp(dst),
            grid_dim=pgrid(m), block_dim=PTPB,
        )
        self._ph1("onehot")

    def rand_resp(mut self, dst: Int, n: Int, kc: Int, state: UInt64) raises:
        self._ph0()
        self.ctx.enqueue_function[rand_resp_kernel](self._fp(dst), Int32(n), Int32(kc), state, grid_dim=pgrid(n), block_dim=PTPB)
        self._ph1("rand_resp")

    # lane w520-s3a: the k-means++ seeding's three steps (x_cluster/kpp_device.mojo, the rule's cells in
    # cluster/plus_plus_cells.mojo): the potential, the candidates and the picks stay on the device, no read-back per
    # pick (the tuned no-sync form KMeans's KMEANS_FAST_PP_NOSYNC won)
    def kpp_prepare(mut self, m: Int, nt: Int) raises:
        self._ph0()
        self.kpp_work = List[KppWork]()
        self.kpp_work.append(KppWork(self.ctx, m, nt))  # every buffer of the loop over picks, once
        self._ph1("kpp_prepare")

    def kpp_pot0(mut self, closest: Int, w: Int, m: Int, pot: Int) raises:
        self._ph0()
        var pc = self._fp(closest)
        kpp_pot0_enqueue(self.ctx, pc, self._fp(w) if w >= 0 else pc, w >= 0, m, self._fp(pot),
                         self.kpp_work[0])
        self._ph1("kpp_pot0")

    def kpp_draw_search(mut self, closest: Int, w: Int, m: Int, us: Int, pick: Int, nt: Int, pot: Int,
                        ids: Int) raises:
        self._ph0()
        var pc = self._fp(closest)
        kpp_draw_search_enqueue(self.ctx, pc, self._fp(w) if w >= 0 else pc, w >= 0, m, self._fp(us), pick, nt,
                                self._fp(pot), self._ip(ids), self.kpp_work[0])
        self._ph1("kpp_draw_search")

    def kpp_choose(mut self, dc: Int, closest: Int, w: Int, nt: Int, m: Int, ids: Int, pot: Int, picks: Int,
                   c: Int) raises:
        self._ph0()
        var pc = self._fp(closest)
        kpp_choose_enqueue(self.ctx, self._fp(dc), pc, self._fp(w) if w >= 0 else pc, w >= 0, nt, m, self._ip(ids),
                           self._fp(pot), self._ip(picks), c, self.kpp_work[0])
        self._ph1("kpp_choose")





def _dist_sel_kernel(a: FPtr, n: Int32, c: FPtr, d: Int32, lab: IPtr, j: Int32, dst: FPtr):
    """Row t's squared distance to its own center (row lab[t] of `c`), 0
    where j >= 0 and lab[t] != j (fam2-cluster: BisectingKMeans' scores and
    inertia without the n x k matrix)."""
    var t = _tid()
    if t < Int(n):
        var l = Int(lab[unsafe_offset=t])
        if Int(j) < 0 or l == Int(j):
            dst[unsafe_offset=t] = sqeuclidean_rows(a, t * Int(d), c, l * Int(d), Int(d))
        else:
            dst[unsafe_offset=t] = Float32(0)


def _iota_i_kernel(dst: IPtr, n: Int32):
    """dst[t] = t (each vertex its own component label to start)."""
    var t = _tid()
    if t < Int(n):
        dst[unsafe_offset=t] = Int32(t)


def _words_reduce_kernel(v: IPtr, n: Int32, take_max: Int32, dst: IPtr):
    """dst[0] = the max (take_max != 0; 0 for none) or the min (Int32 max for
    none) of v[0 .. n): one block of RTPB threads, a strided fold then the
    halving tree. Integers, so the order cannot move the word. The shared
    page is RTPB words, as `max_part_kernel`'s."""
    var red = stack_allocation[RTPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var mx = take_max != Int32(0)
    var a = Int32(0) if mx else Int32(2147483647)
    for i in range(tid, Int(n), RTPB):
        a = max(a, v[unsafe_offset=i]) if mx else min(a, v[unsafe_offset=i])
    red[unsafe_offset=tid] = a
    barrier()
    var off = RTPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = max(red[unsafe_offset=tid], red[unsafe_offset=tid + off]) if mx else min(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        barrier()
        off //= 2
    if tid == 0:
        dst[unsafe_offset=0] = red[unsafe_offset=0]


def _mb_draw_kernel(idx: IPtr, m: Int32, n: Int32, state: UInt64):
    """idx[t] = `SplitMix64.below(n)`'s draw t + 1 of the stream at `state`
    (fam2-cluster: the unit-weight batch rows, drawn where the data is)."""
    var t = _tid()
    if t < Int(m):
        idx[unsafe_offset=t] = Int32(Int(splitmix_at(state, UInt64(t + 1)) % UInt64(Int(n))))


def _mb_wdraw_kernel(idx: IPtr, m: Int32, cum: IPtr, n: Int32, state: UInt64):
    """idx[t] = `minibatch_cells.mb_wdraw_cell` (lane n3: the weighted batch
    rows of a step group, drawn where the data is; the host column runs the
    same cell)."""
    var t = _tid()
    if t < Int(m):
        mb_wdraw_cell(idx, cum, Int(n), state, t)


def _mb_cum_run_kernel[ROWS: Bool](w: FPtr, below: IPtr, n_below: Int32, cum: IPtr, n: Int32, flag: IPtr):
    """Thread t: run t of a level of the cumulative weights (`minibatch_cells.mb_cum_run_cell`, at most MB_CUM_RUN
    additions). A run with a weight that is negative or not a number stores 1 in the flag; only 1 is ever stored."""
    var t = _tid()
    if t * MB_CUM_RUN < Int(n):
        if not mb_cum_run_cell[ROWS](w, below, Int(n_below), cum, Int(n), t):
            flag[unsafe_offset=0] = Int32(1)


def _mb_cum_base_kernel(cum: IPtr, above: IPtr, n: Int32):
    """Thread t: `minibatch_cells.mb_cum_base_cell` of word MB_CUM_RUN + t (the first run has no run before it)."""
    var i = _tid() + MB_CUM_RUN
    if i < Int(n):
        mb_cum_base_cell(cum, above, i)


def _copy_at_kernel(src: FPtr, n: Int32, dst: FPtr, off: Int32):
    var t = _tid()
    if t < Int(n):
        dst[unsafe_offset=Int(off) + t] = src[unsafe_offset=t]


def _mb_zero_at_kernel(w: FPtr, idx: IPtr, m: Int32):
    """w[idx[t]] = 0 (a row named twice is written 0 twice)."""
    var t = _tid()
    if t < Int(m):
        w[unsafe_offset=Int(idx[unsafe_offset=t])] = Float32(0)


def _mb_centers_kernel[WEIGHTED: Bool](b: FPtr, batch: Int32, labels: IPtr, c: FPtr, w: FPtr, k: Int32, d: Int32, bw: FPtr):
    """One thread a center word (lane/neural-pass133): `mb_center_word`; the
    counts are left to `_mb_counts_kernel` (launched after, so every thread
    reads the batch's starting count)."""
    var q = _tid()
    var dd = Int(d)
    if q < Int(k) * dd:
        var j = q // dd
        var f = q - j * dd
        var wsum = mb_center_wsum[WEIGHTED](labels, Int(batch), j, bw)
        if wsum > Float32(0):
            c[unsafe_offset=q] = mb_center_word[WEIGHTED](b, Int(batch), labels, c[unsafe_offset=q], w[unsafe_offset=j],
                                                          wsum, j, f, dd, bw)


def _mb_counts_kernel[WEIGHTED: Bool](batch: Int32, labels: IPtr, w: FPtr, k: Int32, bw: FPtr):
    var j = _tid()
    if j < Int(k):
        var wsum = mb_center_wsum[WEIGHTED](labels, Int(batch), j, bw)
        if wsum > Float32(0):
            w[unsafe_offset=j] = ftz(w[unsafe_offset=j] + wsum)


#: The block form (one block a center, `_mb_centers_block_kernel`): each
#: chunk of the batch compacted to the center's rows by a block scan in
#: threadgroup memory, each thread a feature's chain over them in batch order;
#: the count an integer sum (exact, so the host's `+ 1` chain's word below
#: 2^24 rows). Behind its fits gate; the per-word kernels above otherwise.
comptime MB_TPB = 256
comptime MB_PF = 8
comptime MB_BLOCK_FITS = lib_smem_page_fits_for[TARGET_COLUMN, 2 * MB_TPB * 4]()


def _mb_centers_block_kernel[WEIGHTED: Bool](
    b: FPtr, batch: Int32, labels: IPtr, c: FPtr, w: FPtr, d: Int32, bw: FPtr
):
    """One block a center j: per chunk of MB_TPB batch rows, a block scan
    compacts the chunk's rows of j in batch order into `sel`, then each
    thread chains its feature over them; the count is the sum of the chunk
    counts (exact), or, WEIGHTED, the chain of the rows' weights each
    feature's thread makes beside its own. Thread 0 writes the count last:
    every thread read it into `wj` before the first barrier."""
    var j = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nb = Int(batch)
    var dd = Int(d)
    var scan = stack_allocation[MB_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var sel = stack_allocation[MB_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var wj = w[unsafe_offset=j]
    var total = Float32(0)
    var f0 = 0
    while f0 < dd:
        var f = f0 + tid
        var acc = Float32(0)
        var wsum = Float32(0)
        if f < dd:
            acc = ftz(identical_mul(ftz(c[unsafe_offset=j * dd + f]), wj))
        var tot = 0
        var t0 = 0
        while t0 < nb:
            var mine = 1 if (t0 + tid < nb and Int(labels[unsafe_offset=t0 + tid]) == j) else 0
            # inclusive scan: within the warp by shuffles, then the warp
            # totals (integers: any order gives the same counts)
            var lane = tid % WARP_SIZE
            var wid = tid // WARP_SIZE
            var v = Int32(mine)
            var off = 1
            while off < WARP_SIZE:
                var u = shuffle_idx(v, UInt32(max(lane - off, 0)))
                if lane >= off:
                    v += u
                off *= 2
            barrier()
            if lane == WARP_SIZE - 1:
                scan[unsafe_offset=wid] = v
            barrier()
            var base = Int32(0)
            for q in range(wid):
                base += scan[unsafe_offset=q]
            var m = 0
            for q in range(MB_TPB // WARP_SIZE):
                m += Int(scan[unsafe_offset=q])
            if mine == 1:
                sel[unsafe_offset=Int(base + v) - 1] = Int32(tid)
            barrier()
            if f < dd:
                # the loads of MB_PF rows issued before their adds (the adds
                # stay in batch order): the chain no longer waits on each load
                var q = 0
                while q + MB_PF <= m:
                    var v = SIMD[DType.float32, MB_PF]()
                    comptime for u in range(MB_PF):
                        v[u] = b[unsafe_offset=(t0 + Int(sel[unsafe_offset=q + u])) * dd + f]
                    comptime for u in range(MB_PF):
                        var at = t0 + Int(sel[unsafe_offset=q + u])
                        acc = ftz(acc + mb_row_term[WEIGHTED](v[u], bw, at))
                        comptime if WEIGHTED:
                            wsum = ftz(wsum + mb_row_weight[True](bw, at))
                    q += MB_PF
                while q < m:
                    var at = t0 + Int(sel[unsafe_offset=q])
                    acc = ftz(acc + mb_row_term[WEIGHTED](b[unsafe_offset=at * dd + f], bw, at))
                    comptime if WEIGHTED:
                        wsum = ftz(wsum + mb_row_weight[True](bw, at))
                    q += 1
            tot += m
            t0 += MB_TPB
        comptime if WEIGHTED:
            total = wsum  # (a thread past the features holds 0 and writes nothing; thread 0 has a feature every pass)
        else:
            total = Float32(tot)
        if total > Float32(0) and f < dd:
            var alpha = ftz(identical_div(Float32(1), ftz(wj + total)))
            c[unsafe_offset=j * dd + f] = ftz(identical_mul(acc, alpha))
        f0 += MB_TPB
    barrier()
    if tid == 0 and total > Float32(0):
        w[unsafe_offset=j] = ftz(wj + total)


def _mb_assign_kernel(src: FPtr, d: Int32, idx: IPtr, m: Int32, c: FPtr, k: Int32, labels: IPtr, dist: FPtr,
                      dst: FPtr):
    """One thread a batch row t (lane/neural-pass133): copies row idx[t] of
    `src` to row t of `dst`, then `nearest_row`'s loop on it (the same
    `sqeuclidean_rows` words, the lowest index on a tie)."""
    var t = _tid()
    if t < Int(m):
        var dd = Int(d)
        var r = Int(idx[unsafe_offset=t])
        for f in range(dd):
            dst[unsafe_offset=t * dd + f] = src[unsafe_offset=r * dd + f]
        var best = sqeuclidean_rows(dst, t * dd, c, 0, dd)
        var bi = 0
        for j in range(1, Int(k)):
            var v = sqeuclidean_rows(dst, t * dd, c, j * dd, dd)
            if v < best:
                best = v
                bi = j
        labels[unsafe_offset=t] = Int32(bi)
        dist[unsafe_offset=t] = best

