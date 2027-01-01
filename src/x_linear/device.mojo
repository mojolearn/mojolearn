# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR LANE ON THE DEVICE (lane/algos-linear, 2026-09-27).

Pass 1: every fit is x_linear/dispatch.mojo's `fit_dispatch`, run by ONE
device thread, so the GPU executes the host's exact sequence of operations.
Speed phase: a fit `team_fit` names runs on ONE BLOCK of LINEAR_TPB threads
(x_linear/team.mojo): each stored value still comes from one thread's
one-thread sequence, so the bits are the host's.
Scoring is one thread per (row, output) pair. A parallel fit schedule with
the same fold order is pass 2's speed work.

Every entry runs on ONE process-lifetime DeviceContext (`linear_ctx`, the
x_cnn `_Global` pattern; CURRENT DIRECTIVES 2026-09-27: a context per call
exhausts Metal's per-process command queues, and x_cluster/x_neighbors hung
on the second GPU call of a process). Each entry's buffers are released
before it returns; the context stays.
"""
from core.classical_fast_nvamd import CF_SGDOC_FAST_TAIL, CF_XL_LARS_FAST_GRAM, CF_RIDGE_GRAM, CF_ENETCV_GRID, CF_XLINEAR_GRAM_ROUTES, CF_C1_FAST_APPLE
from core.fold_x_device import fold_x_fill, fold_x_here, fold_x_view
from core.fold_x_device import fold_x_fill_at, fold_x_part_home  # lane w1090c: SGD's target block in a slot
from core.session_context import sequence_ctx
from core.fold_x_device import fold_x_store_into  # lane w708c: a decision left in the slot its caller names
from max.gpu import block_idx, block_dim, thread_idx, MAX_THREADS_PER_BLOCK_METADATA
from std.sys import is_defined
from std.utils import StaticTuple
from max.gpu.primitives.warp import shuffle_idx, shuffle_xor
from std.math import isfinite
from core.hostptr import copy_f32
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.host import DeviceContext, DeviceBuffer
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, NUMERIC_FAST
from x_decomp.ops import FP, IP
from glm.py2mojo_rows import ROWS_HUBER_OUT, ROWS_LRCV_PROBA, ROWS_MAX_BLOCKS, ROWS_SGD_PROBA, ROWS_TPB, rows_kernel
from x_linear.dispatch import decision_one, decision_code_row, team_fit, team_rows, team_own, ALGO_SGD, ALGO_LARS, ALGO_GLM, ALGO_RIDGE_KFOLD, ALGO_ENETCV, ALGO_RIDGE, ALGO_BAYES, ALGO_ARD
from x_linear.cd_grid import enetcv_fit_grid
from x_linear.moments_grid import MOMENTS_GRID, MG_NT, mg_means_kernel, mg_cross_kernel, mg_tiles
from core.blocked_moments import bm_column_mean, bm_centered_gram_panels, bm_centered_cross_panels
from gemm.contract import contract_leaf_size
from x_decomp.ops import ld, st, ldi, fd, i2f, fa, fs, fm, fabs, shuffle, fmad, flog, fill, copy, row_dot, mean_of
from x_decomp.ops import sti, fmax, fmin, fsqrt
from std.atomic import Atomic
from x_linear.sgd import (
    sgd_loss, sgd_dloss, sgd_reg_block, _sgd_target, _clip_one,
    ws_mul, ws_div, ws_decay, ws_clip, WS_RESET, ff_add, oc_hinge, oc_offset,
    L_HINGE, LR_INVSCALING, P_NONE, P_EN,
)
from checks.numerics import identical_pow
from core.classical_identical_controls.linear_controls import C13_FOLD_STATS
from x_linear.finite_device import XLIN_IDN_DEV_FINITE, xlin_finite_device, xlin_finite_host
from core.admitted_finite_status import enqueue_finite_word
from x_linear.witness import Witness, witness_end, WITNESS_TRIES
from x_linear.glm_ydom import XLIN_GLM_DEV_YDOM, GLM_YDOM_REFUSED, glm_ydom_bad
# lane w749a: the GLM prologue's kernels (moved out, one copy for both solvers' grids) and the solver='lbfgs' grid
from x_linear.glm_init_device import glm_ydom_kernel, glm_init_parts_kernel, glm_init_finish_kernel
from x_linear.glm_lbfgs import GLM_IP_SOLVER, GLM_SOLVER_LBFGS
from x_linear.glm_lbfgs_grid import glm_lbfgs_fit_grid
from x_linear.sgd_end import sgd_ys_kernel, sgd_iota_kernel, sgd_perm_kernel, sgd_mb_end_kernel, sgd_mb_res_kernel, sgd_ps_end_kernel, sgd_ps_res_kernel, SGD_END_ST, SGD_END_TPB, SGD_MB_FLAGS, SGD_MB_WORDS
from x_linear.sgd_end import sgd_mb_ovr_act_kernel, sgd_mb_ovr_res_kernel, sgd_flags_crit_kernel, sgd_live_crit_kernel
from x_linear.sgd_loop_words import sgd_loop_store
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
# lane n3b-sgd-on-program-fit: the SGD epochs on the executor's bounded device loop
from core.bounded_loop import LoopTimers, fit_epochs_per_read
from core.bounded_loop_device import LoopOutcome, LoopRegisters, LoopStep, bounded_device_loop, loop_lap
from x_linear.vfold import vscratch
from x_linear.sgd import LR_INVSCALING
from x_linear.sgd import SGD_IP_WARM, SGD_IP_T0, SGD_IP_EPOCH_BASE, SGD_IP_HISTORY
from x_linear.sgd import SGD_IP_AVG, SGD_IP_AVG_U, SGD_IP_VAL, sgd_avg_span, sgd_avg_into
from x_linear.sgd_end import (
    sgd_perm_es_kernel, sgd_val_den_kernel, sgd_mb_val_kernel, sgd_ps_val_kernel, sgd_avg_res_kernel,
    sgd_mb_end_es_kernel, sgd_ps_end_es_kernel,
)
from x_linear.sgd_loop_words import sgd_history_word, sgd_avg_word
from x_linear.sgd import (
    sgd_batch, mb_dot, mb_oc_mode, mb_oc_row, oc_delta, oc_count, oc_count_tie, oc_hinge_at, mb_oc_bias_step,
)
# TOMBSTONE: MOJOLEARN_SGD_PERC_AVG (loser) deleted 2026-11-15 by lane/expdel-03-linear (sgd_perc_avg_on, sgd_perc_avg_from, x_linear/sgd_avg.mojo); code recoverable at 8b2e35c54e.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_PERC_AVG.patch; record in docs/TOMBSTONES.md.
from x_linear.sgd import sgd_mb_on, mb_sub_size, mb_dblk, mb_row, mb_row_dot, mb_rowsq, mb_block_dot, MB_DBLK, LR_PA1, LR_PA2, mb_part, mb_step, mb_bias_step, mb_subs, mb_eta, mb_optimal_init, mb_penalty, LR_OPTIMAL, LR_ADAPTIVE, P_L2, P_L1
from x_linear.bayes import bayes_wy_part, bayes_wx_part, bayes_wgram_part, bayes_wxty_part, bayes_wvar_part, bayes_coef_one
from x_linear.bayes import bayes_coef, bayes_step, bayes_finish, _sse_part, bayes_eig_place, bayes_eig_prep, bayes_yvar_part, GRAM_SSE_TRUST, BAYES_EIGH_REFUSAL
from x_linear.bayes import bayes_posterior_cell, ard_std_row, bayes_factor_std_row, bayes_score_final
from x_linear.bayes_words import bayes_out_words, BAYES_FP_WORDS
from x_decomp.eigh_ops import eigh_op_dense, eigh_op_dense_words
from x_linear.classical_fold_stats import fold_stat_words, kfold_mean_cell, kfold_gram_cell, kfold_combine_unit
from x_linear.ridgecv import kf_start, kf_end, kf_mean, kf_cross, kf_solve, kf_pred, kf_ff_solve
from x_linear.ridgecv import kf_leaves_fold, kf_mean_leaf, kf_score_word, kf_sq_leaf  # lane w999: the float64 held-out R^2
from core.d64_words import dadd, ddiv, dfrom_int
from x_linear.ridge import ridge_ff_unit, ridge_ff_units, ridge_ff_solve, RIDGE_IP_PER_TARGET
from x_linear.ridge import RIDGE_IP_POSITIVE, RIDGE_IP_MAX_ITER  # positive=True (lane w708)
from x_linear.ridge_positive import NN_UNTRUSTED, NN_CUT
from x_linear.tops import t_fold_fa_staged, t_fold_fa_blocked, fold_parts, fold_blocks, FOLD_BLOCK
from x_linear.glm import (
    _unit, _glm_deriv_row, _glm_cell, _glm_slot_count, _glm_slot_cell, GLM_LINK_LOG, GLM_STALL_ITERS,
    glm_g_item, glm_h_item, glm_fwd_col, glm_back_col, glm_slope_part, glm_slope_blocks,
    _glm_cell_part, _glm_cell_store, glm_den, glm_start, glm_start_of,
)
from x_linear.tops import upper_cell, fold_fa, chain_cfmad, chain_fmad
from x_linear.logcv_grid import logcv_fit_grid, lcv_fold_ids_device
from x_linear.logcv import lcv_caller_folds
from x_linear.huber_grid import huber_fit_grid
# `huber_fit_fast` (x_linear/huber_fast.mojo) and `enetcv_fast` (x_linear/enetcv_fast.mojo) are fast-only and are
# NOT imported at module scope: each import is function-local, inside the fast branch of `fit_device` that
# calls it. The Huber switch is read from its own module, which every build reads.
from x_linear.huber_fast_switch import HUBER_DEVICE_LBFGS
from x_linear.dispatch import ALGO_HUBER, ALGO_ENETCV
from x_linear.fast_gram import fast_gram_into, XL_RIDGE_FAST_GRAM
from x_linear.sgdoc_tail import sgdoc_centered
from x_linear.cls1_fast import (
    C1_TPB, C1_BATCH, C1_BAYES_STATE, BAYES_CLS1_STATS, BAYES_CLS1_PARTS, BAYES_CLS1_BATCH,
    RIDGE_CLS1_CODES, c1_sq_parts_kernel, c1_sum_parts_kernel, c1_dev_parts_kernel, c1_codes_targets_kernel,
)
from x_linear.dispatch import ALGO_LOGCV
from x_linear.team import LINEAR_TPB, team_work, device_team, solo, team_barrier
from x_linear.dispatch import ALGO_ISOTONIC, ALGO_ISOTONIC_PREDICT, ALGO_QUANTILE
from x_linear.quantile_grid import quantile_fit_grid
from x_linear.dispatch import ALGO_QUANTILE_LP  # lane w747a
from x_linear.quantile_lp_device import quantile_lp_device
from x_linear.ard_grid import ard_fit_grid
from x_linear.ridge_grid import ridge_fit_grid, ridge_positive_grid
from x_linear.lars import lars_fit
from x_linear.lars import lars_jitter_row, LARS_FP_JITTER, LARS_IP_SEED  # lane w706: `lars_jitter_kernel`
from x_linear.lars import LARS_GIVEN_GRAM, LARS_GIVEN_XTY  # lane w850: Lars given its Gram matrix or X'y
from x_linear.lars import LARS_FLOOR, LARS_GRAM, LARS_IP_WORDS  # lane w550-a3: lars_path_gram's request (`_lars_gram_device`)
from x_linear.cd import ECV_IP_PATH  # lane w550-a3: enet_path / lasso_path's request (the grid route only)
from x_linear.cd import ECV_IP_GRAM  # lane w742: a CV fit given a Gram matrix (the grid route only)
# lane w550-a3a: isotonic_regression's ordered fit (no x) on the isotonic grid
from x_linear.isotonic import iso_ordered_one, ISO_IP_ORDERED
from x_linear.isotonic import ISO_ORDERED_POOLS, iso_pool_store, iso_pool_weight  # lane w830: SciPy's pools
# lane w550-a3a: XL_OP_RESIDUE / XL_OP_HITS / XL_OP_CODED_XTY (x_linear/path_sums.mojo bodies as kernels)
from x_linear.path_sums import residue_cell, residue_sum_part, hits_part, hits_blocks, coded_xty_part, path_sum_blocks
# lane w708b: the weighted hits (accuracy_score's one body of its weighted sums)
from x_linear.path_sums import hits_match
from x_metrics.common import sti as sti_word
from x_metrics.tail import ld64, st64
from x_metrics.wsum import wsum_blocks, wsum_fold_at, wsum_fold_units, wsum_leaf_at
from x_linear.dispatch import LINK_IDENTITY
from x_linear.isotonic_words import ISO_OOB_REFUSAL
from x_linear.isotonic import iso_predict_one, iso_oob_flag, OOB_RAISE, iso_gather_one, iso_group, ISO_CHUNK, iso_pava_chunk, iso_pava_merge, iso_pava_levels, iso_reverse_one, iso_clip_one, iso_keep
from std.memory import bitcast
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.kernel_matrix import TARGET_COLUMN, lib_smem_page_fits_for
from core.resident_upload_count import RUC_ISOTONIC, RUC_X_LINEAR, resident_upload_note


@always_inline
def linear_ctx() raises -> DeviceContext:
    """The family's one context, which is the session's (core/session_context.mojo; lanes w923, w928: a slot of the
    family's own held a second copy of it), so a hand-off slot over a session's tensor is read on the queue that wrote
    it. One published read a call, as the family's own slot was."""
    return sequence_ctx()


def xl_words_there(ctx: DeviceContext, word: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
    """`words` 32-bit words an entry reads and never writes: one upload of the host words at `word`, or, for THE FOLD X
    WORD of a slot (core/fold_x_device.mojo), the slot where it lies. The queries of a cross-validated fit ask for the same
    test rows at every candidate, and each copied the slot. The entry waits before it returns, so the slot outlives it."""
    if words > 0 and fold_x_here(ctx, word):
        return fold_x_view(word, words)
    var made = ctx.enqueue_create_buffer[DType.float32](max(words, 1))
    if words > 0:
        fold_x_fill(ctx, made, word, words)
    return made^


#: FAST on Apple (lane/apple-fast-bayes, 2026-10-02): BayesianRidge's Gram
#: sse on the grid driver guarded by a reference row pass with an error
#: bound (`bayes_step_guard_kernel`), the guard x_linear/bayes.mojo
#: `bayes_ridge_fit` carries on the one-block fit. The FAST default since the
#: M3 A/B 2026-10-02 (istella: NaN -> finite, r2 equal to the row-pass arm).
#: IDENTICAL and the other vendors never compile the branch.
# TOMBSTONE: MOJOLEARN_BAYES_GRID_GUARD_OFF (old path of the FAST Apple default, EXP:249 KEPT 269ffa57a) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at f7077f3ddc.
# Restore: git apply experiments/removed/MOJOLEARN_BAYES_GRID_GUARD_OFF.patch; record in docs/TOMBSTONES.md.
comptime BAYES_GRID_GUARD = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
)


def lars_path_kernel[FLOOR: Bool](
    x: FP, y: FP, d: Int32, ip: IP, fp: FP, res: FP, fw: FP, iw: IP, tw: FP, wf: IP, woff: Int32, nonce: Int32,
):
    """One block team: LARS's d x d path (x_linear/lars.mojo `lars_fit`, the
    moments already in fw; ip[6] the row count for the alpha scale). No row
    pass runs here (cgr-linear: the one-block fit kernel is gone). FLOOR: a
    request with LARS_FLOOR (eps above 1e-7), chosen once per launch."""
    var t = device_team(tw, 0, 3, 0)
    lars_fit[FLOOR](t, x, y, ldi(ip, 6), Int(d), ip, fp, res, fw, iw)
    witness_end(wf, woff, nonce)


def lars_jitter_kernel(y: FP, n: Int32, jitter: Float32, seed: UInt32):
    """Row i: Lars / LassoLars `jitter`'s noise added to the target on the device (x_linear/lars.mojo
    `lars_jitter_row`)."""
    var i = Int(block_idx.x) * LINEAR_TPB + Int(thread_idx.x)
    if i < Int(n):
        lars_jitter_row(y, i, jitter, seed)


def _ridge_device(
    var ctx: DeviceContext, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int,
    ip: List[Int32], fp: List[Float32], n_out: Int, res: FP, kept: Int = 0,
) raises:
    """Ridge on the grid (x_linear/ridge_grid.mojo), then the float-float
    refit when the float32 factor was not trusted (status 1). `kept` (lane
    w708c; 0: none): XL_OP_FIT's fourth address, `ridge_fit_grid`. X is
    host words (one upload) or THE FOLD X WORD (core/fold_x_device.mojo): a
    device slot, a search's fold among them, read where it lies (the grid
    reads X and never writes it). One synchronize at the end."""
    var dx = xl_words_there(ctx, Int(x), n_x)
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
    if n_y > 0:
        # lane w550-a3a: host words (the one upload as before) or a fold X word (RidgeClassifierCV's split codes and
        # row weights taken on the device)
        fold_x_fill(ctx, dy, Int(y), n_y)
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(ctx, dx, n_x, y, n_y)
    var dxp = FP(unsafe_from_address=Int(dx.unsafe_ptr()))
    var dyp = FP(unsafe_from_address=Int(dy.unsafe_ptr()))
    # ip[4] == 1 means y holds the n int32 class codes (RidgeClassifier),
    # then the n sample weights when ip[3]; the +-1 targets are built here on
    # the device (x_linear/cls1_fast.mojo), the weights copied after them
    # (every column since lane pyglue-numeric: Python built the targets)
    var dyt = ctx.enqueue_create_buffer[DType.float32](1)
    if len(ip) > 4 and Int(ip[4]) == 1 and n > 0:
        var t_c = Int(ip[0])
        var has_sw = Int(ip[3]) != 0
        dyt = ctx.enqueue_create_buffer[DType.float32](n * t_c + (n if has_sw else 0))
        ctx.enqueue_function[c1_codes_targets_kernel](
            dy.unsafe_ptr().unsafe_bitcast[Int32](), Int32(n), Int32(t_c), dyt.unsafe_ptr(),
            grid_dim=(n + C1_TPB - 1) // C1_TPB, block_dim=C1_TPB,
        )
        if has_sw:
            ctx.enqueue_copy(dst_buf=dyt.create_sub_buffer[DType.float32](n * t_c, n),
                             src_buf=dy.create_sub_buffer[DType.float32](n, n))
        dyp = FP(unsafe_from_address=Int(dyt.unsafe_ptr()))
    # alpha_per_target (lane w708; ip[RIDGE_IP_PER_TARGET], a shorter request has none): one compare a fit
    if len(ip) > RIDGE_IP_PER_TARGET and ip[RIDGE_IP_PER_TARGET] != 0:
        ridge_fit_grid[True](ctx.copy(), dxp, dyp, n, d, ip, fp, n_out, res)
    else:
        ridge_fit_grid[False](ctx.copy(), dxp, dyp, n, d, ip, fp, n_out, res, kept)
    # lane/neural-pass93: the float-float refit on the grid
    var t_n = Int(ip[0])
    var a_n = Int(ip[2])
    var sidx = t_n * d + t_n + 2 + a_n
    if n_out > sidx and res.unsafe_load(sidx) == Float32(1):
        # positive=True (lane w708): the refit is the non-negative one (its tolerance after the alphas, its step cap)
        var positive = len(ip) > RIDGE_IP_MAX_ITER and ip[RIDGE_IP_POSITIVE] != 0
        _ridge_ff_grid(ctx, dxp, dyp, n, d, t_n, Int(ip[1]) != 0, len(ip) > 3 and Int(ip[3]) != 0,
                       res.unsafe_load(t_n * d + t_n), res, sidx, positive, fp[a_n] if positive else Float32(0),
                       Int(ip[RIDGE_IP_MAX_ITER]) if positive else 0)
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = dyt^


def decision_kernel(x: FP, wb: FP, n: Int32, d: Int32, k: Int32, link: Int32, res: FP):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n) * Int(k):
        var i = t // Int(k)
        var c = t % Int(k)
        res.unsafe_store(t, decision_one(x, i, Int(d), wb, c, Int(link)))
# TOMBSTONE: MOJOLEARN_RIDGE_FAST_CLS1_PREDICT (DROPPED-noise) deleted 2026-10-03 by 9decae29f; code recoverable at 9decae29f^.
# Restore: git apply experiments/removed/MOJOLEARN_RIDGE_FAST_CLS1_PREDICT.patch; record in docs/TOMBSTONES.md.


comptime XG_TPB = 256


def _xg_blocks(count: Int) -> Int:
    return (count + XG_TPB - 1) // XG_TPB


def xg_means_kernel(x: FP, n: Int32, d: Int32, fi: Int32, fw: FP, wf: IP, woff: Int32, nonce: Int32):
    """`t_col_means` as a grid: thread j folds column j ascending
    (`fold_fa`) and divides by n, the same statements; zeros without an
    intercept, as `lars_fit` fills them."""
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if j < Int(d):
        if fi != 0:
            st(fw, j, fd(fold_fa(x, j, Int(d), Int(n)), i2f(Int(n))))
        else:
            st(fw, j, Float32(0))
    witness_end(wf, woff, nonce)


def xg_gram_kernel(x: FP, n: Int32, d: Int32, fw: FP, lo: Int32, cnt: Int32, src: FP, dst: FP,
                   wf: IP, woff: Int32, nonce: Int32):
    """`t_centered_gram` as a grid (lane/neural-net-experiment, 2026-09-30,
    the classical pass): one thread per upper-triangle cell, each the same
    `chain_cfmad` over the rows ascending from the means in fw[0, d), into
    G at fw[d, d + d*d). The team form ran the same chains on ONE block of
    256 threads, 96 chains of a million rows per thread at 220 features:
    15.4 s on an L40S for `lars` on istella (bench_board 0.8.25) against
    cuML's 0.064. Per cell the chain is unchanged, so the bits are the
    team form's; only the thread that runs it differs."""
    var dd = Int(d)
    var cells = dd * (dd + 1) // 2
    var c = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if c < cells:
        var jk = upper_cell(c, dd)
        var j = jk[0]
        var k = jk[1]
        # rows [lo, lo + cnt) resuming the cell's chain from `src` (lane/
        # neural-pass131: the Apple slices; one slice of every row elsewhere)
        var init = ld(src, dd + j * dd + k) if lo > 0 else Float32(0)
        var acc = chain_cfmad(x, Int(lo) * dd + j, dd, ld(fw, j), x, Int(lo) * dd + k, dd, ld(fw, k), Int(cnt), init)
        st(dst, dd + j * dd + k, acc)
        st(dst, dd + k * dd + j, acc)
    witness_end(wf, woff, nonce)



# lane/neural-pass131 (2026-10-02): BayesianRidge's iterations with the sse
# on the grid. The fit kernel ran every iteration's sse (a row pass: each
# row's residual, then FOLD_BLOCK partials folded in order) on its one
# block: the peer's L40S, istella 1M x 220 standardized (300 iterations):
# 43.4 s, 141 ms an iteration. Here one block runs `bayes_prep` (the
# statistics, the eigendecomposition, the first coefficients); then per
# iteration a thread per row writes its residual (`_t_sse`'s statements),
# a thread per block its partial (`_sse_part`), and one thread folds them
# (`fold_parts`) and runs `bayes_step` (and the next coefficients); the
# host reads the stop word. `bayes_ridge_fit`'s statements in its order.
def bayes_yparts_kernel(y: FP, n: Int32, yparts: FP, state: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread b: row block b's target sum from zero (`fold_fa`, rows
    ascending), the partials `bayes_ymean` folds blocks ascending; thread 0
    also writes the row count (wsum) into state[3]."""
    var b = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if b < fold_blocks(nn):
        var lo = b * FOLD_BLOCK
        st(yparts, b, fold_fa(y, lo, 1, min(FOLD_BLOCK, nn - lo)))
    if b == 0:
        st(state, 3, i2f(nn))
    witness_end(wf, woff, nonce)

def bayes_yvar_parts_kernel(y: FP, n: Int32, yparts: FP, vparts: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread b: row block b's squared deviations from the blocked mean
    (`bayes_yvar_part`), the partials `bayes_yvar` folds."""
    var b = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    var nb = fold_blocks(nn)
    if b < nb:
        var m = fd(fold_parts(yparts, 0, nb), i2f(nn))
        var lo = b * FOLD_BLOCK
        st(vparts, b, bayes_yvar_part(y, m, lo, min(FOLD_BLOCK, nn - lo)))
    witness_end(wf, woff, nonce)

def bayes_xty_kernel(x: FP, y: FP, n: Int32, d: Int32, fi: Int32, fw: FP, yparts: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread j: X'y_j on centered data, `bayes_prep`'s team statement
    (`chain_cfmad` over the rows ascending, from the means at fw[0, d) and
    the blocked target mean), into fw[d + d*d + j]."""
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var nn = Int(n)
    if j < dd:
        var ym = fd(fold_parts(yparts, 0, fold_blocks(nn)), i2f(nn)) if fi != 0 else Float32(0)
        st(fw, dd + dd * dd + j, chain_cfmad(x, j, dd, ld(fw, j), y, 0, 1, ym, nn))
    witness_end(wf, woff, nonce)

# cgr-linear: weighted BayesianRidge's statistics on the grid, the blocked
# order of x_linear/bayes.mojo's host branch (w at y + n): row-block
# partials, a thread per (statistic, block), then a thread per statistic
# folding them blocks ascending.
def bayes_wparts_kernel(y: FP, n: Int32, yparts: FP, wparts: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread b: block b's sum w y and sum w from zero."""
    var b = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if b < fold_blocks(nn):
        var lo = b * FOLD_BLOCK
        var cnt = min(FOLD_BLOCK, nn - lo)
        st(yparts, b, bayes_wy_part(y, nn, lo, cnt))
        st(wparts, b, fold_fa(y, nn + lo, 1, cnt))
    witness_end(wf, woff, nonce)

def bayes_wvar_parts_kernel(y: FP, n: Int32, yparts: FP, wparts: FP, vparts: FP, state: FP,
                            wf: IP, woff: Int32, nonce: Int32):
    """Thread b: block b's sum w (y - m)^2 (m the weighted mean); thread 0
    also writes sum(w) into state[3]."""
    var b = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    var nb = fold_blocks(nn)
    if b < nb:
        var wsum = fold_parts(wparts, 0, nb)
        var m = fd(fold_parts(yparts, 0, nb), wsum)
        var lo = b * FOLD_BLOCK
        st(vparts, b, bayes_wvar_part(y, nn, m, lo, min(FOLD_BLOCK, nn - lo)))
        if b == 0:
            st(state, 3, wsum)
    witness_end(wf, woff, nonce)

def bayes_wx_parts_kernel(x: FP, y: FP, n: Int32, d: Int32, mparts: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread (column, block): sum w x_j over the block from zero."""
    var t = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    var dd = Int(d)
    var nb = fold_blocks(nn)
    if t < dd * nb:
        var j = t % dd
        var b = t // dd
        var lo = b * FOLD_BLOCK
        st(mparts, j * nb + b, bayes_wx_part(x, y, nn, dd, j, lo, min(FOLD_BLOCK, nn - lo)))
    witness_end(wf, woff, nonce)

def bayes_wmeans_kernel(n: Int32, d: Int32, fi: Int32, mparts: FP, wparts: FP, fw: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread j: the weighted mean of column j into fw[j] (0 without an intercept)."""
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nb = fold_blocks(Int(n))
    if j < Int(d):
        if fi != 0:
            st(fw, j, fd(fold_parts(mparts, j * nb, nb), fold_parts(wparts, 0, nb)))
        else:
            st(fw, j, Float32(0))
    witness_end(wf, woff, nonce)

def bayes_wgram_parts_kernel(x: FP, y: FP, n: Int32, d: Int32, fi: Int32, fw: FP, yparts: FP, wparts: FP,
                             gparts: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread (statistic, block): an upper cell of the weighted centered Gram,
    or (after the cells) a column of the weighted centered X'y."""
    var t = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    var dd = Int(d)
    var nb = fold_blocks(nn)
    var cells = dd * (dd + 1) // 2
    var stats = cells + dd
    if t < stats * nb:
        var c = t % stats
        var b = t // stats
        var lo = b * FOLD_BLOCK
        var cnt = min(FOLD_BLOCK, nn - lo)
        if c < cells:
            var jk = upper_cell(c, dd)
            st(gparts, c * nb + b, bayes_wgram_part(x, y, nn, dd, fw, jk[0], jk[1], lo, cnt))
        else:
            var ym = fd(fold_parts(yparts, 0, nb), fold_parts(wparts, 0, nb)) if fi != 0 else Float32(0)
            st(gparts, c * nb + b, bayes_wxty_part(x, y, nn, dd, fw, c - cells, ym, lo, cnt))
    witness_end(wf, woff, nonce)

def bayes_wgram_fin_kernel(n: Int32, d: Int32, gparts: FP, fw: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread per statistic: its partials folded blocks ascending, into G at
    fw[d, d + d*d) (both halves) or X'y at fw[d + d*d + j]."""
    var c = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var nb = fold_blocks(Int(n))
    var cells = dd * (dd + 1) // 2
    if c < cells + dd:
        var v = fold_parts(gparts, c * nb, nb)
        if c < cells:
            var jk = upper_cell(c, dd)
            st(fw, dd + jk[0] * dd + jk[1], v)
            st(fw, dd + jk[1] * dd + jk[0], v)
        else:
            st(fw, dd + dd * dd + (c - cells), v)
    witness_end(wf, woff, nonce)

#: BayesianRidge iterations between host reads of the stop word off Apple
#: (lane n2-cd-qn-glm-loops; the FAST Apple batch is C1_BATCH = 8 too)
comptime BAYES_IDN_READ = 8


def bayes_coef_kernel(fw: FP, res: FP, d: Int32, state: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread j: the next iteration's coefficient j (`bayes_coef_one`, lambda
    and alpha from state) unless the step stopped (its final update wrote them)."""
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if j < Int(d) and ld(state, 5) == Float32(0):
        st(res, j, bayes_coef_one(fw, Int(d), j, fd(ld(state, 1), ld(state, 0))))
    witness_end(wf, woff, nonce)

def _bayes_eig_refused(ctx: DeviceContext, deig: DeviceBuffer[DType.int32]) raises -> Bool:
    """BayesianRidge's eigh status word (`eigh_op_dense`'s, nonzero when the
    Jacobi did not converge or met a NaN), read home: one word, one wait."""
    var h = ctx.enqueue_create_host_buffer[DType.int32](2)  # the status word, then the op's gate
    ctx.enqueue_copy(dst_buf=h, src_buf=deig)
    ctx.synchronize()
    var bad = Int(h.unsafe_ptr().unsafe_load(0)) != 0
    _ = h^
    return bad


def bayes_eig_kernel(fw: FP, fp: FP, res: FP, ip: IP, d: Int32, nb: Int32, yparts: FP, vparts: FP, tw: FP,
                     state: FP, ew: FP, ev: FP, est: IP, wf: IP, woff: Int32, nonce: Int32):
    """One block team: the d x d half of the prep after the executor eigh op
    (`eigh_op_dense` on a copy of G, enqueued just before: w ascending in
    ew, V in ev, its status word est; lane n9b-device-svd-qr, was the
    team's cyclic Jacobi): the answer placed (`bayes_eig_place`), V'X'y, the
    starting alpha and lambda (`bayes_eig_prep`) and the first
    coefficients. Every row pass ran on the grid kernels above; this block
    folds only the nb row-block partials. An unconverged eigh (or a cut
    Jacobi launch: its block's mark stays -1) withholds the Metal witness,
    so the unit reruns and then raises on Apple."""
    var a = ALGO_BAYES
    var dd = Int(d)
    var t = device_team(tw, 0, team_rows(a, ip), team_own(a, dd))
    bayes_eig_place(t, fw, ew, ev, dd)
    var wsum = ld(state, 3)
    var yvar = fd(fold_parts(vparts, 0, Int(nb)), wsum)
    var al = bayes_eig_prep(t, fw, fp, dd, yvar)
    var ratio = fd(al[1], al[0])
    for j in range(t.tid, dd, t.nt):
        st(res, j, bayes_coef_one(fw, dd, j, ratio))
    if t.lead():
        var ym = fd(fold_parts(yparts, 0, Int(nb)), wsum) if ldi(ip, 1) != 0 else Float32(0)
        st(state, 0, al[0])
        st(state, 1, al[1])
        st(state, 2, ym)
        st(state, 5, Float32(0))
    if ldi(est, 0) == 0:
        witness_end(wf, woff, nonce)

def bayes_resid_kernel(x: FP, y: FP, n: Int32, d: Int32, fw: FP, res: FP, state: FP, rows: FP, wf: IP, woff: Int32, nonce: Int32):
    """Row i's residual; a stopped fit (state[5] != 0) writes nothing, so
    iterations queue past the stop (lane n2-cd-qn-glm-loops)."""
    var i = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if i < Int(n) and ld(state, 5) == Float32(0):
        var dd = Int(d)
        var p = Float32(0)
        for j in range(dd):
            p = fmad(fs(ld(x, i * dd + j), ld(fw, j)), ld(res, j), p)
        st(rows, i, fs(fs(ld(y, i), ld(state, 2)), p))
    witness_end(wf, woff, nonce)

def bayes_part_kernel(rows: FP, y: FP, n: Int32, sw: Int32, parts: FP, state: FP, wf: IP, woff: Int32, nonce: Int32):
    """Row block bk's sse partial; gated on state[5] like `bayes_resid_kernel`."""
    var bk = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if bk < fold_blocks(nn) and ld(state, 5) == Float32(0):
        var lo = bk * FOLD_BLOCK
        st(parts, bk, _sse_part(rows, y, nn, sw != 0, lo, min(FOLD_BLOCK, nn - lo)))
    witness_end(wf, woff, nonce)

def bayes_step_kernel(fw: FP, res: FP, fp: FP, d: Int32, nb: Int32, parts: FP, state: FP, it: Int32, wf: IP, woff: Int32, nonce: Int32):
    """One thread: the nb row-block sse partials folded blocks ascending,
    then the scalar update (`bayes_step`, O(d) folds); `bayes_coef_kernel`
    then writes the next coefficients a thread each. A stopped fit (state[5]
    != 0) does nothing; a live step stores the iterations run, it + 1, into
    state[8], so the host reads the count with the stop word once per
    BAYES_IDN_READ iterations (lane n2-cd-qn-glm-loops)."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0 and ld(state, 5) == Float32(0):
        var sse = fold_parts(parts, 0, Int(nb))
        var r = bayes_step(fw, res, Int(d), fp, ld(state, 1), ld(state, 0), sse, ld(state, 3), Int(it))
        st(state, 0, r[1])
        st(state, 1, r[0])
        st(state, 5, Float32(r[2]))
        st(state, 8, i2f(Int(it) + 1))
    witness_end(wf, woff, nonce)

#: FAST on Apple (lane/apple-fast-classical, re-expressed on the grid
#: driver above): x_linear/bayes.mojo `X_LINEAR_GRAM_SSE`. The iteration's
#: sse from the normal equations in the eigenbasis (yy - sum_k (2 z_k vty_k
#: - ev_k z_k^2), z_k = vty_k / (ev_k+ + lam/alpha)) in place of the row
#: pass (`bayes_resid_kernel` + `bayes_part_kernel`): O(d) an iteration on
#: one thread. yy = |y - ym|^2 once, on the grid (`bayes_yy_parts_kernel`).
#: hip[5] turns it on (always, on that build; the run-time off-switch was deleted 2026-12-02).
#: IDENTICAL and the other vendors never compile it.
def bayes_yy_parts_kernel(y: FP, n: Int32, state: FP, parts: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread b: row block b's |y - ym|^2 from zero (ym = state[2])."""
    var b = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if b < fold_blocks(nn):
        var ym = ld(state, 2)
        var lo = b * FOLD_BLOCK
        var acc = Float32(0)
        for i in range(lo, lo + min(FOLD_BLOCK, nn - lo)):
            var r = fs(ld(y, i), ym)
            acc = fmad(r, r, acc)
        st(parts, b, acc)
    witness_end(wf, woff, nonce)

def bayes_step_gram_kernel(fw: FP, res: FP, fp: FP, d: Int32, nb: Int32, yyparts: FP, state: FP, it: Int32,
                           wf: IP, woff: Int32, nonce: Int32):
    """One thread: the sse from the eigenbasis (the coefficients in res are
    `bayes_coef`'s from state's lambda and alpha), then `bayes_step_kernel`'s
    update."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        var dd = Int(d)
        var gg = dd
        var vty = gg + dd * dd + dd + dd * dd
        var tmp = vty + 2 * dd
        var yy = fold_parts(yyparts, 0, Int(nb))
        var lam = ld(state, 1)
        var alpha = ld(state, 0)
        var ratio = fd(lam, alpha)
        var acc = Float32(0)
        for k in range(dd):
            var v = ld(fw, vty + k)
            var z = fd(v, fa(ld(fw, tmp + k), ratio))
            acc = fa(acc, fs(fm(fm(Float32(2), z), v), fm(ld(fw, gg + k * dd + k), fm(z, z))))
        var sse = fmax(fs(yy, acc), Float32(0))
        var r = bayes_step(fw, res, dd, fp, lam, alpha, sse, ld(state, 3), Int(it))
        st(state, 0, r[1])
        st(state, 1, r[0])
        st(state, 5, Float32(r[2]))
        if r[2] == 0:
            bayes_coef(fw, res, dd, r[0], r[1])
    witness_end(wf, woff, nonce)

#: FAST on Apple, the default (`BAYES_GRID_GUARD`, lane/apple-fast-bayes):
#: `bayes_step_gram_kernel`'s sse relative to a REFERENCE row pass, as
#: x_linear/bayes.mojo `bayes_ridge_fit` guards the one-block fit. The plain yy - sum_k (2 z_k vty_k - ev_k z_k^2) cancelled
#: to below zero on istella (220 features, near-null Gram directions with
#: f32 noise eigenvalues, z huge along them): sse clamped to 0, alpha to inf,
#: coef NaN. With s0 the sse of the last row pass (`bayes_resid_kernel` +
#: `bayes_part_kernel`, state[4]) at z0 (the host's sse scratch
#: fw[3dd + 5d, +d), unused on the device, n >= d) the next iteration's sse
#: is s0 + sum_k dz_k (ev_k (z_k + z0_k) - 2 vty_k), dz = z - z0, with a
#: bound taking every eigenvalue off by 2^-12 (|ev_k| + max |ev|): when it
#: could move sse by more than 2^-8 of itself (or sse is not positive or
#: finite) the next iteration makes the row pass, which becomes the
#: reference. The step computes the candidate for the coefficients it
#: writes, so the host's existing read of state (the stop word) also carries
#: the verdict (state[6], 1 = trusted) and the value (state[7]): no
#: device-to-host read beyond the grid driver's. IDENTICAL and the other
#: vendors never compile it.
def bayes_step_guard_kernel(fw: FP, res: FP, fp: FP, d: Int32, nb: Int32, parts: FP, state: FP, it: Int32,
                            fresh: Int32, wf: IP, woff: Int32, nonce: Int32):
    """One thread: the sse (fresh != 0: the nb row-block partials folded
    blocks ascending, the new reference at this iteration's z; else state[7],
    the trusted candidate), `bayes_step_kernel`'s update, then the candidate
    for the new coefficients into state[6] (1 = trusted) and state[7]."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        _bayes_step_guard_body(fw, res, fp, d, nb, parts, state, it, fresh)
    witness_end(wf, woff, nonce)


def c1_bayes_step_kernel(fw: FP, res: FP, fp: FP, d: Int32, nb: Int32, parts: FP, state: FP,
                         wf: IP, woff: Int32, nonce: Int32):
    """lane/apple-fast-gap-cls1 BAYES_CLS1_BATCH: `bayes_step_guard_kernel`
    with the stop (state[5]), the row-pass verdict (state[6] == 0: fresh)
    and the iteration count (state[8]) read on the device, so iterations
    queue in batches; a stopped fit no-ops."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0 and ld(state, 5) == Float32(0):
        var it = Int(ld(state, 8))
        var fresh = Int32(1) if ld(state, 6) == Float32(0) else Int32(0)
        _bayes_step_guard_body(fw, res, fp, d, nb, parts, state, Int32(it), fresh)
        st(state, 8, i2f(it + 1))
    witness_end(wf, woff, nonce)


def c1_bayes_state_init_kernel(state: FP):
    """BAYES_CLS1_BATCH: the first iteration makes the row pass (state[6] =
    0), no reference yet, the iteration count 0."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        st(state, 6, Float32(0))
        st(state, 7, Float32(0))
        st(state, 8, Float32(0))


def c1_bayes_resid_kernel(x: FP, y: FP, n: Int32, d: Int32, fw: FP, res: FP, state: FP, rows: FP,
                          wf: IP, woff: Int32, nonce: Int32):
    """BAYES_CLS1_BATCH: `bayes_resid_kernel` gated on the device (live
    while not stopped and the next sse is not trusted)."""
    var i = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if i < Int(n) and ld(state, 5) == Float32(0) and ld(state, 6) == Float32(0):
        var dd = Int(d)
        var p = Float32(0)
        for j in range(dd):
            p = fmad(fs(ld(x, i * dd + j), ld(fw, j)), ld(res, j), p)
        st(rows, i, fs(fs(ld(y, i), ld(state, 2)), p))
    witness_end(wf, woff, nonce)


def c1_bayes_finish_kernel(fw: FP, res: FP, d: Int32, fi: Int32, state: FP, wf: IP, woff: Int32, nonce: Int32):
    """BAYES_CLS1_BATCH: `bayes_finish_kernel` with the count from state[8]."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        bayes_finish(fw, res, Int(d), fi != 0, ld(state, 2), ld(state, 0), ld(state, 1), Int(ld(state, 8)))
    witness_end(wf, woff, nonce)


@always_inline
def _bayes_step_guard_body(fw: FP, res: FP, fp: FP, d: Int32, nb: Int32, parts: FP, state: FP, it: Int32,
                           fresh: Int32):
    """`bayes_step_guard_kernel`'s statements (one thread)."""
    if True:
        var dd = Int(d)
        var gg = dd
        var vty = gg + dd * dd + dd + dd * dd
        var tmp = vty + 2 * dd
        var z0 = 3 * dd * dd + 5 * dd
        var lam = ld(state, 1)
        var alpha = ld(state, 0)
        var sse: Float32
        if fresh != 0:
            sse = fold_parts(parts, 0, Int(nb))
            var ratio = fd(lam, alpha)
            for k in range(dd):
                st(fw, z0 + k, fd(ld(fw, vty + k), fa(ld(fw, tmp + k), ratio)))
            st(state, 4, sse)
        else:
            sse = ld(state, 7)
        var r = bayes_step(fw, res, dd, fp, lam, alpha, sse, ld(state, 3), Int(it))
        st(state, 0, r[1])
        st(state, 1, r[0])
        st(state, 5, Float32(r[2]))
        var trusted = Float32(0)
        var s = Float32(0)
        if r[2] == 0:
            bayes_coef(fw, res, dd, r[0], r[1])
            var ratio = fd(r[0], r[1])
            var emax = Float32(0)
            for k in range(dd):
                emax = fmax(emax, fabs(ld(fw, gg + k * dd + k)))
            var acc = Float32(0)
            var mag = Float32(0)
            for k in range(dd):
                var v = ld(fw, vty + k)
                var e = ld(fw, gg + k * dd + k)
                var z = fd(v, fa(ld(fw, tmp + k), ratio))
                var zo = ld(fw, z0 + k)
                var dz = fs(z, zo)
                var zs = fa(z, zo)
                acc = fmad(dz, fs(fm(e, zs), fm(Float32(2), v)), acc)
                mag = fmad(fabs(dz), fa(fm(fa(fabs(e), emax), fabs(zs)), fm(Float32(2), fabs(v))), mag)
            s = fa(ld(state, 4), acc)
            if fm(mag, GRAM_SSE_TRUST) <= s:
                trusted = Float32(1)
        st(state, 6, trusted)
        st(state, 7, s)

def bayes_score_open_kernel(state: FP):
    """compute_score's final residual pass (lane w520-s1a): reopens the stop word (state[5]) that gates
    `bayes_resid_kernel` / `bayes_part_kernel`, after the loop; nothing after reads it."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        st(state, 5, Float32(0))


def bayes_score_final_kernel(fw: FP, res: FP, fp: FP, d: Int32, nb: Int32, parts: FP, state: FP, iters: Int32,
                             wf: IP, woff: Int32, nonce: Int32):
    """One thread: the final coefficients' sse (the nb partials folded blocks ascending, the step kernels' fold) and
    compute_score's last entry (x_linear/bayes.mojo `bayes_score_final`, the host's statements)."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        var sse = fold_parts(parts, 0, Int(nb))
        # iters < 0: the count the device-side batches kept in state[8] (`c1_bayes_finish_kernel`'s)
        var count = Int(iters) if iters >= 0 else Int(ld(state, 8))
        bayes_score_final(fw, res, Int(d), fp, ld(state, 1), ld(state, 0), sse, ld(state, 3), count)
    witness_end(wf, woff, nonce)


def bayes_finish_kernel(fw: FP, res: FP, d: Int32, fi: Int32, state: FP, iters: Int32, wf: IP, woff: Int32, nonce: Int32):
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        bayes_finish(fw, res, Int(d), fi != 0, ld(state, 2), ld(state, 0), ld(state, 1), Int(iters))
    witness_end(wf, woff, nonce)


def bayes_posterior_kernel(fw: FP, res: FP, d: Int32, fi: Int32, wf: IP, woff: Int32, nonce: Int32):
    """One block after `bayes_finish_kernel` (lane mf-iterimp2): its threads
    split the d*d + 2d posterior cells (`bayes_posterior_cell`, each its own
    chain; the words the host's workers write)."""
    var dd = Int(d)
    for c in range(Int(thread_idx.x), dd * dd + 2 * dd, LINEAR_TPB):
        bayes_posterior_cell(fw, res, dd, fi != 0, c)
    witness_end(wf, woff, nonce)

#: Apple: the longest a guarded x_linear launch runs, in chain steps (the
#: grid Gram's row slices; x_linear/witness.mojo, lane/neural-pass131).
comptime XL_APPLE_SLICE_MACS = 1 << 27


#: lane/apple-fast-gram (2026-10-02), FAST on Apple, build-time switches
#: (`-D MOJOLEARN_X_LINEAR_LARS_FAST_GRAM`, `-D MOJOLEARN_X_LINEAR_RIDGE_FAST_GRAM`;
#: no env read on the fit path). Both are the FAST + Apple default since the M3
#: A/B (lane/apple-fast-gram 47ab9b791) and the re-A/B on lane head c338b88dd
#: (n=1, taxi, quality the same: lars 59.1 -> 15.1 ms, lasso-lars 59.1 ->
#: 14.2 ms, ridge-clf 168 -> 122 ms, ridge-cv 3,614 -> 37 ms); the `_OFF`
#: rollbacks were deleted 2026-11-15 (docs/TOMBSTONES.md), and the old
#: on-defines stay harmless:
#: LARS_FAST_GRAM builds Lars / LassoLars' means, centered Gram, X'y and y mean
#: with x_linear/fast_gram.mojo (row chunks x 32 x 32 tiles on the grid) instead
#: of main's moments grid (one block per 16-column tile pair, one serial chain
#: per cell: ONE block at taxi's 16 features) or the sliced `xg_gram_kernel`;
#: RIDGE_FAST_GRAM does the same for RidgeClassifier / RidgeCV's means, centered
#: Gram and X'Y, and for k-fold RidgeCV's fold Grams instead of `kf_cells_kernel`
#: (one thread per cell walking the fold's rows). Unweighted fits only.
# TOMBSTONE: MOJOLEARN_X_LINEAR_LARS_FAST_GRAM_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at 8d8b814530.
# Restore: git apply experiments/removed/MOJOLEARN_X_LINEAR_LARS_FAST_GRAM_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_XL_LARS_FAST_GRAM` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime XL_LARS_FAST_GRAM = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_XL_LARS_FAST_GRAM


#: lane/lars-grid-gram (2026-10-11), PROMOTED to the default 2026-10-11
#: (the A/B numbers, the lars istella regression and its fix, and the reason
#: at x_linear/lars.mojo `_lars_host_blocked_moments`): LARS / LassoLars' means, centered
#: Gram and X'y from core/blocked_moments.mojo (one block per leaf of rows,
#: binary-counter fold) instead of main's moments grid. NVIDIA, AMD, Apple
#: and the host column take the same fold (lane/apple-lars, 2026-10-12: the
#: Apple IDENTICAL column had kept main's grid and broke x-lars /
#: x-lasso-lars identity on every part). No Metal chunking is needed: the
#: blocked kernels put one block on each leaf of `contract_leaf_size(n)`
#: rows and fold in log2 levels, each launch far shorter than the moments
#: grid's one all-rows chain per cell it replaces, and they are unwitnessed
#: like that grid was (the setup loop below reruns them from zeroed fw when
#: the witnessed fit unit is cut).
# TOMBSTONE: MOJOLEARN_IDN_LARS_GRID_GRAM_OFF (old path: main's moments grid, 21x slower lars / lasso-lars taxi, 1.42 lasso-lars istella; A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_LARS_GRID_GRAM_OFF.ab-outcome-2.patch; record in docs/TOMBSTONES.md.


@always_inline
def _lars_fast_gram() -> Bool:
    return XL_LARS_FAST_GRAM


@always_inline
def _ridge_fast_gram() -> Bool:
    return XL_RIDGE_FAST_GRAM


# ------------------------------------------------ minibatch SGD on the grid (lane/neural-pass103)
# x_linear/sgd.mojo `sgd_mb_one` with each batch as three launches: the rows'
# loss derivatives (one thread a row), the gradient partials (one thread a
# (sub-block, column), sub-block-major so neighbouring threads read one row's
# words), the step (one thread a weight, the intercept and the objective).
# The epoch order (`sgd_perm_kernel`), the targets and the epoch end
# (x_linear/sgd_end.mojo) are the device's; the host enqueues an epoch's
# batches without a sync and reads two stop words.
# TOMBSTONE: MOJOLEARN_AFCL_L14 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 190fb2a092.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_L14.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_L14: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
comptime SGD_ROW_TPB = XG_TPB


@always_inline
def _sgd_row_blocks(rows: Int) -> Int:
    return max((rows + SGD_ROW_TPB - 1) // SGD_ROW_TPB, 1)


@always_inline
def _sgd_mb_rows_kernel_body(x: FP, ys: FP, idx: IP, start: Int32, bs: Int32, d: Int32, w: FP, bias: FP, loss: Int32,
                       eps: Float32, swp: FP, has_sw: Int32, wpos: Float32, wneg: Float32, has_cw: Int32,
                       dlv: FP, lv: FP, lr: Int32, eta0: Float32, dblk: Int32, ocm: Int32):
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r < Int(bs):
        var i = Int(idx.unsafe_load(Int(start) + r))
        if ocm != 0:
            # one-class (SGD_OC_MB_IMPLICIT): the float-float intercept's row
            var oc = mb_oc_row(mb_dot(x, i, Int(d), w, 0, Int(dblk)), ld(bias, 0), ld(bias, 1), Int(ocm),
                               ld(swp, i) if has_sw != 0 else Float32(1), has_sw != 0)
            st(dlv, r, oc[0])
            st(lv, r, oc[1])
            return
        var o = mb_row(x, ys, i, Int(d), w, 0, ld(bias, 0), Int(loss), eps, swp, has_sw != 0, wpos, wneg, has_cw != 0,
                       Int(lr), eta0, Int(dblk))
        st(dlv, r, o[0])
        st(lv, r, o[1])


def sgd_mb_rows_kernel(x: FP, ys: FP, idx: IP, start: Int32, bs: Int32, d: Int32, w: FP, bias: FP, loss: Int32,
                       eps: Float32, swp: FP, has_sw: Int32, wpos: Float32, wneg: Float32, has_cw: Int32,
                       dlv: FP, lv: FP, lr: Int32, eta0: Float32, dblk: Int32, ocm: Int32, gate: IP, wf: IP, woff: Int32,
                       nonce: Int32):
    if ldi(gate, 0) != 0:
        witness_end(wf, woff, nonce)
        return
    _sgd_mb_rows_kernel_body(x, ys, idx, start, bs, d, w, bias, loss, eps, swp, has_sw, wpos, wneg, has_cw, dlv, lv, lr, eta0,
                             dblk, ocm)
    witness_end(wf, woff, nonce)


@always_inline
def _oc_team_sum(cnt: IP, tid: Int, nt: Int, v: Int) -> Int:
    """The block's sum of each thread's count v (integers: exact in any
    order), the same on every thread."""
    sti(cnt, tid, v)
    team_barrier()
    var c = 0
    for u in range(nt):
        c += ldi(cnt, u)
    team_barrier()
    return c


@always_inline
def sgd_mb_oc_team(dlv: FP, lv: FP, bs: Int, eta: Float32, alpha: Float32, bsum: Bool, cnt: IP, tid: Int,
                   nt: Int) -> Float32:
    """x_linear/sgd.mojo `oc_solve` on one block (SGD_OC_MB_IMPLICIT, from
    lane/neural-pass139): each probe's count split over the threads (rows
    tid, tid + nt, ..; integer counts, so any split equals the host's),
    every thread folding the nt counts and taking the same branch; then
    each row's (dl, loss) at the step (`oc_hinge_at`). dlv holds the rows'
    margins on entry; each thread reads and rewrites only its own rows, so
    a caller whose rows pass used the same row-to-thread map needs no
    barrier before. Returns the step dhi. cnt: nt words."""
    var lo = 0
    var hi = bs
    while lo < hi:
        var mid = (lo + hi) // 2
        var c = _oc_team_sum(cnt, tid, nt, oc_count(dlv, tid, bs, nt, oc_delta(mid, bs, eta, alpha, bsum)))
        if mid >= c:
            hi = mid
        else:
            lo = mid + 1
    var dhi = oc_delta(lo, bs, eta, alpha, bsum)
    var dlo = dhi
    var cut = 0
    if lo > 0:
        dlo = oc_delta(lo - 1, bs, eta, alpha, bsum)
        var need = lo - _oc_team_sum(cnt, tid, nt, oc_count(dlv, tid, bs, nt, dhi))
        var a = 0
        var b = bs
        while a < b:
            var mid = (a + b) // 2
            if _oc_team_sum(cnt, tid, nt, oc_count_tie(dlv, tid, bs, nt, dhi, dlo, mid)) >= need:
                b = mid
            else:
                a = mid + 1
        cut = a
    for r in range(tid, bs, nt):
        var o = oc_hinge_at(ld(dlv, r), r, dhi, dlo, cut)
        st(dlv, r, o[0])
        st(lv, r, o[1])
    return dhi


def sgd_mb_oc_kernel(dlv: FP, lv: FP, bs: Int32, eta: Float32, alpha: Float32, bsum: Int32, cnt: IP, dlt: FP,
                     etp: FP, dev_eta: Int32, gate: IP, wf: IP, woff: Int32, nonce: Int32):
    """The one-class implicit intercept step of a batch (`sgd_mb_oc_team`,
    one block between the rows and the partials launches; the counts are
    bisection probes over bs rows): the step to dlt[0] for the step
    kernel. dev_eta: the rate is the device's epoch-end word etp[0], as in
    `sgd_mb_step_kernel`."""
    if ldi(gate, 0) != 0:
        witness_end(wf, woff, nonce)
        return
    var tid = Int(thread_idx.x)
    var e = ld(etp, 0) if dev_eta != 0 else eta
    var d0 = sgd_mb_oc_team(dlv, lv, Int(bs), e, alpha, bsum != 0, cnt, tid, Int(block_dim.x))
    if tid == 0:
        st(dlt, 0, d0)
    witness_end(wf, woff, nonce)

@always_inline
def _sgd_mb_parts_kernel_body(x: FP, d: Int32, idx: IP, start: Int32, dlv: FP, lv: FP, bs: Int32, nsub: Int32, parts: FP,
                              sub: Int32):
    var q = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var subs = mb_subs(Int(bs), Int(sub))
    var s = q // (dd + 2)
    var j = q - s * (dd + 2)
    if s < subs:
        st(parts, j * Int(nsub) + s, mb_part(x, dd, idx, Int(start), dlv, lv, j, s, Int(bs), Int(sub)))


def sgd_mb_parts_kernel(x: FP, d: Int32, idx: IP, start: Int32, dlv: FP, lv: FP, bs: Int32, nsub: Int32, parts: FP,
                        sub: Int32, gate: IP, wf: IP, woff: Int32, nonce: Int32):
    if ldi(gate, 0) != 0:
        witness_end(wf, woff, nonce)
        return
    _sgd_mb_parts_kernel_body(x, d, idx, start, dlv, lv, bs, nsub, parts, sub)
    witness_end(wf, woff, nonce)

@always_inline
def _sgd_mb_step_kernel_body[AVG: Bool = False](
    parts: FP, nsub: Int32, bs: Int32, d: Int32, w: FP, bias: FP, obj: FP, eta: Float32,
    alpha: Float32, l1r: Float32, penalty: Int32, fi: Int32, need_obj: Int32, one_class: Int32,
    bsum: Int32, sub: Int32, ocm: Int32, dlt: FP, avg: FP, avg_b: FP, mf: Float32, wf: Float32,
):
    """`AVG` (lane w698, averaged SGD; compile time): each weight's thread, then the intercept's, also moves its
    running average by `sgd_avg_into` with the step's (m, W) as (mf, wf) (`sgd_avg_span`, the host driver's; mf 0:
    the step is before the average's start), the host's `sgd_mb_one` AVG statements. The default instantiation
    reads none of avg, avg_b, mf, wf."""
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var subs = mb_subs(Int(bs), Int(sub))
    if j > dd + 1:
        return
    var g = Float32(0)
    for s in range(subs):
        g = fa(g, ld(parts, j * Int(nsub) + s))
    if j < dd:
        var nw = mb_step(ld(w, j), g, Int(bs), eta, alpha, l1r, Int(penalty), bsum != 0)
        st(w, j, nw)
        comptime if AVG:
            if mf > 0:
                st(avg, j, sgd_avg_into(ld(avg, j), nw, mf, wf))
    elif j == dd:
        if fi != 0:
            if ocm != 0:
                var nb = mb_oc_bias_step(ld(bias, 0), ld(bias, 1), g, Int(bs), eta, alpha, bsum != 0, Int(ocm),
                                         ld(dlt, 0) if ocm == 2 else Float32(0))
                st(bias, 0, nb[0])
                st(bias, 1, nb[1])
            else:
                st(bias, 0, mb_bias_step(ld(bias, 0), g, Int(bs), eta, alpha, one_class != 0, bsum != 0))
        comptime if AVG:
            if mf > 0:
                # the intercept after the step (one-class with ocm: the float-float rounded, as the host's)
                var ib = fa(ld(bias, 0), ld(bias, 1)) if ocm != 0 else ld(bias, 0)
                st(avg_b, 0, sgd_avg_into(ld(avg_b, 0), ib, mf, wf))
    elif need_obj != 0:
        st(obj, 0, fa(ld(obj, 0), g))


def sgd_mb_step_kernel(parts: FP, nsub: Int32, bs: Int32, d: Int32, w: FP, bias: FP, obj: FP, eta: Float32,
                       alpha: Float32, l1r: Float32, penalty: Int32, fi: Int32, need_obj: Int32, one_class: Int32,
                       bsum: Int32, sub: Int32, etp: FP, dev_eta: Int32, ocm: Int32, dlt: FP, gate: IP, wf: IP, woff: Int32,
                       nonce: Int32):
    """dev_eta: the constant / adaptive rate is the device's epoch-end state
    (etp[0], x_linear/sgd_end.mojo); the others are the schedule's `eta`.
    ocm / dlt: the one-class intercept (SGD_OC_MB_IMPLICIT; dlt[0] the
    implicit step of `sgd_mb_oc_kernel` when ocm == 2)."""
    if ldi(gate, 0) != 0:
        witness_end(wf, woff, nonce)
        return
    var e = ld(etp, 0) if dev_eta != 0 else eta
    # (no average: the default instantiation reads none of the last four words)
    _sgd_mb_step_kernel_body[False](parts, nsub, bs, d, w, bias, obj, e, alpha, l1r, penalty, fi, need_obj, one_class,
                                    bsum, sub, ocm, dlt, obj, obj, Float32(0), Float32(1))
    witness_end(wf, woff, nonce)


def sgd_mb_step_avg_kernel(
    parts: FP, nsub: Int32, bs: Int32, d: Int32, w: FP, bias: FP, obj: FP, eta: Float32,
    alpha: Float32, l1r: Float32, penalty: Int32, fi: Int32, need_obj: Int32, one_class: Int32,
    bsum: Int32, sub: Int32, etp: FP, dev_eta: Int32, ocm: Int32, dlt: FP, gate: IP, wf: IP, woff: Int32,
    nonce: Int32, avg: FP, avg_b: FP, amf: Float32, awf: Float32,
):
    """`sgd_mb_step_kernel` of an averaged fit (lane w698; the body's AVG variant): the d running averages, the
    running intercept average and the step's weight (amf, awf)."""
    if ldi(gate, 0) != 0:
        witness_end(wf, woff, nonce)
        return
    var e = ld(etp, 0) if dev_eta != 0 else eta
    _sgd_mb_step_kernel_body[True](parts, nsub, bs, d, w, bias, obj, e, alpha, l1r, penalty, fi, need_obj, one_class,
                                   bsum, sub, ocm, dlt, avg, avg_b, amf, awf)
    witness_end(wf, woff, nonce)


# lane/neural-pass134 (2026-10-02): K batches in ONE launch on one block. The
# three per-batch kernels each ran as a single block at batch 256 (the peer's
# MI325X: perceptron istella 24.6 s against 7.7 on the L40S, launch-bound);
# here one block runs each batch's rows, partials and step in order with
# device-ordering barriers between them, the same helpers in the same order,
# and the rate of each batch from the same schedule (`mb_eta` with t
# counting as the host does).
# TOMBSTONE: MOJOLEARN_X_LINEAR_SGD_CHUNK (unmeasured run-time override; 64 minibatches a launch is the only chunk) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 6fb65d616c.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_X_LINEAR_SGD_CHUNK.patch
comptime SGD_CHUNK_DEFAULT = 64

# lane/idn-sgd-multiblock (2026-10-04): IDENTICAL on NVIDIA and AMD runs the
# chunk kernel's one block at 1024 threads instead of XG_TPB. Every task of a
# batch (a (row, column-block) dot, a row, a (sub-block, column) partial, a
# weight) writes its own slot and the kernel strides them over block_dim, so
# the words do not depend on the width: at batch 256 and istella's 220
# columns the 1,792 dots and 1,776 partials were 7 tasks a thread.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 9ff89ae635.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SGD_IDN_CHUNK_WIDE_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 2c034b8d40.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_IDN_CHUNK_WIDE_OFF.patch; record in docs/TOMBSTONES.md.
comptime SGD_IDN_CHUNK_WIDE = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and not TARGET_HAS_APPLE_GPU
)
comptime SGD_CHUNK_TPB = 1024 if SGD_IDN_CHUNK_WIDE else XG_TPB

# lane/idn-sgd-multiblock: batches above the chunk kernel's (SGDClassifier /
# SGDRegressor at 4096) were three launches each (rows, partials, step). Here
# batch b's step and batch b + 1's rows are ONE launch: every block applies
# the step from the weights w0 into w1 (the same word from every block, so
# the stores agree), crosses a device-ordering barrier and runs its rows on
# w1; block 0 alone folds the objective. The weights alternate between two
# buffers so no block reads a word another block is replacing. The same
# helpers on the same operands in the same order: no bit moves.
# TOMBSTONE: MOJOLEARN_SGD_IDN_MB_FUSE_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at f3550a03d5.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_IDN_MB_FUSE_OFF.patch; record in docs/TOMBSTONES.md.
comptime SGD_IDN_MB_FUSE = (
    # I12 current experiment: NEVER RUN — PENDING MEASUREMENT; existing defaults preserved.
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
)

# TOMBSTONE: MOJOLEARN_CLASSICAL_SGD_EPOCH_CONTIGUOUS (removed: never measured, default off; a per-epoch
# n x d device-to-device re-gather of X, y and the sample weights) deleted 2026-11-09 by lane
# n3-sgd-minibatch-loops; code recoverable at integ/pre-0867-w2 f59d913b0b.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_SGD_EPOCH_CONTIGUOUS.patch


def sgd_mb_steprows_kernel(
    parts: FP, w0: FP, b0: FP, w1: FP, b1: FP, obj: FP, x: FP, ys: FP, idx: IP, swp: FP, dlv: FP, lv: FP,
    ci: IP, cf: FP, etp: FP, dlt: FP, start: Int32, bs_prev: Int32, bs: Int32, eta: Float32, dev_eta: Int32,
    gate: IP, wf: IP, woff: Int32, nonce: Int32,
):
    """ci / cf: `_sgd_mb_chunk_kernel_body`'s. The step of the batch of
    bs_prev rows (`sgd_mb_step_kernel`'s statements, w0 -> w1), then the rows
    [start, start + bs) of the next batch (`sgd_mb_rows_kernel`'s) on w1;
    bs == 0 is the step alone."""
    if ldi(gate, 0) != 0:
        witness_end(wf, woff, nonce)
        return
    var dd = ldi(ci, 2)
    var loss = ldi(ci, 3)
    var has_sw = ldi(ci, 4) != 0
    var has_cw = ldi(ci, 5) != 0
    var lr = ldi(ci, 6)
    var nsub = ldi(ci, 7)
    var penalty = ldi(ci, 8)
    var fi = ldi(ci, 9) != 0
    var need_obj = ldi(ci, 10) != 0
    var one_class = ldi(ci, 11) != 0
    var bsum = ldi(ci, 12) != 0
    var sub = ldi(ci, 13)
    var dblk = ldi(ci, 14)
    var ocm = ldi(ci, 16)  # SGD_OC_MB_IMPLICIT; dlt[0] the previous batch's implicit step
    var eps = ld(cf, 0)
    var wpos = ld(cf, 1)
    var wneg = ld(cf, 2)
    var eta0 = ld(cf, 3)
    var alpha = ld(cf, 5)
    var l1r = ld(cf, 6)
    var e = ld(etp, 0) if dev_eta != 0 else eta
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var bp = Int(bs_prev)
    var subs = mb_subs(bp, sub)
    for j in range(tid, dd + 2, nt):
        var g = Float32(0)
        for s in range(subs):
            g = fa(g, ld(parts, j * nsub + s))
        if j < dd:
            st(w1, j, mb_step(ld(w0, j), g, bp, e, alpha, l1r, penalty, bsum))
        elif j == dd:
            if ocm != 0:
                if fi:
                    var nb = mb_oc_bias_step(ld(b0, 0), ld(b0, 1), g, bp, e, alpha, bsum, ocm,
                                             ld(dlt, 0) if ocm == 2 else Float32(0))
                    st(b1, 0, nb[0])
                    st(b1, 1, nb[1])
                else:
                    st(b1, 0, ld(b0, 0))
                    st(b1, 1, ld(b0, 1))
            elif fi:
                st(b1, 0, mb_bias_step(ld(b0, 0), g, bp, e, alpha, one_class, bsum))
            else:
                st(b1, 0, ld(b0, 0))
        elif need_obj and Int(block_idx.x) == 0:
            st(obj, 0, fa(ld(obj, 0), g))
    team_barrier()
    var r = Int(block_idx.x) * nt + tid
    if r < Int(bs):
        var i = Int(idx.unsafe_load(Int(start) + r))
        if ocm != 0:
            var oc = mb_oc_row(mb_dot(x, i, dd, w1, 0, dblk), ld(b1, 0), ld(b1, 1), ocm,
                               ld(swp, i) if has_sw else Float32(1), has_sw)
            st(dlv, r, oc[0])
            st(lv, r, oc[1])
        else:
            var o = mb_row(x, ys, i, dd, w1, 0, ld(b1, 0), loss, eps, swp, has_sw, wpos, wneg, has_cw, lr, eta0, dblk)
            st(dlv, r, o[0])
            st(lv, r, o[1])
    witness_end(wf, woff, nonce)


# TOMBSTONE: MOJOLEARN_SGD_FAST_EPOCH_RESIDENT (unmeasured Apple FAST opt-in arm, EXP:1596 OPEN) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 639da56218.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_FAST_EPOCH_RESIDENT.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_SGD_FAST_EPOCH_RESIDENT: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch


# lane/idn-sgd-multiblock: the fit's finiteness check on the device
# (IDENTICAL). The binding walked all n x d host words one at a time before
# every fit (bindings/_mojolearn_x_linear.mojo `_finite`); here one thread
# tests SGD_FIN_RUN words of the uploaded X (and of y) and a bad word raises
# the flag: the same verdict (exponent all ones = NaN or infinity), the same
# error.
# Lane idn-all (2026-10-04): Apple runs the device check too. No Metal limit
# prevents it; the one hazard (macOS cutting a command buffer would leave the
# flag clear) is closed by the completion witness (x_linear/witness.mojo):
# every block reports, the check is idempotent, a cut launch reruns and after
# WITNESS_TRIES the fit raises.
# TOMBSTONE: MOJOLEARN_SGD_IDN_DEV_FINITE_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 2040a5c03e.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_IDN_DEV_FINITE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SGD_IDN_DEV_FINITE_APPLE_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 1d51928517.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_IDN_DEV_FINITE_APPLE_OFF.patch; record in docs/TOMBSTONES.md.
comptime SGD_IDN_DEV_FINITE = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
)
comptime SGD_FIN_RUN = 64


def sgd_finite_kernel(p: FP, count: Int32, flag: IP, slot: Int32, wf: IP, woff: Int32, nonce: Int32):
    var q = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var lo = q * SGD_FIN_RUN
    var hi = min(lo + SGD_FIN_RUN, Int(count))
    var bad = False
    for i in range(lo, hi):
        var bits = bitcast[DType.uint32](ld(p, i))
        if (bits & UInt32(0x7F800000)) == UInt32(0x7F800000):
            bad = True
    if bad:
        sti(flag, Int(slot), 1)
    witness_end(wf, woff, nonce)


@fieldwise_init
struct _SgdWarm(Copyable, Movable):
    """THE WARM START of an SGD fit on the device (x_linear/sgd.mojo, lane
    w520-s1): whether the request's word 14 asks for it, the first t, the
    shuffle's epoch base and the start words' offset in the host target block
    (behind the labels and the weights)."""
    var warm: Bool
    var t0: Int
    var epoch_base: Int
    var at: Int


def _sgd_warm_of(ip: List[Int32], n: Int, has_sw: Bool) -> _SgdWarm:
    """The request's warm-start words, once per fit (a 14-word request is cold)."""
    if len(ip) <= SGD_IP_EPOCH_BASE or Int(ip[SGD_IP_WARM]) == 0:
        return _SgdWarm(False, 1, 0, 0)
    return _SgdWarm(True, max(Int(ip[SGD_IP_T0]), 1), max(Int(ip[SGD_IP_EPOCH_BASE]), 0), n * (2 if has_sw else 1))


@fieldwise_init
struct _SgdAvgEs(Copyable, Movable):
    """AVERAGED SGD AND EARLY STOPPING of an SGD fit on the device (x_linear/sgd.mojo, lane w698), from the request's
    words 18..20 once per fit (a shorter request asks for neither): `avg` / `avg_a` the average and its start,
    `avg_u0` the minibatch sample counter at the start, `es` / `n_val` / `n_tr` early stopping's held-out and
    training rows, `ord_at` the order words' offset in the host target block (behind the labels, the weights and the
    start words), `avg_at` the warm start's average words' offset there ([averaged coef (P x d) | averaged
    intercept (P)] behind the start words' first half; 0: none), `regression` the score is R^2."""
    var avg: Bool
    var es: Bool
    var avg_a: Int
    var avg_u0: Int
    var n_val: Int
    var n_tr: Int
    var ord_at: Int
    var avg_at: Int
    var regression: Bool


@always_inline
def _sgd_end_blocks(count: Int) -> Int:
    """Blocks of SGD_END_TPB threads over `count` items (at least one)."""
    return max((count + SGD_END_TPB - 1) // SGD_END_TPB, 1)


def _sgd_asks(ip: List[Int32]) -> Bool:
    """The request averages its weights or stops early (its words 18 / 20; a shorter request: neither). Once per fit."""
    return (len(ip) > SGD_IP_AVG and Int(ip[SGD_IP_AVG]) > 0) or (len(ip) > SGD_IP_VAL and Int(ip[SGD_IP_VAL]) > 0)


def _sgd_avg_es_of(ip: List[Int32], n: Int, d: Int, has_sw: Bool, k: Int) -> _SgdAvgEs:
    """The request's average and early-stopping words, once per fit (x_linear/sgd_host.mojo reads the same)."""
    var avg_a = Int(ip[SGD_IP_AVG]) if len(ip) > SGD_IP_AVG else 0
    var avg_u0 = max(Int(ip[SGD_IP_AVG_U]), 1) if len(ip) > SGD_IP_AVG_U else 1
    var n_val = Int(ip[SGD_IP_VAL]) if len(ip) > SGD_IP_VAL else 0
    var problems = k if k > 2 else 1
    var warm = _sgd_warm_of(ip, n, has_sw)
    var base = n * (2 if has_sw else 1)
    var avg = avg_a > 0
    var start_words = (problems * d + problems) * (2 if avg else 1) if warm.warm else 0
    var avg_at = base + problems * d + problems if (warm.warm and avg) else 0
    return _SgdAvgEs(avg, n_val > 0, avg_a, avg_u0, n_val, n - n_val, base + start_words, avg_at, k == 0)


def _sgd_val_den_once(mut ctx: DeviceContext, mut wit: Witness, lab: FP, swp: FP, order: IP, ae: _SgdAvgEs,
                      has_sw: Bool, term: FP, vsc: FP, vden: FP) raises:
    """Early stopping's score denominator once a fit (`sgd_val_den_kernel`, one block), its own witness unit."""
    var tries = 0
    while True:  # driver-loop: over Metal witness reruns of one launch (x_linear/witness.mojo), at most WITNESS_TRIES
        var nonce = wit.begin()
        ctx.enqueue_function[sgd_val_den_kernel](  # small-launch(one block): the fold over the held-out rows, once a fit
            lab, swp, order, Int32(ae.n_tr), Int32(ae.n_val), Int32(1 if has_sw else 0),
            Int32(1 if ae.regression else 0), term, vsc, vden, wit.p(), Int32(0), nonce,
            grid_dim=1, block_dim=SGD_END_TPB,
        )
        if wit.ok(ctx, 1, "SGD validation denominator"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()


def _sgd_block_host(y: FP, n_y: Int, n: Int, ip: List[Int32], mut tail: List[Float32]) raises -> FP:
    """THE TARGET BLOCK IN A SLOT (lane w1090c; core/member_abi.mojo MEMBER_DEVICE_Y_FIT): `y` as the SGD setups read the
    block's words BEHIND the targets and the weights by host loads and host uploads (the warm start's words, the order
    words). A host block: `y` itself, nothing done. A block in a slot (a negative word: x_linear/sgd_member.mojo laid
    [targets | weights | start words] out on the device from a y and weights lent there): those words, which the member
    put in from host memory, are read back once into `tail`, and the answer is the address at which word i of the block
    is `tail`'s word i - base, for every i >= base (no word before `base` is ever read through it: the targets and the
    weights are copied device to device, `fold_x_fill_at`). The caller keeps `tail` until the fit is done. One compare a
    fit for a host block."""
    if Int(y) >= 0:
        return y
    var base = n * (2 if Int(ip[10]) != 0 else 1)
    var count = max(n_y - base, 0)
    tail = List[Float32](length=max(count, 1), fill=Float32(0))
    fold_x_part_home(linear_ctx(), Int(y), base, count, Int(tail.unsafe_ptr()))
    return FP(unsafe_from_address=Int(tail.unsafe_ptr()) - 4 * base)


def _sgd_warm_intercept(y: FP, warm: _SgdWarm, problems: Int, d: Int, c: Int, one_class: Bool) -> Float32:
    """Problem c's start intercept: the kind's when cold (1 for SGDOneClassSVM,
    else 0), else the start word (SGDOneClassSVM's offset_ o gives 1 - o), the
    host's `sgd_start_intercept`."""
    if not warm.warm:
        return Float32(1) if one_class else Float32(0)
    var v = ld(y, warm.at + problems * d + c)
    return fs(Float32(1), v) if one_class else v


def _sgd_finite_device(mut ctx: DeviceContext, dxp: FP, n_x: Int, y: FP, n_y: Int) raises:
    """Raises the binding's error when the uploaded X (dxp, n_x words) or the
    host y block (n_y words: labels, then sample weights) holds a NaN or an
    infinity; X is named first, as the host walk names it. One witness-
    guarded unit (the flags are rebuilt from inputs the launches do not
    write, so a cut Apple launch reruns)."""
    var dfl = ctx.enqueue_create_buffer[DType.int32](2)
    var dyf = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
    var gx = _xg_blocks((n_x + SGD_FIN_RUN - 1) // SGD_FIN_RUN) if n_x > 0 else 0
    var gy = _xg_blocks((n_y + SGD_FIN_RUN - 1) // SGD_FIN_RUN) if n_y > 0 else 0
    var wit = Witness(ctx, max(gx + gy, 1))
    var hfl = List[Int32](length=2, fill=Int32(0))
    var tries = 0
    while True:
        var nonce = wit.begin()
        dfl.enqueue_fill(Int32(0))
        if n_x > 0:
            ctx.enqueue_function[sgd_finite_kernel](
                dxp, Int32(n_x), dfl.unsafe_ptr(), Int32(0), wit.p(), Int32(0), nonce,
                grid_dim=gx, block_dim=XG_TPB,
            )
        if n_y > 0:
            fold_x_fill(ctx, dyf, Int(y), n_y)  # host words as before, or the block's slot (lane w1090c: `_sgd_block_host`)
            ctx.enqueue_function[sgd_finite_kernel](
                dyf.unsafe_ptr(), Int32(n_y), dfl.unsafe_ptr(), Int32(1), wit.p(), Int32(gx), nonce,
                grid_dim=gy, block_dim=XG_TPB,
            )
        ctx.enqueue_copy(dst_ptr=hfl.unsafe_ptr(), src_buf=dfl)
        ctx.synchronize()
        if wit.ok(ctx, gx + gy, "SGD finite check"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    var bx = hfl[0] != 0
    var by = hfl[1] != 0
    _ = hfl^
    _ = dfl^
    _ = dyf^
    _ = wit^
    if bx:
        raise Error("mojolearn: X contains NaN or infinity")
    if by:
        raise Error("mojolearn: y contains NaN or infinity")


def sgd_rowsq_kernel(x: FP, n: Int32, d: Int32, sqp: FP, wf: IP, woff: Int32, nonce: Int32):
    """sqp[i] = `mb_rowsq` of row i: the PA rates' |x_i|^2, the chain
    `mb_row` walks, once an epoch instead of once a visit."""
    var i = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if i < Int(n):
        st(sqp, i, mb_rowsq(x, i, Int(d)))
    witness_end(wf, woff, nonce)


@always_inline
def _sgd_mb_chunk_kernel_body(
    x: FP, ys: FP, idx: IP, w: FP, bias: FP, swp: FP, dlv: FP, lv: FP, parts: FP, obj: FP, ci: IP, cf: FP,
    dotp: FP, sqp: FP, cnt: IP, ocm: Int,
    start0: Int32, nbat: Int32, t0: Int32,
):
    """ci: n, batch, d, loss, has_sw, has_cw, lr, nsub, penalty, fi, need_obj,
    one_class, bsum, sub, dblk, has_sq; ocm the one-class mode
    (SGD_OC_MB_IMPLICIT, ci[16] in `_sgd_mb_grid`), cnt block_dim words; cf: eps, wpos, wneg, eta0, eta, alpha, l1r, power_t,
    opt_init (Metal takes at most 31 kernel arguments)."""
    var nn = ldi(ci, 0)
    var batch = ldi(ci, 1)
    var dd = ldi(ci, 2)
    var loss = ldi(ci, 3)
    var has_sw = ldi(ci, 4) != 0
    var has_cw = ldi(ci, 5) != 0
    var lr = ldi(ci, 6)
    var nsub = ldi(ci, 7)
    var penalty = ldi(ci, 8)
    var fi = ldi(ci, 9) != 0
    var need_obj = ldi(ci, 10) != 0
    var one_class = ldi(ci, 11) != 0
    var bsum = ldi(ci, 12) != 0
    var sub = ldi(ci, 13)
    var dblk = ldi(ci, 14)
    var has_sq = ldi(ci, 15) != 0
    var eps = ld(cf, 0)
    var wpos = ld(cf, 1)
    var wneg = ld(cf, 2)
    var eta0 = ld(cf, 3)
    var eta = ld(cf, 4)
    var alpha = ld(cf, 5)
    var l1r = ld(cf, 6)
    var power_t = ld(cf, 7)
    var opt_init = ld(cf, 8)
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var start = Int(start0)
    var t = Int(t0)
    for _q in range(Int(nbat)):
        var bs = min(batch, nn - start)
        if bs <= 0:
            break
        var et = mb_eta(lr, eta, eta0, alpha, power_t, opt_init, t)
        if dblk == MB_DBLK:
            # one task per (row, MB_DBLK-column block), its loads all in
            # flight before its chain, then each row's blocks folded
            # ascending: `mb_dot`'s words (lane/neural-pass132: one thread
            # walking a whole random row missed cache every step on the
            # MI325X, istella 220 columns)
            var nb = (dd + MB_DBLK - 1) // MB_DBLK
            for q in range(tid, bs * nb, nt):
                var r = q // nb
                st(dotp, q, mb_block_dot(x, Int(idx.unsafe_load(start + r)), dd, w, 0, q - r * nb))
            team_barrier()
            for r in range(tid, bs, nt):
                var i = Int(idx.unsafe_load(start + r))
                var dot = Float32(0)
                for bb in range(nb):
                    dot = fa(dot, ld(dotp, r * nb + bb))
                if ocm != 0:
                    var oc = mb_oc_row(dot, ld(bias, 0), ld(bias, 1), ocm, ld(swp, i) if has_sw else Float32(1), has_sw)
                    st(dlv, r, oc[0])
                    st(lv, r, oc[1])
                    continue
                var o = mb_row_dot(x, ys, i, dd, dot, ld(bias, 0), loss, eps, swp, has_sw, wpos, wneg, has_cw, lr, eta0,
                                   sqp, has_sq)
                st(dlv, r, o[0])
                st(lv, r, o[1])
        else:
            for r in range(tid, bs, nt):
                var i = Int(idx.unsafe_load(start + r))
                if ocm != 0:
                    var oc = mb_oc_row(mb_dot(x, i, dd, w, 0, dblk), ld(bias, 0), ld(bias, 1), ocm,
                                       ld(swp, i) if has_sw else Float32(1), has_sw)
                    st(dlv, r, oc[0])
                    st(lv, r, oc[1])
                    continue
                var o = mb_row(x, ys, i, dd, w, 0, ld(bias, 0), loss, eps, swp, has_sw, wpos, wneg, has_cw, lr, eta0, dblk)
                st(dlv, r, o[0])
                st(lv, r, o[1])
        var dlt = Float32(0)
        if ocm == 2:
            # the one-class implicit intercept step (`oc_solve`): the rows'
            # margins above sit at the rows this thread owns
            dlt = sgd_mb_oc_team(dlv, lv, bs, et, alpha, bsum, cnt, tid, nt)
        team_barrier()
        var subs = mb_subs(bs, sub)
        for q in range(tid, (dd + 2) * subs, nt):
            var sb = q // (dd + 2)
            var j = q - sb * (dd + 2)
            st(parts, j * nsub + sb, mb_part(x, dd, idx, start, dlv, lv, j, sb, bs, sub))
        team_barrier()
        for j in range(tid, dd + 2, nt):
            var g = Float32(0)
            for sb in range(subs):
                g = fa(g, ld(parts, j * nsub + sb))
            if j < dd:
                st(w, j, mb_step(ld(w, j), g, bs, et, alpha, l1r, penalty, bsum))
            elif j == dd:
                if fi:
                    if ocm != 0:
                        var nb = mb_oc_bias_step(ld(bias, 0), ld(bias, 1), g, bs, et, alpha, bsum, ocm, dlt)
                        st(bias, 0, nb[0])
                        st(bias, 1, nb[1])
                    else:
                        st(bias, 0, mb_bias_step(ld(bias, 0), g, bs, et, alpha, one_class, bsum))
            elif need_obj:
                st(obj, 0, fa(ld(obj, 0), g))
        team_barrier()
        t += bs if bsum else 1
        start += bs


# The launch width also constrains register allocation: without this bound
# the 1024-thread IDENTICAL launch can exceed NVIDIA registers per block
# (Blackwell CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES). This declares the existing
# launch, preserving the work order and the CHUNK_WIDE_OFF comparison arm.
@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(SGD_CHUNK_TPB)))
def sgd_mb_chunk_kernel(
    x: FP, ys: FP, idx: IP, w: FP, bias: FP, swp: FP, dlv: FP, lv: FP, parts: FP, obj: FP, ci: IP, cf: FP,
    dotp: FP, sqp: FP, cnt: IP, start0: Int32, nbat: Int32, t0: Int32, gate: IP, wf: IP, woff: Int32, nonce: Int32,
):
    if ldi(gate, 0) != 0:
        witness_end(wf, woff, nonce)
        return
    _sgd_mb_chunk_kernel_body(x, ys, idx, w, bias, swp, dlv, lv, parts, obj, ci, cf, dotp, sqp, cnt, ldi(ci, 16), start0,
                              nbat, t0)
    witness_end(wf, woff, nonce)


# lane fam2-linear (2026-10-04): SGD_IDN_OVR_PAR. The minibatch driver ran the
# one-vs-rest problems one after another (`for c in range(problems)` in
# `_sgd_mb_grid`), every chunk launch ONE block: Perceptron and the
# passive-aggressive classifier at batch 256 used one block of the GPU for
# C x epochs x chunks launches. The problems are independent fits, so here a
# chunk launch runs one block a problem (grid_dim = problems): problem c's
# targets, order, weights, bias, scratch, objective and rate words sit at
# offset c of buffers `problems` times as long, and a stopped problem's
# block returns at once (`act`). The epoch end is the same kernel, one small
# launch a live problem, and ONE read brings every problem's stop words
# home. Each problem's statements are the sequential driver's on its own
# words: NO BIT MOVES, the host column is untouched.
# TOMBSTONE: MOJOLEARN_SGD_IDN_OVR_PAR_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 255a84c8ff.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_IDN_OVR_PAR_OFF.patch; record in docs/TOMBSTONES.md.
comptime SGD_IDN_OVR_PAR = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    # I12 current experiment: NEVER RUN — PENDING MEASUREMENT; existing defaults preserved.
)
#: `cf` words a problem (`_sgd_mb_chunk_kernel_body`'s nine)
comptime SGD_OVR_CF = 9
#: the per-problem targets and orders are problems x n words each
comptime SGD_OVR_MAX_CELLS = 1 << 28


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(SGD_CHUNK_TPB)))
def sgd_mb_chunk_ovr_kernel(
    x: FP, ys: FP, idx: IP, w: FP, bias: FP, swp: FP, dlv: FP, lv: FP, parts: FP, obj: FP, ci: IP, cf: FP,
    dotp: FP, sqp: FP, act: IP, start0: Int32, nbat: Int32, t0: Int32, wf: IP, woff: Int32, nonce: Int32,
    problem_start: Int32,
):
    """`sgd_mb_chunk_kernel`, block c on problem c's words (see
    SGD_IDN_OVR_PAR). `act[c] == 0` is a stopped problem: nothing runs."""
    var c = Int(block_idx.x) + Int(problem_start)
    if ldi(act, c) != 0:
        var nn = ldi(ci, 0)
        var batch = ldi(ci, 1)
        var dd = ldi(ci, 2)
        var nsub = ldi(ci, 7)
        var nbk = (dd + MB_DBLK - 1) // MB_DBLK
        _sgd_mb_chunk_kernel_body(
            x, ys.unsafe_offset(c * nn), idx.unsafe_offset(c * nn), w.unsafe_offset(c * dd), bias.unsafe_offset(c), swp, dlv.unsafe_offset(c * batch), lv.unsafe_offset(c * batch),
            parts.unsafe_offset(c * (dd + 2) * nsub), obj.unsafe_offset(c), ci, cf.unsafe_offset(c * SGD_OVR_CF), dotp.unsafe_offset(c * batch * nbk), sqp,
            act, 0, start0, nbat, t0,
        )
    witness_end(wf, woff, nonce)


def _sgd_mb_ovr_applies(problems: Int, n: Int, d: Int, batch: Int) -> Bool:
    """The parallel one-vs-rest driver serves this fit: more than one
    problem, the chunk kernel's shape (`_sgd_mb_grid`'s own test), and
    per-problem buffers of a bounded size."""
    comptime if SGD_IDN_OVR_PAR:
        return (
            problems > 1 and n > 0 and d >= 1 and batch <= XG_TPB and d + 2 <= XG_TPB
            and problems * n <= SGD_OVR_MAX_CELLS
        )
    return False


struct _SgdOvrEpochs(LoopStep, Movable):
    """`_sgd_mb_ovr_grid`'s fit and one epoch of every live one-vs-rest
    problem as a step of the bounded device loop. Which problems still run
    is the device's (`dact`, written by `sgd_mb_ovr_act_kernel`); the loop is
    done when none is live."""
    var ctx: DeviceContext
    var wit: Witness
    var dx: DeviceBuffer[DType.float32]
    var dy: DeviceBuffer[DType.float32]
    var dys: DeviceBuffer[DType.float32]
    var dsw: DeviceBuffer[DType.float32]
    var didx: DeviceBuffer[DType.int32]
    var ddl: DeviceBuffer[DType.float32]
    var dlv: DeviceBuffer[DType.float32]
    var dparts: DeviceBuffer[DType.float32]
    var dw: DeviceBuffer[DType.float32]
    var dbias: DeviceBuffer[DType.float32]
    var dobj: DeviceBuffer[DType.float32]
    var dws: DeviceBuffer[DType.float32]
    var dbs: DeviceBuffer[DType.float32]
    var ddotp: DeviceBuffer[DType.float32]
    var dsq: DeviceBuffer[DType.float32]
    var dci: DeviceBuffer[DType.int32]
    var dcf: DeviceBuffer[DType.float32]
    var dstt: DeviceBuffer[DType.float32]
    var dvp: DeviceBuffer[DType.float32]
    var dact: DeviceBuffer[DType.int32]
    var dep: DeviceBuffer[DType.int32]
    var dlive: DeviceBuffer[DType.int32]
    var dres: DeviceBuffer[DType.float32]
    var hci: List[Int32]
    var hcf: List[Float32]
    var hstt: List[Float32]
    var hact: List[Int32]
    var k: Int
    var penalty: Int
    var lr: Int
    var max_iter: Int
    var nic: Int
    var do_shuffle: Bool
    var seed_lo: Int32
    var seed_hi: Int32
    var bsum: Bool
    var n: Int
    var d: Int
    var batch: Int
    var problems: Int
    var alpha: Float32
    var l1r: Float32
    var tol: Float32
    var chunk: Int
    var need_obj: Bool
    var t: Int
    var epoch_base: Int
    # store_history (lane w530-t11): ip[SGD_IP_HISTORY]; the epoch ends' HIST variant writes each problem's block of
    # dres (x_linear/sgd_loop_words.mojo), home with the result words in their one copy
    var keep_hist: Bool

    def __init__(out self, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                 n_out: Int, yh: FP) raises:
        # (`yh`, lane w1090c: `_sgd_block_host(y, ..)`, the block's words behind the targets and the weights as host words)
        var ctx = linear_ctx()
        var k = Int(ip[0])
        var loss = Int(ip[1])
        var penalty = Int(ip[2])
        var lr = Int(ip[3])
        var fi = Int(ip[4]) != 0
        var has_sw = Int(ip[10]) != 0
        var has_cw = Int(ip[11]) != 0
        var batch = sgd_batch(Int(ip[12]), k, n)
        var bsum = len(ip) > 13 and Int(ip[13]) != 0
        var alpha = fp[0]
        var l1r = fp[1]
        var eta0 = fp[2]
        var power_t = fp[3]
        var eps = fp[4]
        var tol = fp[5]
        if penalty == P_L2:
            l1r = Float32(0)
        elif penalty == P_L1:
            l1r = Float32(1)
        var problems = k
        var sub = mb_sub_size(batch)
        var dblk = mb_dblk(batch)
        var nsub = mb_subs(batch, sub)
        var nbk = (d + MB_DBLK - 1) // MB_DBLK
        var chunk = SGD_CHUNK_DEFAULT
        var pa_rate = lr == LR_PA1 or lr == LR_PA2
        var need_obj = tol > Float32(-3.0e38)
        var opt_init = mb_optimal_init(loss, alpha, eps) if lr == LR_OPTIMAL else Float32(0)
        self.dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
        self.dy = ctx.enqueue_create_buffer[DType.float32](n)
        self.dys = ctx.enqueue_create_buffer[DType.float32](problems * n)
        self.dsw = ctx.enqueue_create_buffer[DType.float32](n)
        self.didx = ctx.enqueue_create_buffer[DType.int32](problems * n)
        self.ddl = ctx.enqueue_create_buffer[DType.float32](problems * batch)
        self.dlv = ctx.enqueue_create_buffer[DType.float32](problems * batch)
        self.dparts = ctx.enqueue_create_buffer[DType.float32](problems * (d + 2) * nsub)
        self.dw = ctx.enqueue_create_buffer[DType.float32](problems * d)
        self.dbias = ctx.enqueue_create_buffer[DType.float32](problems)
        self.dobj = ctx.enqueue_create_buffer[DType.float32](problems)
        self.dws = ctx.enqueue_create_buffer[DType.float32](problems * d)
        self.dbs = ctx.enqueue_create_buffer[DType.float32](problems)
        self.ddotp = ctx.enqueue_create_buffer[DType.float32](max(problems * batch * nbk, 1))
        self.dsq = ctx.enqueue_create_buffer[DType.float32](n if pa_rate else 1)
        self.dci = ctx.enqueue_create_buffer[DType.int32](16)
        self.dcf = ctx.enqueue_create_buffer[DType.float32](problems * SGD_OVR_CF)
        self.dstt = ctx.enqueue_create_buffer[DType.float32](problems * SGD_MB_WORDS)
        self.dvp = ctx.enqueue_create_buffer[DType.float32](vscratch(d) + 16)
        self.dact = ctx.enqueue_create_buffer[DType.int32](problems)
        # every problem's epoch count (sgd_mb_ovr_act_kernel) and the live count
        self.dep = ctx.enqueue_create_buffer[DType.int32](problems)
        self.dep.enqueue_fill(Int32(0))
        self.dlive = ctx.enqueue_create_buffer[DType.int32](1)
        self.dres = ctx.enqueue_create_buffer[DType.float32](max(n_out, 1))
        self.dres.enqueue_fill(Float32(0))
        # chunk launches an epoch (each reports one word a problem), the PA
        # row norms, the epoch end's one word a problem and the activity
        # kernel's blocks
        var n_batches = (n + batch - 1) // batch
        var launches = (n_batches + chunk - 1) // chunk
        var wit = Witness(ctx, max(launches * problems + _xg_blocks(n) + problems + (problems + SGD_END_TPB - 1) // SGD_END_TPB, 1))
        var hci = List[Int32](length=16, fill=Int32(0))
        hci[0] = Int32(n)
        hci[1] = Int32(batch)
        hci[2] = Int32(d)
        hci[3] = Int32(loss)
        hci[4] = Int32(1 if has_sw else 0)
        hci[5] = Int32(1 if has_cw else 0)
        hci[6] = Int32(lr)
        hci[7] = Int32(nsub)
        hci[8] = Int32(penalty)
        hci[9] = Int32(1 if fi else 0)
        hci[10] = Int32(1 if need_obj else 0)
        hci[11] = Int32(0)
        hci[12] = Int32(1 if bsum else 0)
        hci[13] = Int32(sub)
        hci[14] = Int32(dblk)
        hci[15] = Int32(1 if pa_rate else 0)
        var hcf = List[Float32](length=problems * SGD_OVR_CF, fill=Float32(0))
        var hstt = List[Float32](length=problems * SGD_MB_WORDS, fill=Float32(0))
        var hact = List[Int32](length=problems, fill=Int32(1))
        for c in range(problems):  # small-loop(problems: OvR problems): per-problem launch constants, one row of parameters a class
            var o = c * SGD_OVR_CF
            hcf[o] = eps
            hcf[o + 1] = fp[6 + c] if has_cw else Float32(1)
            hcf[o + 2] = fp[6 + problems + c] if has_cw else Float32(1)
            hcf[o + 3] = eta0
            hcf[o + 4] = eta0
            hcf[o + 5] = alpha
            hcf[o + 6] = l1r
            hcf[o + 7] = power_t
            hcf[o + 8] = opt_init
            hstt[c * SGD_MB_WORDS] = Float32(3.0e38)
            hstt[c * SGD_MB_WORDS + 1] = Float32(0)
            hstt[c * SGD_MB_WORDS + 2] = eta0
        if n_x > 0:
            fold_x_fill(ctx, self.dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
        # (lane w1090c) the targets and the weights: host words as before, or the block's slot (`fold_x_fill_at`)
        if has_sw:
            fold_x_fill_at(ctx, self.dsw, Int(y), n, n)
        fold_x_fill_at(ctx, self.dy, Int(y), 0, n)
        comptime if SGD_IDN_DEV_FINITE:
            _sgd_finite_device(ctx, FP(unsafe_from_address=Int(self.dx.unsafe_ptr())), n_x, y, n_y)
        ctx.enqueue_copy(dst_buf=self.dci, src_ptr=hci.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dcf, src_ptr=hcf.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dstt, src_ptr=hstt.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dact, src_ptr=hact.unsafe_ptr())
        # THE WARM START (lane w520-s1; one-vs-rest is a classifier's: no one-class offset): the P x d start weights
        # and the P start intercepts from the host target block
        var warm = _sgd_warm_of(ip, n, has_sw)
        if warm.warm:
            ctx.enqueue_copy(dst_buf=self.dw, src_ptr=yh.unsafe_offset(warm.at))
            ctx.enqueue_copy(dst_buf=self.dbias, src_ptr=yh.unsafe_offset(warm.at).unsafe_offset(problems * d))
        else:
            self.dw.enqueue_fill(Float32(0))
            self.dbias.enqueue_fill(Float32(0))
        self.epoch_base = warm.epoch_base
        var seed = (UInt64(UInt32(ip[9])) << 32) | UInt64(UInt32(ip[8]))
        self.seed_lo = Int32(Int(UInt32(seed & UInt64(0xFFFFFFFF))))
        self.seed_hi = Int32(Int(UInt32(seed >> 32)))
        var a_ys = Int(self.dys.unsafe_ptr())
        var a_idx = Int(self.didx.unsafe_ptr())
        for c in range(problems):  # driver-loop: over the one-vs-rest problems, one targets launch each
            # problem c's targets and identity order (sgd_fit's statements)
            ctx.enqueue_function[sgd_ys_kernel](
                self.dy.unsafe_ptr(), FP(unsafe_from_address=a_ys).unsafe_offset(c * n), IP(unsafe_from_address=a_idx).unsafe_offset(c * n),
                Int32(n), Int32(k), Int32(c), Int32(0), grid_dim=_xg_blocks(n), block_dim=XG_TPB,
            )
        if pa_rate:
            # the PA rows' norms, once a fit (X does not change between epochs)
            _sgd_rowsq_once(ctx, wit, FP(unsafe_from_address=Int(self.dx.unsafe_ptr())), n, d,
                            FP(unsafe_from_address=Int(self.dsq.unsafe_ptr())))
        self.wit = wit^
        self.hci = hci^
        self.hcf = hcf^
        self.hstt = hstt^
        self.hact = hact^
        self.k = k
        self.penalty = penalty
        self.lr = lr
        self.max_iter = Int(ip[5])
        self.nic = Int(ip[6])
        self.do_shuffle = Int(ip[7]) != 0
        self.bsum = bsum
        self.n = n
        self.d = d
        self.batch = batch
        self.problems = problems
        self.alpha = alpha
        self.l1r = l1r
        self.tol = tol
        self.chunk = chunk
        self.need_obj = need_obj
        self.t = warm.t0
        self.keep_hist = len(ip) > SGD_IP_HISTORY and Int(ip[SGD_IP_HISTORY]) != 0
        self.ctx = ctx^

    def epoch_launches(self) -> Int:
        """The launches of one epoch (chunk launches per class wave, the
        epoch ends, the activity kernel, the criterion, the order)."""
        var nb = (self.n + self.batch - 1) // max(self.batch, 1)
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C17_OVR (unmeasured opt-in arm; non-owner site) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at e6671383da.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C17_OVR.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
        var wave = self.problems
        var waves = (self.problems + wave - 1) // wave
        return ((nb + self.chunk - 1) // max(self.chunk, 1)) * waves + self.problems + 3

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        """Epoch `it - 1` of every live problem: the chunk launches, each
        problem's epoch end, the activity words, the criterion."""
        var cx = self.ctx.copy()
        var epoch = it - 1
        var gate = _sgd_gate(registers)
        var n = self.n
        var d = self.d
        var problems = self.problems
        var par = epoch % 2
        # the epoch as ONE guarded unit: a cut epoch restores every problem's
        # weights and replays the same batches
        cx.enqueue_copy(dst_buf=self.dws, src_buf=self.dw)
        cx.enqueue_copy(dst_buf=self.dbs, src_buf=self.dbias)
        var t_start = self.t
        var tries = 0
        while True:  # driver-loop: over Metal witness reruns of one epoch (x_linear/witness.mojo), at most WITNESS_TRIES
            var nonce = self.wit.begin()
            var wo = 0
            var t = t_start
            if self.do_shuffle:
                cx.enqueue_function[sgd_perm_kernel](
                    self.didx.unsafe_ptr(), Int32(n), self.seed_lo, self.seed_hi, Int32(self.epoch_base + epoch),
                    Int32(0), Int32(problems), gate, grid_dim=_xg_blocks(problems * n), block_dim=XG_TPB,
                )
            self.dobj.enqueue_fill(Float32(0))
            var start = 0
            while start < n:  # driver-loop: over the epoch's chunks of `chunk` minibatches
                var nbt = 0
                var tt = t
                var s1 = start
                while nbt < self.chunk and s1 < n:  # driver-loop: over a chunk's minibatches, counting t on the host
                    var bs1 = min(self.batch, n - s1)
                    tt += bs1 if self.bsum else 1
                    s1 += bs1
                    nbt += 1
                var wave = problems
                for first_problem in range(0, problems, wave):  # driver-loop: over class waves of the chunk launch
                    var active_problems = min(wave, problems - first_problem)
                    # a stopped problem's block returns at once (`act`), so the
                    # epochs past the loop's stop change nothing
                    cx.enqueue_function[sgd_mb_chunk_ovr_kernel](
                        self.dx.unsafe_ptr(), self.dys.unsafe_ptr(), self.didx.unsafe_ptr(), self.dw.unsafe_ptr(),
                        self.dbias.unsafe_ptr(), self.dsw.unsafe_ptr(), self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(),
                        self.dparts.unsafe_ptr(), self.dobj.unsafe_ptr(), self.dci.unsafe_ptr(), self.dcf.unsafe_ptr(),
                        self.ddotp.unsafe_ptr(), self.dsq.unsafe_ptr(), self.dact.unsafe_ptr(),
                        Int32(start), Int32(nbt), Int32(t),
                        self.wit.p(), Int32(wo), nonce, Int32(first_problem), grid_dim=active_problems,
                        block_dim=SGD_CHUNK_TPB,
                    )
                    wo += active_problems
                t = tt
                start = s1
            if self.wit.ok(cx, wo, "SGD one-vs-rest epoch"):
                self.t = t
                break
            tries += 1
            if tries >= WITNESS_TRIES:
                self.wit.fail()
            cx.enqueue_copy(dst_buf=self.dw, src_buf=self.dws)
            cx.enqueue_copy(dst_buf=self.dbias, src_buf=self.dbs)
        # the epoch end: `sgd_mb_end_kernel` on each problem's words (one
        # block each, reads parity par, writes 1 - par; a stopped problem's
        # returns at once), then the activity words and the live count
        var a_w = Int(self.dw.unsafe_ptr())
        var a_bias = Int(self.dbias.unsafe_ptr())
        var a_obj = Int(self.dobj.unsafe_ptr())
        var a_stt = Int(self.dstt.unsafe_ptr())
        var a_cf = Int(self.dcf.unsafe_ptr())
        var a_act = Int(self.dact.unsafe_ptr())
        tries = 0
        while True:  # driver-loop: over Metal witness reruns of the epoch end, at most WITNESS_TRIES
            var nonce = self.wit.begin()
            var we = 0
            for c in range(problems):  # driver-loop: over the one-vs-rest problems, one epoch-end block each
                if self.keep_hist:
                    # store_history (lane w530-t11): the HIST variant, problem c's history block of dres
                    var a_hist = Int(self.dres.unsafe_ptr()) + 4 * (sgd_history_word(problems, d)
                        + c * (1 + self.max_iter))
                    cx.enqueue_function[sgd_mb_end_kernel[True]](  # small-launch(d: weights): as below
                        FP(unsafe_from_address=a_w).unsafe_offset(c * d), FP(unsafe_from_address=a_bias).unsafe_offset(c),
                        FP(unsafe_from_address=a_obj).unsafe_offset(c), FP(unsafe_from_address=a_stt).unsafe_offset(c * SGD_MB_WORDS),
                        FP(unsafe_from_address=a_cf).unsafe_offset(c * SGD_OVR_CF),
                        self.dvp.unsafe_ptr(), Int32(d), Int32(n), self.alpha, self.l1r, Int32(self.penalty), self.tol,
                        Int32(self.nic), Int32(self.lr), Int32(1 if self.need_obj else 0), Int32(0), Int32(par),
                        gate, IP(unsafe_from_address=a_act).unsafe_offset(c), self.wit.p(), Int32(we), nonce,
                        FP(unsafe_from_address=a_hist), Int32(epoch),
                        grid_dim=1, block_dim=SGD_END_TPB,
                    )
                else:
                    cx.enqueue_function[sgd_mb_end_kernel[False]](  # small-launch(d: weights): one block strides the d weights and two vfold sums; n only divides the objective
                        FP(unsafe_from_address=a_w).unsafe_offset(c * d), FP(unsafe_from_address=a_bias).unsafe_offset(c),
                        FP(unsafe_from_address=a_obj).unsafe_offset(c), FP(unsafe_from_address=a_stt).unsafe_offset(c * SGD_MB_WORDS),
                        FP(unsafe_from_address=a_cf).unsafe_offset(c * SGD_OVR_CF),
                        self.dvp.unsafe_ptr(), Int32(d), Int32(n), self.alpha, self.l1r, Int32(self.penalty), self.tol,
                        Int32(self.nic), Int32(self.lr), Int32(1 if self.need_obj else 0), Int32(0), Int32(par),
                        gate, IP(unsafe_from_address=a_act).unsafe_offset(c), self.wit.p(), Int32(we), nonce,
                        FP(unsafe_from_address=a_obj).unsafe_offset(c), Int32(0),
                        grid_dim=1, block_dim=SGD_END_TPB,
                    )
                we += 1
            self.dlive.enqueue_fill(Int32(0))
            cx.enqueue_function[sgd_mb_ovr_act_kernel](
                self.dstt.unsafe_ptr(), self.dact.unsafe_ptr(), self.dep.unsafe_ptr(), self.dlive.unsafe_ptr(),
                Int32(problems), Int32(epoch), gate, self.wit.p(), Int32(we), nonce,
                grid_dim=(problems + SGD_END_TPB - 1) // SGD_END_TPB, block_dim=SGD_END_TPB,
            )
            we += (problems + SGD_END_TPB - 1) // SGD_END_TPB
            if self.wit.ok(cx, we, "SGD one-vs-rest epoch end"):
                break
            tries += 1
            if tries >= WITNESS_TRIES:
                self.wit.fail()
        cx.enqueue_function[sgd_live_crit_kernel](  # small-launch(one word): the epoch loop's stop criterion
            gate, self.dlive.unsafe_ptr(), Int32(it), grid_dim=1, block_dim=1,
        )
        loop_lap(ctx, timers, "sgd_ovr_epoch")

    def finish(mut self, res: FP) raises:
        """The result words, every problem's epoch count and the status
        (`sgd_mb_ovr_res_kernel`, on the device), home in one copy."""
        var cx = self.ctx.copy()
        var words = self.problems * self.d + self.problems + 2
        cx.enqueue_function[sgd_mb_ovr_res_kernel](
            self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), self.dstt.unsafe_ptr(), self.dep.unsafe_ptr(),
            self.dres.unsafe_ptr(), Int32(self.d), Int32(self.problems),
            grid_dim=(words + SGD_END_TPB - 1) // SGD_END_TPB, block_dim=SGD_END_TPB,
        )
        cx.enqueue_copy(dst_ptr=res, src_buf=self.dres)
        cx.synchronize()


def _sgd_mb_ovr_grid(x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                     n_out: Int, res: FP) raises:
    """`_sgd_mb_grid`'s chunk arm with the one-vs-rest problems side by side
    (SGD_IDN_OVR_PAR): the same statements per problem, the same words; the
    epochs as the bounded device loop over `_SgdOvrEpochs`."""
    var ctx = linear_ctx()
    var tail = List[Float32]()  # (lane w1090c) a block in a slot: its start words, read by the step through `yh`
    var yh = _sgd_block_host(y, n_y, n, ip, tail)
    var step = _SgdOvrEpochs(x, n_x, y, n_y, n, d, ip, fp, n_out, yh)
    var registers = LoopRegisters(ctx)
    var timers = LoopTimers("sgd.ovr")
    # fit_loop_ (lane alm-linear): bounded_device_loop's last flag read waits
    # on the stream, so the clock stops right after it (no synchronization
    # added); the epochs are the n_iter word `finish` brings home
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    ctx.synchronize()
    var loop_start = fit_loop_start()
    _ = bounded_device_loop(
        ctx, step, registers, 1, step.max_iter,
        sgd_loop_check_every(step.epoch_launches(), step.max_iter, step.need_obj), timers,
    )
    var loop = fit_loop_stop(loop_start, 0)
    timers.report()
    step.finish(res)
    sgd_loop_store(res, step.problems, d, loop)
    _ = registers^
    _ = step^
    _ = len(tail)  # read through `yh` until the step is done


# ------------------------------------------------ the SGD epochs on the executor's device loop
# Lane n3b-sgd-on-program-fit (2026-11-09; plan plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history) row
# "SGD / Perceptron / PA", plan EXECUTOR_X1_API (git history) section 5). The three SGD drivers (minibatch,
# one-vs-rest minibatch, per-sample) ran their epochs as host loops that drained the stream and read the
# stop words home after EVERY epoch. Each epoch is now one step of the executor's bounded device loop
# (autograd/program_loop_device.mojo `bounded_device_loop`, the loop Program.fit's epochs run on since
# lane x1b): the same permutation, the same per-minibatch gathers and kernels in the same order, every
# epoch kernel gated on the loop's done word (it does nothing once set), the epoch end and the stopping
# rule (tol / n_iter_no_change, the adaptive rate, the overflow check) on the device as before, and a
# criterion kernel that sets the done word (x_linear/sgd_end.mojo). The host reads the loop's register
# block once per `sgd_loop_check_every` epochs. No bit moves: the epochs that run are the host loop's,
# the epochs enqueued past the stop change nothing.
# On Apple the completion witness (x_linear/witness.mojo) still checks every epoch with a wait: it is
# the Metal command-buffer guard, not a stop read, and it reruns a cut epoch from its start copies.
# TOMBSTONE: sgd-host-epoch-loops (REFACTORED onto autograd/program_loop_device.mojo) deleted 2026-11-09 by lane/n3b-sgd-on-program-fit; code recoverable at 5b5490960d.
# Restore: git apply -3 experiments/removed/N3B_SGD_HOST_EPOCH_LOOPS.patch; record in docs/TOMBSTONES.md.

# TOMBSTONE: MOJOLEARN_SGD_LOOP_CHECK_EVERY (arm sgd-check-1 NOISE: 22 cells median 1.00, 0.97..1.11; A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SGD_LOOP_CHECK_EVERY.ab-outcome-2.patch; record in docs/TOMBSTONES.md.

#: The minibatch epoch's arms (`_SgdMbEpochs.arm`).
comptime SGD_ARM_CHUNK = 1
comptime SGD_ARM_FUSE = 2
comptime SGD_ARM_THREE = 3


def sgd_loop_check_every(epoch_launches: Int, max_iter: Int, has_criterion: Bool) -> Int:
    """Epochs between two reads of an SGD epoch loop. Without a tolerance the
    only stop is a non-finite fit (the gate keeps the rest of the bound a
    no-op), so the loop reads once, at the bound. With one it is Program.fit's
    rule (autograd/program_loop.mojo `fit_epochs_per_read`) over the launches
    of an epoch (what an epoch enqueued past the stop still costs: gated
    launches that return at once): about FIT_STEPS_PER_READ launches between
    two reads, never less than one epoch. A cost rule over the epoch's launch
    count, the same on every vendor; it keys on no dimension and moves no bit."""
    if not has_criterion:
        return max(max_iter, 1)
    return fit_epochs_per_read(epoch_launches, max_iter, 0)


@always_inline
def _sgd_gate(mut registers: LoopRegisters) -> IP:
    """The loop's register block as the epoch kernels' gate (word 0: done)."""
    return IP(unsafe_from_address=Int(registers.words.unsafe_ptr()))


def _sgd_rowsq_once(mut ctx: DeviceContext, mut wit: Witness, x: FP, n: Int, d: Int, sqp: FP) raises:
    """The PA rates' |x_i|^2 (`sgd_rowsq_kernel`) once a fit, its own witness
    unit: X does not change between epochs, so the per-epoch recompute (n d
    multiply-adds an epoch) is gone; the same words."""
    var tries = 0
    while True:  # driver-loop: over Metal witness reruns of one launch (x_linear/witness.mojo), at most WITNESS_TRIES
        var nonce = wit.begin()
        ctx.enqueue_function[sgd_rowsq_kernel](
            x, Int32(n), Int32(d), sqp, wit.p(), Int32(0), nonce, grid_dim=_xg_blocks(n), block_dim=XG_TPB,
        )
        if wit.ok(ctx, _xg_blocks(n), "SGD row norms"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()


struct _SgdMbEpochs[ASKS: Bool](LoopStep, Movable):
    """`_sgd_mb_grid`'s fit: its buffers and constants, and one epoch of
    problem `c` as a step of the bounded device loop (`enqueue_step`).
    `ASKS` (lane w698, chosen once per fit): the fit averages or stops
    early; False compiles neither's statements into the epoch."""
    var ctx: DeviceContext
    var wit: Witness
    var dx: DeviceBuffer[DType.float32]
    var dy: DeviceBuffer[DType.float32]
    var dys: DeviceBuffer[DType.float32]
    var dsw: DeviceBuffer[DType.float32]
    var didx: DeviceBuffer[DType.int32]
    var ddl: DeviceBuffer[DType.float32]
    var dlv: DeviceBuffer[DType.float32]
    var dparts: DeviceBuffer[DType.float32]
    var dw: DeviceBuffer[DType.float32]
    var dbias: DeviceBuffer[DType.float32]
    var dobj: DeviceBuffer[DType.float32]
    var dws: DeviceBuffer[DType.float32]
    var dbs: DeviceBuffer[DType.float32]
    var dw2: DeviceBuffer[DType.float32]
    var dbias2: DeviceBuffer[DType.float32]
    var dcnt: DeviceBuffer[DType.int32]
    var ddlt: DeviceBuffer[DType.float32]
    var dci: DeviceBuffer[DType.int32]
    var dcf: DeviceBuffer[DType.float32]
    var ddotp: DeviceBuffer[DType.float32]
    var dsq: DeviceBuffer[DType.float32]
    var dstt: DeviceBuffer[DType.float32]
    var dvp: DeviceBuffer[DType.float32]
    var dact: DeviceBuffer[DType.int32]
    var dres: DeviceBuffer[DType.float32]
    var hci: List[Int32]
    var hcf: List[Float32]
    var hst: List[Float32]
    var hb0: List[Float32]
    var fp: List[Float32]
    var k: Int
    var loss: Int
    var penalty: Int
    var lr: Int
    var fi: Bool
    var max_iter: Int
    var nic: Int
    var do_shuffle: Bool
    var seed_lo: Int32
    var seed_hi: Int32
    var has_sw: Bool
    var has_cw: Bool
    var bsum: Bool
    var n: Int
    var d: Int
    var batch: Int
    var problems: Int
    var one_class: Bool
    var alpha: Float32
    var l1r: Float32
    var eta0: Float32
    var power_t: Float32
    var eps: Float32
    var tol: Float32
    var sub: Int
    var dblk: Int
    var nsub: Int
    var ocm: Int
    var chunk: Int
    var arm: Int
    var pa_rate: Bool
    var dev_eta: Int
    var need_obj: Bool
    var c: Int
    var wpos: Float32
    var wneg: Float32
    var opt_init: Float32
    var t: Int
    # THE WARM START (lane w520-s1): the request's words and the address of its
    # start words [coef (P x d) | intercept (P)] in the host target block (0: cold)
    var warm: _SgdWarm
    var warm_block: Int
    # store_history (lane w530-t11): ip[SGD_IP_HISTORY]; the epoch end's HIST variant writes problem c's block of dres
    var keep_hist: Bool
    # AVERAGED SGD AND EARLY STOPPING (lane w698, x_linear/sgd.mojo; `_SgdAvgEs`): read once per fit; a fit that asks
    # for either takes the three-launch arm (its step kernel's AVG variant, the ES epoch end)
    var ae: _SgdAvgEs
    # the rows an epoch visits: n, or the training rows (ES)
    var rows: Int
    # the step kernels' objective sums: need_obj without ES (ES computes no training objective, as scikit-learn's)
    var sum_obj: Bool
    # AVG: problem c's running averages (d weights, its intercept), their epoch-start copies (a Metal witness rerun
    # restores them), the sample counter after the last batch enqueued
    var davg: DeviceBuffer[DType.float32]
    var davgb: DeviceBuffer[DType.float32]
    var davs: DeviceBuffer[DType.float32]
    var davbs: DeviceBuffer[DType.float32]
    var havgb: List[Float32]
    var u: Int
    # ES: the order words, the held-out terms, the fold's scratch, the denominator
    var dord: DeviceBuffer[DType.int32]
    var dterm: DeviceBuffer[DType.float32]
    var dvsc: DeviceBuffer[DType.float32]
    var dvden: DeviceBuffer[DType.float32]

    def __init__(out self, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                 n_out: Int, yh: FP) raises:
        # (`yh`, lane w1090c: `_sgd_block_host(y, ..)`, the block's words behind the targets and the weights as host words)
        var ctx = linear_ctx()
        var k = Int(ip[0])
        var loss = Int(ip[1])
        var penalty = Int(ip[2])
        var lr = Int(ip[3])
        var fi = Int(ip[4]) != 0
        var has_sw = Int(ip[10]) != 0
        var has_cw = Int(ip[11]) != 0
        var batch = sgd_batch(Int(ip[12]), Int(ip[0]), n)
        var bsum = len(ip) > 13 and Int(ip[13]) != 0
        var ae = _sgd_avg_es_of(ip, n, d, has_sw, k)
        var alpha = fp[0]
        var l1r = fp[1]
        var eta0 = fp[2]
        var power_t = fp[3]
        var eps = fp[4]
        var tol = fp[5]
        if penalty == P_L2:
            l1r = Float32(0)
        elif penalty == P_L1:
            l1r = Float32(1)
        var problems = k if k > 2 else 1
        var one_class = k == 1
        var sub = mb_sub_size(batch)
        var dblk = mb_dblk(batch)
        var nsub = mb_subs(batch, sub)
        var ocm = mb_oc_mode(one_class, fi, has_sw)
        var chunk = SGD_CHUNK_DEFAULT
        var pa_rate = lr == LR_PA1 or lr == LR_PA2
        var max_iter = Int(ip[5])
        self.dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
        self.dys = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        self.dsw = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        self.didx = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        self.ddl = ctx.enqueue_create_buffer[DType.float32](batch)
        self.dlv = ctx.enqueue_create_buffer[DType.float32](batch)
        self.dparts = ctx.enqueue_create_buffer[DType.float32]((d + 2) * nsub)
        self.dw = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
        # the intercept as (hi, lo): the one-class float-float (SGD_OC_MB_IMPLICIT;
        # the low word stays 0 and unread with ocm 0)
        self.dbias = ctx.enqueue_create_buffer[DType.float32](2)
        self.dobj = ctx.enqueue_create_buffer[DType.float32](1)
        self.dws = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
        self.dbs = ctx.enqueue_create_buffer[DType.float32](2)
        # the implicit step's per-thread counts (the chunk kernel's width or a
        # XG_TPB block) and the step word
        self.dcnt = ctx.enqueue_create_buffer[DType.int32](max(SGD_CHUNK_TPB, XG_TPB))
        self.ddlt = ctx.enqueue_create_buffer[DType.float32](1)
        self.ddlt.enqueue_fill(Float32(0))
        var hb0 = List[Float32](length=2, fill=Float32(0))
        hb0[0] = Float32(1) if one_class else Float32(0)
        # SGD_IDN_MB_FUSE: the pair the fused step writes while it reads dw / dbias
        self.dw2 = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
        self.dbias2 = ctx.enqueue_create_buffer[DType.float32](2)
        # TOMBSTONE: MOJOLEARN_CLASSICAL_SGD_EPOCH_CONTIGUOUS (removed) deleted 2026-11-09 by lane
        # n3-sgd-minibatch-loops; code recoverable at integ/pre-0867-w2 f59d913b0b.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_SGD_EPOCH_CONTIGUOUS.patch
        var wcap = 0
        var ws0 = 0
        while ws0 < n:  # driver-loop: over the epoch's batches, sizing the witness words once a fit
            var wbs = min(batch, n - ws0)
            wcap += _sgd_row_blocks(wbs) + _xg_blocks((d + 2) * mb_subs(wbs, sub)) + _xg_blocks(d + 2) + (1 if ocm == 2 else 0)
            ws0 += wbs
        wcap += _xg_blocks(n)
        if ae.es:
            # the ES epoch end's unit: the held-out terms' blocks, then the end kernel's one (lane w698)
            wcap = max(wcap, _sgd_end_blocks(ae.n_val) + 1)
        var wit = Witness(ctx, max(wcap, 1))
        self.dci = ctx.enqueue_create_buffer[DType.int32](17)
        self.ddotp = ctx.enqueue_create_buffer[DType.float32](max(batch * ((d + MB_DBLK - 1) // MB_DBLK), 1))
        self.dsq = ctx.enqueue_create_buffer[DType.float32](max(n, 1) if pa_rate else 1)
        self.dcf = ctx.enqueue_create_buffer[DType.float32](9)
        var hci = List[Int32](length=17, fill=Int32(0))
        var hcf = List[Float32](length=9, fill=Float32(0))
        hci[0] = Int32(n)
        hci[1] = Int32(batch)
        hci[2] = Int32(d)
        hci[3] = Int32(loss)
        hci[4] = Int32(1 if has_sw else 0)
        hci[5] = Int32(1 if has_cw else 0)
        hci[6] = Int32(lr)
        hci[7] = Int32(nsub)
        hci[8] = Int32(penalty)
        hci[9] = Int32(1 if fi else 0)
        hci[12] = Int32(1 if bsum else 0)
        hci[13] = Int32(sub)
        hci[14] = Int32(dblk)
        hci[15] = Int32(1 if pa_rate else 0)
        hci[16] = Int32(ocm)
        hcf[0] = eps
        hcf[3] = eta0
        hcf[5] = alpha
        hcf[6] = l1r
        hcf[7] = power_t
        if n_x > 0:
            fold_x_fill(ctx, self.dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
        if has_sw:
            fold_x_fill_at(ctx, self.dsw, Int(y), n, n)  # host words as before, or the block's slot (lane w1090c)
        self.dy = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        if not one_class and n > 0:
            fold_x_fill_at(ctx, self.dy, Int(y), 0, n)  # host words as before, or the block's slot (lane w1090c)
        comptime if SGD_IDN_DEV_FINITE:
            _sgd_finite_device(ctx, FP(unsafe_from_address=Int(self.dx.unsafe_ptr())), n_x, y, n_y)
        var seed = (UInt64(UInt32(ip[9])) << 32) | UInt64(UInt32(ip[8]))
        self.seed_lo = Int32(Int(UInt32(seed & UInt64(0xFFFFFFFF))))
        self.seed_hi = Int32(Int(UInt32(seed >> 32)))
        # the epoch end on the device (x_linear/sgd_end.mojo): its state, the
        # penalty fold's scratch, the result words
        self.dstt = ctx.enqueue_create_buffer[DType.float32](SGD_MB_WORDS)
        self.dvp = ctx.enqueue_create_buffer[DType.float32](vscratch(d) + 16)
        self.dres = ctx.enqueue_create_buffer[DType.float32](max(n_out, 1))
        self.dres.enqueue_fill(Float32(0))
        # the epoch end's activity word: always 1 here (the loop's gate stops
        # the problem), the one-vs-rest driver's per-problem word otherwise
        self.dact = ctx.enqueue_create_buffer[DType.int32](1)
        self.dact.enqueue_fill(Int32(1))
        self.dev_eta = 0 if (lr == LR_PA1 or lr == LR_PA2 or lr == LR_OPTIMAL or lr == LR_INVSCALING) else 1
        self.need_obj = tol > Float32(-3.0e38)
        var arm = SGD_ARM_THREE
        if batch <= XG_TPB and d + 2 <= XG_TPB:
            # TOMBSTONE: lane fg-linear S1 (MOJOLEARN_IDN_SGD_EPOCH_KERNEL, large batches through this chunk kernel)
            # deleted 2026-10-09 (lane postmerge-act-2): noise, sgd-clf istella NV 0.99x / AMD 1.00x, taxi 1.00x / 1.00x
            # (nv n0606->n0615, amd a1065->a1074), accuracy SAME, same digests; code recoverable at main 5c137b55e.
            arm = SGD_ARM_CHUNK
        elif SGD_IDN_MB_FUSE:
            arm = SGD_ARM_FUSE
        if ae.avg or ae.es:
            # lane w698: the averaged and the early-stopped fits take the three-launch arm, whose step kernel has the
            # AVG variant and whose epoch end the ES one (the same helpers in the same order as the chunk and fused
            # arms: their words, so the arms agree and the host column's `sgd_mb_one` equals them); a fit asking
            # for neither keeps its arm
            arm = SGD_ARM_THREE
        if pa_rate and arm == SGD_ARM_CHUNK:
            # the chunk kernel reads the PA rows' norms (ci[15]); once a fit
            _sgd_rowsq_once(ctx, wit, FP(unsafe_from_address=Int(self.dx.unsafe_ptr())), n, d,
                            FP(unsafe_from_address=Int(self.dsq.unsafe_ptr())))
        # AVG (lane w698): the running averages and their epoch-start copies (one word each for a fit without)
        self.davg = ctx.enqueue_create_buffer[DType.float32](max(d, 1) if ae.avg else 1)
        self.davgb = ctx.enqueue_create_buffer[DType.float32](1)
        self.davs = ctx.enqueue_create_buffer[DType.float32](max(d, 1) if ae.avg else 1)
        self.davbs = ctx.enqueue_create_buffer[DType.float32](1)
        self.havgb = List[Float32](length=1, fill=Float32(0))
        # ES (lane w698): the order words (n: [training | held-out]), the n_val held-out terms, the fold's
        # vscratch(n_val) words (`_vfold_team` writes parts[0, 2 vchunks)), the denominator
        self.dord = ctx.enqueue_create_buffer[DType.int32](max(n, 1) if ae.es else 1)
        self.dterm = ctx.enqueue_create_buffer[DType.float32](max(ae.n_val, 1) if ae.es else 1)
        self.dvsc = ctx.enqueue_create_buffer[DType.float32](vscratch(max(ae.n_val, 1)) if ae.es else 1)
        self.dvden = ctx.enqueue_create_buffer[DType.float32](1)
        if ae.es:
            ctx.enqueue_copy(dst_buf=self.dord, src_ptr=IP(unsafe_from_address=Int(yh.unsafe_offset(ae.ord_at))))
            _sgd_val_den_once(ctx, wit, FP(unsafe_from_address=Int(self.dy.unsafe_ptr())),
                              FP(unsafe_from_address=Int(self.dsw.unsafe_ptr())),
                              IP(unsafe_from_address=Int(self.dord.unsafe_ptr())), ae, has_sw,
                              FP(unsafe_from_address=Int(self.dterm.unsafe_ptr())),
                              FP(unsafe_from_address=Int(self.dvsc.unsafe_ptr())),
                              FP(unsafe_from_address=Int(self.dvden.unsafe_ptr())))
        self.rows = ae.n_tr if ae.es else n
        self.sum_obj = self.need_obj and not ae.es
        self.u = ae.avg_u0
        self.ae = ae.copy()
        self.wit = wit^
        self.hci = hci^
        self.hcf = hcf^
        self.hst = List[Float32](length=SGD_MB_WORDS, fill=Float32(0))
        self.hb0 = hb0^
        self.fp = fp.copy()
        self.keep_hist = len(ip) > SGD_IP_HISTORY and Int(ip[SGD_IP_HISTORY]) != 0
        self.k = k
        self.loss = loss
        self.penalty = penalty
        self.lr = lr
        self.fi = fi
        self.max_iter = max_iter
        self.nic = Int(ip[6])
        self.do_shuffle = Int(ip[7]) != 0
        self.has_sw = has_sw
        self.has_cw = has_cw
        self.bsum = bsum
        self.n = n
        self.d = d
        self.batch = batch
        self.problems = problems
        self.one_class = one_class
        self.alpha = alpha
        self.l1r = l1r
        self.eta0 = eta0
        self.power_t = power_t
        self.eps = eps
        self.tol = tol
        self.sub = sub
        self.dblk = dblk
        self.nsub = nsub
        self.ocm = ocm
        self.chunk = chunk
        self.arm = arm
        self.pa_rate = pa_rate
        self.c = 0
        self.wpos = Float32(1)
        self.wneg = Float32(1)
        self.opt_init = Float32(0)
        self.t = 1
        self.warm = _sgd_warm_of(ip, n, has_sw)
        # the host target block outlives this step (the caller's words, alive for the whole fit call)
        # (lane w1090c: `yh`, the block's words behind the targets and the weights as host words, kept by the caller)
        self.warm_block = Int(yh.unsafe_offset(self.warm.at)) if self.warm.warm else 0
        self.ctx = ctx^

    def epoch_launches(self) -> Int:
        """The launches of one epoch on this fit's arm (the cost of an epoch
        enqueued past the stop: each returns at once)."""
        var nb = (self.n + self.batch - 1) // max(self.batch, 1)
        var tail = 3 + (1 if self.do_shuffle else 0)
        if self.arm == SGD_ARM_CHUNK:
            return (nb + self.chunk - 1) // max(self.chunk, 1) + tail
        var per = 2 + (1 if self.ocm == 2 else 0)
        if self.arm == SGD_ARM_THREE:
            per += 1
        return nb * per + 1 + tail

    def begin_problem(mut self, c: Int) raises:
        """Problem c's targets, identity order, zero weights, start state and
        launch constants (sgd_fit's statements), enqueued; the previous
        problem's loop ended on a read, so the host words are free."""
        var cx = self.ctx.copy()
        self.c = c
        # the targets and the identity order on the device (sgd_fit's statements)
        cx.enqueue_function[sgd_ys_kernel](
            self.dy.unsafe_ptr(), self.dys.unsafe_ptr(), self.didx.unsafe_ptr(), Int32(self.n), Int32(self.k), Int32(c),
            Int32(1 if self.one_class else 0), grid_dim=_xg_blocks(self.n), block_dim=XG_TPB,
        )
        if self.warm.warm:
            # THE WARM START: problem c's d start weights and its start intercept
            cx.enqueue_copy(dst_buf=self.dw, src_ptr=FP(unsafe_from_address=self.warm_block).unsafe_offset(c * self.d))
            # (SGDOneClassSVM's start word is its offset_ o: the intercept 1 - o, `_sgd_warm_intercept`)
            var v = ld(FP(unsafe_from_address=self.warm_block), self.problems * self.d + c)
            self.hb0[0] = fs(Float32(1), v) if self.one_class else v
            self.hb0[1] = Float32(0)
        else:
            self.dw.enqueue_fill(Float32(0))
        cx.enqueue_copy(dst_buf=self.dbias, src_ptr=self.hb0.unsafe_ptr())
        self.wpos = self.fp[6 + c] if self.has_cw else Float32(1)
        self.wneg = self.fp[6 + self.problems + c] if self.has_cw else Float32(1)
        self.opt_init = mb_optimal_init(self.loss, self.alpha, self.eps) if self.lr == LR_OPTIMAL else Float32(0)
        self.t = self.warm.t0
        # ES (lane w698): the best score starts at -3.0e38 (their -inf), the loss rule's best objective at 3.0e38
        self.hst[0] = Float32(-3.0e38) if self.ae.es else Float32(3.0e38)
        self.hst[1] = Float32(0)
        self.hst[2] = self.eta0
        cx.enqueue_copy(dst_buf=self.dstt, src_ptr=self.hst.unsafe_ptr())
        if self.ae.es and not self.do_shuffle:
            # early stopping's unshuffled order: the order words themselves, the training rows ascending first
            # (the host's `sgd_order_fill` unshuffled), over the identity order `sgd_ys_kernel` wrote; the epochs read
            # positions below n_tr only (both buffers are n words)
            cx.enqueue_copy(dst_buf=self.didx, src_buf=self.dord)
        if self.ae.avg:
            # problem c's running averages from zero (a fit), or from the warm start's average words (a partial_fit
            # continues them; SGDOneClassSVM's word is its averaged offset_ o: the averaged intercept 1 - o)
            self.u = self.ae.avg_u0
            if self.warm.warm and self.ae.avg_at != 0:
                var aw = Int(self.warm_block) - 4 * self.warm.at + 4 * self.ae.avg_at
                cx.enqueue_copy(dst_buf=self.davg, src_ptr=FP(unsafe_from_address=aw).unsafe_offset(c * self.d))
                var v = ld(FP(unsafe_from_address=aw), self.problems * self.d + c)
                self.havgb[0] = fs(Float32(1), v) if self.one_class else v
            else:
                self.davg.enqueue_fill(Float32(0))
                self.havgb[0] = Float32(0)
            cx.enqueue_copy(dst_buf=self.davgb, src_ptr=self.havgb.unsafe_ptr())
        self.hcf[4] = self.eta0
        self.hcf[1] = self.wpos
        self.hcf[2] = self.wneg
        self.hcf[8] = self.opt_init
        self.hci[10] = Int32(1 if self.need_obj else 0)
        self.hci[11] = Int32(1 if self.one_class else 0)
        cx.enqueue_copy(dst_buf=self.dci, src_ptr=self.hci.unsafe_ptr())
        cx.enqueue_copy(dst_buf=self.dcf, src_ptr=self.hcf.unsafe_ptr())

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        """Epoch `it - 1` of problem `c`: its batches (the arm's kernels), the
        epoch end, the averaging sum, the criterion; every kernel gated."""
        var cx = self.ctx.copy()
        var epoch = it - 1
        var gate = _sgd_gate(registers)
        var par = epoch % 2
        var n = self.n
        var d = self.d
        var batch = self.batch
        var lr = self.lr
        var eta0 = self.eta0
        var alpha = self.alpha
        var power_t = self.power_t
        var bsum = self.bsum
        # the epoch as ONE guarded unit (x_linear/witness.mojo): its steps
        # update the weights in place, so a cut epoch restores the weights
        # it started from and replays the same batches
        cx.enqueue_copy(dst_buf=self.dws, src_buf=self.dw)
        cx.enqueue_copy(dst_buf=self.dbs, src_buf=self.dbias)
        # (lane w698: `Self.ASKS` is a compile-time word; every test behind it is folded away in the default fit's epoch)
        if Self.ASKS and self.ae.avg:
            # the running averages are part of the guarded epoch too
            cx.enqueue_copy(dst_buf=self.davs, src_buf=self.davg)
            cx.enqueue_copy(dst_buf=self.davbs, src_buf=self.davgb)
        var t_start = self.t
        var u_start = self.u
        var tries = 0
        while True:  # driver-loop: over Metal witness reruns of one epoch (x_linear/witness.mojo), at most WITNESS_TRIES
            var nonce = self.wit.begin()
            var wo = 0
            var t = t_start
            var u = u_start
            if self.do_shuffle:
                if Self.ASKS and self.ae.es:
                    # early stopping (lane w698): the training rows in the epoch's keyed order (`sgd_order_fill`)
                    cx.enqueue_function[sgd_perm_es_kernel](
                        self.didx.unsafe_ptr(), self.dord.unsafe_ptr(), Int32(self.ae.n_tr), Int32(n), self.seed_lo,
                        self.seed_hi, Int32(self.warm.epoch_base + epoch), Int32(self.c), Int32(1), Int32(1), gate,
                        grid_dim=_sgd_end_blocks(self.ae.n_tr), block_dim=SGD_END_TPB,
                    )
                else:
                    # the epoch's order on the device (a thread a row; idempotent)
                    cx.enqueue_function[sgd_perm_kernel](
                        self.didx.unsafe_ptr(), Int32(n), self.seed_lo, self.seed_hi, Int32(self.warm.epoch_base + epoch),
                        Int32(self.c), Int32(1),
                        gate, grid_dim=_xg_blocks(n), block_dim=XG_TPB,
                    )
            # TOMBSTONE: MOJOLEARN_CLASSICAL_SGD_EPOCH_CONTIGUOUS (removed: the per-epoch re-gather of
            # X, y and sw) deleted 2026-11-09 by lane n3-sgd-minibatch-loops; code recoverable at
            # integ/pre-0867-w2 f59d913b0b.
            # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_SGD_EPOCH_CONTIGUOUS.patch
            # The batch kernels read the rows through the epoch's order.
            var xk = FP(unsafe_from_address=Int(self.dx.unsafe_ptr()))
            var ysk = FP(unsafe_from_address=Int(self.dys.unsafe_ptr()))
            var swk = FP(unsafe_from_address=Int(self.dsw.unsafe_ptr()))
            var idxk = IP(unsafe_from_address=Int(self.didx.unsafe_ptr()))
            var etp = FP(unsafe_from_address=Int(self.dstt.unsafe_ptr())).unsafe_offset(4 * par).unsafe_offset(2)
            self.dobj.enqueue_fill(Float32(0))
            var start = 0
            if self.arm == SGD_ARM_CHUNK:
                # the PA rows' norms are the fit's (`_sgd_rowsq_once`), not
                # recomputed an epoch
                while start < n:  # driver-loop: over the epoch's chunks of `chunk` minibatches, one launch each
                    var nbt = 0
                    var tt = t
                    var s1 = start
                    while nbt < self.chunk and s1 < n:  # driver-loop: over a chunk's minibatches, counting t on the host
                        var bs1 = min(batch, n - s1)
                        tt += bs1 if bsum else 1
                        s1 += bs1
                        nbt += 1
                    cx.enqueue_function[sgd_mb_chunk_kernel](
                        self.dx.unsafe_ptr(), self.dys.unsafe_ptr(), self.didx.unsafe_ptr(), self.dw.unsafe_ptr(),
                        self.dbias.unsafe_ptr(), self.dsw.unsafe_ptr(), self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(),
                        self.dparts.unsafe_ptr(), self.dobj.unsafe_ptr(), self.dci.unsafe_ptr(), self.dcf.unsafe_ptr(),
                        self.ddotp.unsafe_ptr(), self.dsq.unsafe_ptr(), self.dcnt.unsafe_ptr(),
                        Int32(start), Int32(nbt), Int32(t),
                        gate, self.wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=SGD_CHUNK_TPB,
                    )
                    wo += 1
                    t = tt
                    start = s1
            elif self.arm == SGD_ARM_FUSE:
                # the weights are in dw / dbias at the epoch's start (and
                # after a restore); cur names the pair the last step wrote
                var cur = 0
                var bs_prev = 0
                var et_prev = eta0
                # host-side addresses (the two pairs swap roles a batch)
                var wa = Int(self.dw.unsafe_ptr())
                var wb = Int(self.dw2.unsafe_ptr())
                var ba = Int(self.dbias.unsafe_ptr())
                var bb = Int(self.dbias2.unsafe_ptr())
                while start < n:  # driver-loop: over the epoch's minibatches, two or three launches each
                    var bs = min(batch, n - start)
                    var et = mb_eta(lr, eta0, eta0, alpha, power_t, self.opt_init, t)
                    if bs_prev == 0:
                        cx.enqueue_function[sgd_mb_rows_kernel](
                            xk, ysk, idxk, Int32(start), Int32(bs), Int32(d),
                            self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), Int32(self.loss), self.eps, swk,
                            Int32(1 if self.has_sw else 0), self.wpos, self.wneg, Int32(1 if self.has_cw else 0),
                            self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(), Int32(lr), eta0, Int32(self.dblk),
                            Int32(self.ocm), gate, self.wit.p(), Int32(wo), nonce, grid_dim=_sgd_row_blocks(bs),
                            block_dim=SGD_ROW_TPB,
                        )
                    else:
                        var w_src = FP(unsafe_from_address=wa if cur == 0 else wb)
                        var b_src = FP(unsafe_from_address=ba if cur == 0 else bb)
                        var w_dst = FP(unsafe_from_address=wb if cur == 0 else wa)
                        var b_dst = FP(unsafe_from_address=bb if cur == 0 else ba)
                        cx.enqueue_function[sgd_mb_steprows_kernel](
                            self.dparts.unsafe_ptr(), w_src, b_src, w_dst, b_dst,
                            self.dobj.unsafe_ptr(), xk, ysk, idxk, swk,
                            self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(), self.dci.unsafe_ptr(), self.dcf.unsafe_ptr(),
                            etp, self.ddlt.unsafe_ptr(),
                            Int32(start), Int32(bs_prev), Int32(bs), et_prev, Int32(self.dev_eta),
                            gate, self.wit.p(), Int32(wo), nonce, grid_dim=_sgd_row_blocks(bs), block_dim=SGD_ROW_TPB,
                        )
                        cur = 1 - cur
                    wo += _sgd_row_blocks(bs)
                    if self.ocm == 2:
                        # the implicit step of this batch (its rows' margins
                        # above), dlt[0] for the step the next launch takes
                        cx.enqueue_function[sgd_mb_oc_kernel](
                            self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(), Int32(bs), et, alpha, Int32(1 if bsum else 0),
                            self.dcnt.unsafe_ptr(), self.ddlt.unsafe_ptr(), etp, Int32(self.dev_eta), gate, self.wit.p(),
                            Int32(wo), nonce, grid_dim=1, block_dim=XG_TPB,
                        )
                        wo += 1
                    cx.enqueue_function[sgd_mb_parts_kernel](
                        xk, Int32(d), idxk, Int32(start), self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(),
                        Int32(bs), Int32(self.nsub), self.dparts.unsafe_ptr(), Int32(self.sub), gate, self.wit.p(),
                        Int32(wo), nonce, grid_dim=_xg_blocks((d + 2) * mb_subs(bs, self.sub)), block_dim=XG_TPB,
                    )
                    wo += _xg_blocks((d + 2) * mb_subs(bs, self.sub))
                    bs_prev = bs
                    et_prev = et
                    t += bs if bsum else 1
                    start += bs
                # the last batch's step, landing in dw / dbias: in place
                # when the weights are there, else the step-only launch
                if bs_prev > 0 and cur == 0:
                    cx.enqueue_function[sgd_mb_step_kernel](
                        self.dparts.unsafe_ptr(), Int32(self.nsub), Int32(bs_prev), Int32(d), self.dw.unsafe_ptr(),
                        self.dbias.unsafe_ptr(), self.dobj.unsafe_ptr(), et_prev, alpha, self.l1r, Int32(self.penalty),
                        Int32(1 if self.fi else 0), Int32(1 if self.need_obj else 0),
                        Int32(1 if self.one_class else 0), Int32(1 if bsum else 0), Int32(self.sub),
                        etp, Int32(self.dev_eta), Int32(self.ocm), self.ddlt.unsafe_ptr(), gate, self.wit.p(),
                        Int32(wo), nonce, grid_dim=_xg_blocks(d + 2), block_dim=XG_TPB,
                    )
                    wo += _xg_blocks(d + 2)
                elif bs_prev > 0:
                    cx.enqueue_function[sgd_mb_steprows_kernel](
                        self.dparts.unsafe_ptr(), self.dw2.unsafe_ptr(), self.dbias2.unsafe_ptr(), self.dw.unsafe_ptr(),
                        self.dbias.unsafe_ptr(), self.dobj.unsafe_ptr(), xk, ysk, idxk, swk,
                        self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(), self.dci.unsafe_ptr(), self.dcf.unsafe_ptr(),
                        etp, self.ddlt.unsafe_ptr(),
                        Int32(start), Int32(bs_prev), Int32(0), et_prev, Int32(self.dev_eta),
                        gate, self.wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=XG_TPB,
                    )
                    wo += 1
            elif Self.ASKS and self.ae.avg:
                # lane w698: the averaged fit's three-launch batches (the step kernel's AVG variant)
                var three = self._three_batches[True](cx, gate, nonce, etp, xk, ysk, swk, idxk, wo, t, u_start)
                wo = three[0]
                t = three[1]
                u = three[2]
            else:
                var three = self._three_batches[False](cx, gate, nonce, etp, xk, ysk, swk, idxk, wo, t, u_start)
                wo = three[0]
                t = three[1]
            if self.wit.ok(cx, wo, "SGD epoch"):
                self.t = t
                self.u = u
                break
            tries += 1
            if tries >= WITNESS_TRIES:
                self.wit.fail()
            cx.enqueue_copy(dst_buf=self.dw, src_buf=self.dws)
            cx.enqueue_copy(dst_buf=self.dbias, src_buf=self.dbs)
            if Self.ASKS and self.ae.avg:
                cx.enqueue_copy(dst_buf=self.davg, src_buf=self.davs)
                cx.enqueue_copy(dst_buf=self.davgb, src_buf=self.davbs)
        # the epoch end (one block, its own guarded unit; reads parity par,
        # writes 1 - par); its stop and failed words stay on the device
        tries = 0
        # ES (lane w698): the held-out terms' blocks run first in the unit, the end kernel's word after them
        var vb = 0
        if Self.ASKS and self.ae.es:
            vb = _sgd_end_blocks(self.ae.n_val)
        while True:  # driver-loop: over Metal witness reruns of the epoch end, at most WITNESS_TRIES
            var nonce = self.wit.begin()
            if Self.ASKS and self.ae.es:
                self._es_end(cx, gate, nonce, par, epoch, vb)
            elif self.keep_hist:
                # store_history (lane w530-t11): the HIST variant, problem c's history block of dres
                var a_hist = Int(self.dres.unsafe_ptr()) + 4 * (sgd_history_word(self.problems, d)
                    + self.c * (1 + self.max_iter))
                cx.enqueue_function[sgd_mb_end_kernel[True]](  # small-launch(d: weights): as below
                    self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), self.dobj.unsafe_ptr(), self.dstt.unsafe_ptr(),
                    self.dcf.unsafe_ptr(), self.dvp.unsafe_ptr(), Int32(d), Int32(n), alpha, self.l1r,
                    Int32(self.penalty), self.tol, Int32(self.nic), Int32(lr), Int32(1 if self.need_obj else 0),
                    Int32(1 if self.one_class else 0), Int32(par), gate, self.dact.unsafe_ptr(), self.wit.p(), Int32(0),
                    nonce, FP(unsafe_from_address=a_hist), Int32(epoch), grid_dim=1, block_dim=SGD_END_TPB,
                )
            else:
                cx.enqueue_function[sgd_mb_end_kernel[False]](  # small-launch(d: weights): one block strides the d weights and two vfold sums; n only divides the objective
                    self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), self.dobj.unsafe_ptr(), self.dstt.unsafe_ptr(),
                    self.dcf.unsafe_ptr(), self.dvp.unsafe_ptr(), Int32(d), Int32(n), alpha, self.l1r, Int32(self.penalty),
                    self.tol, Int32(self.nic), Int32(lr), Int32(1 if self.need_obj else 0),
                    Int32(1 if self.one_class else 0), Int32(par), gate, self.dact.unsafe_ptr(), self.wit.p(), Int32(0),
                    nonce, FP(unsafe_from_address=Int(self.dobj.unsafe_ptr())), Int32(0),
                    grid_dim=1, block_dim=SGD_END_TPB,
                )
            if self.wit.ok(cx, 1 + vb, "SGD epoch end"):
                break
            tries += 1
            if tries >= WITNESS_TRIES:
                self.wit.fail()
        var flags = FP(unsafe_from_address=Int(self.dstt.unsafe_ptr())).unsafe_offset(SGD_MB_FLAGS)
        cx.enqueue_function[sgd_flags_crit_kernel](  # small-launch(one word): the epoch loop's stop criterion
            gate, flags, Int32(it), grid_dim=1, block_dim=1,
        )
        loop_lap(ctx, timers, "sgd_epoch")

    @always_inline
    def _three_batches[AVG: Bool](
        mut self, mut cx: DeviceContext, gate: IP, nonce: Int32, etp: FP, xk: FP, ysk: FP, swk: FP, idxk: IP,
        wo0: Int, t0: Int, u0: Int,
    ) raises -> Tuple[Int, Int, Int]:
        """The three-launch arm's batches of one epoch (the rows, the one-class implicit step, the partials, the
        step) over the epoch's `rows`, t counted on the host; returns (the witness words used, t, u). `AVG` (lane
        w698, compile time): each step's averaging weight (`sgd_avg_span` over the sample counter u, the host's
        `sgd_mb_one` AVG words) to `sgd_mb_step_avg_kernel`. The default instantiation, inlined, is the launches this
        arm made before."""
        var wo = wo0
        var t = t0
        var u = u0
        var start = 0
        var rows = self.rows
        var batch = self.batch
        var d = self.d
        var lr = self.lr
        var eta0 = self.eta0
        var alpha = self.alpha
        var power_t = self.power_t
        var bsum = self.bsum
        var sum_obj = Int32(1 if self.sum_obj else 0)
        while start < rows:  # driver-loop: over the epoch's minibatches, three or four launches each
            var bs = min(batch, rows - start)
            var et = mb_eta(lr, eta0, eta0, alpha, power_t, self.opt_init, t)
            cx.enqueue_function[sgd_mb_rows_kernel](
                xk, ysk, idxk, Int32(start), Int32(bs), Int32(d),
                self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), Int32(self.loss), self.eps, swk,
                Int32(1 if self.has_sw else 0), self.wpos, self.wneg, Int32(1 if self.has_cw else 0),
                self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(), Int32(lr), eta0, Int32(self.dblk),
                Int32(self.ocm), gate, self.wit.p(), Int32(wo), nonce, grid_dim=_sgd_row_blocks(bs),
                block_dim=SGD_ROW_TPB,
            )
            wo += _sgd_row_blocks(bs)
            if self.ocm == 2:
                cx.enqueue_function[sgd_mb_oc_kernel](
                    self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(), Int32(bs), et, alpha, Int32(1 if bsum else 0),
                    self.dcnt.unsafe_ptr(), self.ddlt.unsafe_ptr(), etp,
                    Int32(self.dev_eta), gate, self.wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=XG_TPB,
                )
                wo += 1
            cx.enqueue_function[sgd_mb_parts_kernel](
                xk, Int32(d), idxk, Int32(start), self.ddl.unsafe_ptr(), self.dlv.unsafe_ptr(),
                Int32(bs), Int32(self.nsub), self.dparts.unsafe_ptr(), Int32(self.sub), gate, self.wit.p(),
                Int32(wo), nonce, grid_dim=_xg_blocks((d + 2) * mb_subs(bs, self.sub)), block_dim=XG_TPB,
            )
            wo += _xg_blocks((d + 2) * mb_subs(bs, self.sub))
            comptime if AVG:
                var span = sgd_avg_span(u, bs, self.ae.avg_a)
                u += bs
                cx.enqueue_function[sgd_mb_step_avg_kernel](
                    self.dparts.unsafe_ptr(), Int32(self.nsub), Int32(bs), Int32(d), self.dw.unsafe_ptr(),
                    self.dbias.unsafe_ptr(), self.dobj.unsafe_ptr(), et, alpha, self.l1r, Int32(self.penalty),
                    Int32(1 if self.fi else 0), sum_obj,
                    Int32(1 if self.one_class else 0), Int32(1 if bsum else 0), Int32(self.sub),
                    etp, Int32(self.dev_eta), Int32(self.ocm),
                    self.ddlt.unsafe_ptr(), gate, self.wit.p(), Int32(wo), nonce, self.davg.unsafe_ptr(),
                    self.davgb.unsafe_ptr(), i2f(span[0]), i2f(max(span[1], 1)),
                    grid_dim=_xg_blocks(d + 2), block_dim=XG_TPB,
                )
            else:
                cx.enqueue_function[sgd_mb_step_kernel](
                    self.dparts.unsafe_ptr(), Int32(self.nsub), Int32(bs), Int32(d), self.dw.unsafe_ptr(),
                    self.dbias.unsafe_ptr(), self.dobj.unsafe_ptr(), et, alpha, self.l1r, Int32(self.penalty),
                    Int32(1 if self.fi else 0), sum_obj,
                    Int32(1 if self.one_class else 0), Int32(1 if bsum else 0), Int32(self.sub),
                    etp, Int32(self.dev_eta), Int32(self.ocm),
                    self.ddlt.unsafe_ptr(), gate, self.wit.p(), Int32(wo), nonce,
                    grid_dim=_xg_blocks(d + 2), block_dim=XG_TPB,
                )
            wo += _xg_blocks(d + 2)
            t += bs if bsum else 1
            start += bs
        return (wo, t, u)

    def _es_end(mut self, mut cx: DeviceContext, gate: IP, nonce: Int32, par: Int, epoch: Int, vb: Int) raises:
        """Early stopping's epoch end (lane w698): the held-out terms (`sgd_mb_val_kernel`, vb blocks, witness words
        [0, vb)), then the end kernel's ES variant over them (word vb), HIST when store_history: the host's
        `sgd_mb_one` ES statements."""
        var d = self.d
        cx.enqueue_function[sgd_mb_val_kernel](
            self.dx.unsafe_ptr(), self.dys.unsafe_ptr(), self.dsw.unsafe_ptr(), self.dord.unsafe_ptr(),
            self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), self.dterm.unsafe_ptr(), Int32(self.ae.n_tr),
            Int32(self.ae.n_val), Int32(d), Int32(1 if self.has_sw else 0), Int32(1 if self.ae.regression else 0),
            gate, self.wit.p(), Int32(0), nonce, grid_dim=vb, block_dim=SGD_END_TPB,
        )
        var a_term = Int(self.dterm.unsafe_ptr())
        var a_vsc = Int(self.dvsc.unsafe_ptr())
        var a_vden = Int(self.dvden.unsafe_ptr())
        if self.keep_hist:
            var a_hist = Int(self.dres.unsafe_ptr()) + 4 * (sgd_history_word(self.problems, d)
                + self.c * (1 + self.max_iter))
            cx.enqueue_function[sgd_mb_end_es_kernel[True]](  # small-launch(one block): the n_val terms' fold and d weights' finite test
                self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), self.dobj.unsafe_ptr(), self.dstt.unsafe_ptr(),
                self.dcf.unsafe_ptr(), self.dvp.unsafe_ptr(), Int32(d), Int32(self.rows), self.alpha, self.l1r,
                Int32(self.penalty), self.tol, Int32(self.nic), Int32(self.lr), Int32(1 if self.need_obj else 0),
                Int32(1 if self.one_class else 0), Int32(par), gate, self.dact.unsafe_ptr(), self.wit.p(), Int32(vb),
                nonce, FP(unsafe_from_address=a_hist), Int32(epoch), FP(unsafe_from_address=a_term),
                FP(unsafe_from_address=a_vsc), FP(unsafe_from_address=a_vden), Int32(self.ae.n_val),
                Int32(1 if self.ae.regression else 0), grid_dim=1, block_dim=SGD_END_TPB,
            )
        else:
            cx.enqueue_function[sgd_mb_end_es_kernel[False]](  # small-launch(one block): as above
                self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), self.dobj.unsafe_ptr(), self.dstt.unsafe_ptr(),
                self.dcf.unsafe_ptr(), self.dvp.unsafe_ptr(), Int32(d), Int32(self.rows), self.alpha, self.l1r,
                Int32(self.penalty), self.tol, Int32(self.nic), Int32(self.lr), Int32(1 if self.need_obj else 0),
                Int32(1 if self.one_class else 0), Int32(par), gate, self.dact.unsafe_ptr(), self.wit.p(), Int32(vb),
                nonce, FP(unsafe_from_address=Int(self.dobj.unsafe_ptr())), Int32(epoch), FP(unsafe_from_address=a_term),
                FP(unsafe_from_address=a_vsc), FP(unsafe_from_address=a_vden), Int32(self.ae.n_val),
                Int32(1 if self.ae.regression else 0), grid_dim=1, block_dim=SGD_END_TPB,
            )

    def end_problem(mut self, outcome: LoopOutcome, failed: Bool) raises -> Int:
        """Problem c's result words; the epochs it ran. AVG (lane w698): also its average block words."""
        var cx = self.ctx.copy()
        var epochs = outcome.stop_iteration if outcome.converged else max(self.max_iter, 0)
        cx.enqueue_function[sgd_mb_res_kernel](
            self.dw.unsafe_ptr(), self.dbias.unsafe_ptr(), self.dres.unsafe_ptr(), Int32(self.c), Int32(self.d),
            Int32(self.problems), Int32((2 if self.ocm != 0 else 1) if self.one_class else 0),
            Int32(1 if failed else 0), grid_dim=_xg_blocks(self.d + 1), block_dim=XG_TPB,
        )
        if self.ae.avg:
            var at = sgd_avg_word(self.problems, self.d, self.max_iter if self.keep_hist else 0)
            cx.enqueue_function[sgd_avg_res_kernel](
                self.davg.unsafe_ptr(), self.davgb.unsafe_ptr(), self.dres.unsafe_ptr(), Int32(at), Int32(self.c),
                Int32(1), Int32(self.d), Int32(self.problems), Int32(1 if self.one_class else 0),
                self.dact.unsafe_ptr(), Int32(min(self.ae.avg_u0 + epochs * self.rows, 2147483647)),
                Int32(self.ae.avg_a), grid_dim=_sgd_end_blocks(self.d + 2), block_dim=SGD_END_TPB,
            )
        return epochs


def _sgd_mb_grid(x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                 n_out: Int, res: FP) raises:
    """The minibatch fit (`sgd_mb_one` per problem): each problem's epochs as
    the bounded device loop over `_SgdMbEpochs`."""
    var k = Int(ip[0])
    var problems = k if k > 2 else 1
    # lane fam2-linear: the one-vs-rest problems side by side (SGD_IDN_OVR_PAR); lane w698: an averaged or
    # early-stopped fit runs its problems one after another on the three-launch arm (`_SgdMbEpochs`), the words the
    # side-by-side driver gives per problem (its statements are the sequential driver's), so the columns agree
    var asks = _sgd_asks(ip)
    if not asks and _sgd_mb_ovr_applies(problems, n, d, sgd_batch(Int(ip[12]), k, n)):
        _sgd_mb_ovr_grid(x, n_x, y, n_y, n, d, ip, fp, n_out, res)
        return
    # the variant of the epoch step, chosen here once a fit
    if asks:
        _sgd_mb_run[True](x, n_x, y, n_y, n, d, ip, fp, n_out, res, problems)
    else:
        _sgd_mb_run[False](x, n_x, y, n_y, n, d, ip, fp, n_out, res, problems)


def _sgd_mb_run[ASKS: Bool](x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                            n_out: Int, res: FP, problems: Int) raises:
    """`_sgd_mb_grid`'s problems one after another, `ASKS` as `_SgdMbEpochs`."""
    var ctx = linear_ctx()
    var tail = List[Float32]()  # (lane w1090c) a block in a slot: its start words, read by the step through `yh`
    var yh = _sgd_block_host(y, n_y, n, ip, tail)
    var step = _SgdMbEpochs[ASKS](x, n_x, y, n_y, n, d, ip, fp, n_out, yh)
    var check = sgd_loop_check_every(step.epoch_launches(), step.max_iter, step.need_obj)
    var registers = LoopRegisters(ctx)
    var max_epochs = 0
    var status = 0
    # fit_loop_ (lane alm-linear): the clock starts before the first problem's
    # first epoch and stops after the result readback's wait that follows the
    # last problem's loop (no synchronization added; nothing inside a loop)
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    ctx.synchronize()
    var loop_start = fit_loop_start()
    for c in range(problems):  # driver-loop: over the one-vs-rest problems, one device loop each
        step.begin_problem(c)
        var timers = LoopTimers("sgd.mb")
        var outcome = bounded_device_loop(ctx, step, registers, 1, step.max_iter, check, timers)
        timers.report()
        var failed = outcome.converged and registers.failure() != 0
        var epochs = step.end_problem(outcome, failed)
        if failed:
            status = -1
        elif epochs > max_epochs:
            max_epochs = epochs
    ctx.enqueue_copy(dst_ptr=res, src_buf=step.dres)
    ctx.synchronize()
    var loop = fit_loop_stop(loop_start, max_epochs)
    res.unsafe_store(problems * d + problems, i2f(max_epochs))
    res.unsafe_store(problems * d + problems + 1, i2f(status))
    sgd_loop_store(res, problems, d, loop)
    _ = registers^
    _ = step^
    _ = len(tail)  # read through `yh` until the step is done



# ------------------------------------------------ per-sample SGD on the grid (lane/neural-pass139)
# x_linear/sgd.mojo `sgd_one` (their plain SGD: one sample after the next, the
# order is the algorithm) with each sample spread over a block (GPU-only
# rule: the one-thread team form took 630 s for a million istella rows on an
# L40S, so the device binding ran it on the host). One block a one-vs-rest
# problem (grid_dim = P); per sample, in order:
#   A. one task a MB_DBLK-column block of the predictor (`mb_block_dot`, its
#      loads all in flight before its chain) and, when `tol` reads the
#      objective, one a block of the penalty norms (`sgd_reg_block`);
#      the partials to device words, then a device-ordering barrier;
#   B. EVERY thread folds the blocks ascending from zero (`mb_dot`'s words)
#      and runs sgd_one's scalar statements (the rate, the loss, the PA step
#      from the |x_i|^2 of `mb_rowsq`, the clip, the class and sample
#      weights, the decay factor, the intercept and the cumulative L1 u) in
#      registers: the same words in every thread, so no barrier is needed
#      before C and the control flow is uniform;
#   C. thread j applies sgd_one's per-weight statements to v_j (the fold
#      `ws_mul(v_j, hi, lo)` when wscale fell below 1e-9, the step
#      `fmad(update / wscale, x_ij, v_j)`, Tsuruoka's clip `ws_clip` with
#      q_j), then a barrier.
# The weights are their WeightVector's v with wscale = (hi, lo) a float-float
# in the scalar state (x_linear/sgd.mojo `ws_decay`); w = wscale * v leaves
# the device only at the finite check and the result.
# A launch runs SGD_PS_CHUNK samples of the epoch; the epoch is ONE witness-
# guarded unit (x_linear/witness.mojo): w, q, the scalar state (wscale
# included) and t are
# restored from their epoch-start copies and the epoch replays on a rerun.
# The epoch order (`sgd_perm_kernel`), the finite check, the stopping and
# the adaptive rate are the device's (x_linear/sgd_end.mojo, sgd_one's
# statements); the host reads the live problem count once an epoch.
# The per-sample launch budget: 2048 samples per ordered launch.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C19_SGD_CHUNK (unmeasured opt-in arms 32/128; non-owner site) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 96b9d412f1.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C19_SGD_CHUNK.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
comptime SGD_PS_CHUNK = 2048
# the per-problem scalar state ps[SGD_PS_ST c ..]: intercept, u, objective,
# the one-class intercept's low word, wscale hi, wscale lo
comptime SGD_PS_ST = 6


def _sgd_ps_kernel_body[AVG: Bool = False](
    x: FP, lab: FP, swp: FP, idx: IP, w: FP, q: FP, sqp: FP, part: FP,
    ps: FP, pt: IP, act: IP, pf: FP, ci: IP, cf: FP, start: Int32, cnt: Int32,
    avg: FP, avg_b: FP, avg_a: Int32,
):
    """ci: n, d, loss, penalty, lr, fit_intercept, need_obj, one_class, has_sw,
    has_cw, k, has_sq; cf: alpha, l1_ratio (the penalty's), eta0, power_t,
    eps, optimal_init, decay_factor; per problem c: pf[3c..] eta, wpos, wneg;
    ps[SGD_PS_ST c..] intercept, u, objective, intercept lo (one-class), wscale hi, lo; pt[c] t; act[c] 1 while it trains.
    `AVG` (lane w698, compile time): after each sample's step (from t = avg_a on, `sgd_avg_span`) thread j moves
    problem c's running average avg[c d + j] by `sgd_avg_into` toward its weight wscale v_j, and every thread its
    intercept average (registers, stored at avg_b[c] by thread 0 at the launch's end): the host's `sgd_one` AVG
    statements. The default instantiation reads none of avg, avg_b, avg_a."""
    var c = Int(block_idx.x)
    if ldi(act, c) == 0:
        return
    var nn = ldi(ci, 0)
    var d = ldi(ci, 1)
    var loss = ldi(ci, 2)
    var penalty = ldi(ci, 3)
    var lr = ldi(ci, 4)
    var fi = ldi(ci, 5) != 0
    var need_obj = ldi(ci, 6) != 0
    var one_class = ldi(ci, 7) != 0
    var has_sw = ldi(ci, 8) != 0
    var has_cw = ldi(ci, 9) != 0
    var k = ldi(ci, 10)
    var alpha = ld(cf, 0)
    var l1_ratio = ld(cf, 1)
    var eta0 = ld(cf, 2)
    var power_t = ld(cf, 3)
    var eps = ld(cf, 4)
    var optimal_init = ld(cf, 5)
    var decay_factor = ld(cf, 6)
    var pa_rate = lr == LR_PA1 or lr == LR_PA2
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var nb = (d + MB_DBLK - 1) // MB_DBLK
    var need_reg = need_obj and penalty != P_NONE and not pa_rate
    var ntask = 2 * nb if need_reg else nb
    var woff = c * d
    var poff = c * 3 * nb
    var do_decay = penalty == P_L2 or penalty == P_EN
    var do_l1 = penalty == P_L1 or penalty == P_EN
    var intercept = ld(ps, SGD_PS_ST * c)
    var u = ld(ps, SGD_PS_ST * c + 1)
    var objective = Float32(0) if Int(start) == 0 else ld(ps, SGD_PS_ST * c + 2)
    var il = ld(ps, SGD_PS_ST * c + 3)
    var whi = ld(ps, SGD_PS_ST * c + 4)
    var wlo = ld(ps, SGD_PS_ST * c + 5)
    var t = ldi(pt, c)
    var eta = ld(pf, 3 * c)
    var wpos = ld(pf, 3 * c + 1)
    var wneg = ld(pf, 3 * c + 2)
    var aib = Float32(0)  # AVG: problem c's intercept average, in registers for the launch
    comptime if AVG:
        aib = ld(avg_b, c)
    for r in range(Int(start), Int(start) + Int(cnt)):
        var i = ldi(idx, c * nn + r)
        # A: the blocks
        for qq in range(tid, ntask, nt):
            if qq < nb:
                st(part, poff + qq, mb_block_dot(x, i, d, w, woff, qq))
            else:
                var rb = sgd_reg_block(w, woff, d, qq - nb)
                st(part, poff + qq, rb[0])
                st(part, poff + nb + qq, rb[1])
        team_barrier()
        # B: sgd_one's scalar statements, in every thread
        var dot = Float32(0)
        for b in range(nb):
            dot = fa(dot, ld(part, poff + b))
        var y = _sgd_target(k, c, ld(lab, i))
        var dotw = ws_mul(dot, whi, wlo)
        var p = fa(fa(dotw, il), intercept) if one_class else fa(dotw, intercept)
        if lr == LR_OPTIMAL:
            eta = fd(Float32(1), fm(alpha, fs(fa(optimal_init, i2f(t)), Float32(1))))
        elif lr == LR_INVSCALING:
            eta = fd(eta0, identical_pow(i2f(t), power_t))
        var oc = one_class and loss == L_HINGE
        var och = oc_hinge(dotw, intercept, il)
        var cur = och[0] if oc else sgd_loss(loss, y, p, eps)
        if need_obj:
            objective = fa(objective, cur)
            if not pa_rate:
                if penalty != P_NONE:
                    var n2 = Float32(0)
                    var n1 = Float32(0)
                    for b in range(nb):
                        n2 = fa(n2, ld(part, poff + nb + b))
                        n1 = fa(n1, ld(part, poff + 2 * nb + b))
                    n2 = fm(fm(whi, whi), n2)
                    n1 = fm(whi, n1)
                    var reg = fa(fm(fm(fs(Float32(1), l1_ratio), Float32(0.5)), n2), fm(l1_ratio, n1))
                    objective = fa(objective, fm(alpha, reg))
                if one_class:
                    objective = fa(objective, fm(intercept, alpha))
        var skip = False
        var update = Float32(0)
        if pa_rate:
            var sq = ld(sqp, i)
            if lr == LR_PA1:
                if sq == 0:
                    skip = True
                else:
                    update = fmin(eta0, fd(cur, sq))
            else:
                update = fd(cur, fa(sq, fd(Float32(0.5), eta0)))
            if not skip:
                if loss == L_HINGE:
                    update = fm(update, y)
                elif fs(y, p) < 0:
                    update = -update
        else:
            var dl = och[1] if oc else sgd_dloss(loss, y, p, eps)
            if dl < Float32(-1e12):
                dl = Float32(-1e12)
            elif dl > Float32(1e12):
                dl = Float32(1e12)
            update = fm(-eta, dl)
        if not skip:
            if has_cw or has_sw:
                var cwv = Float32(1)
                if has_cw:
                    cwv = wpos if y > 0 else wneg
                var swi = ld(swp, i) if has_sw else Float32(1)
                update = fm(update, fm(cwv, swi))
            # their w.scale on wscale, the fold into v below 1e-9 (C)
            var fold = False
            var fhi = Float32(1)
            var flo = Float32(0)
            if do_decay:
                var ws = ws_decay(whi, wlo, fm(decay_factor, eta))
                whi = ws[0]
                wlo = ws[1]
                if whi < WS_RESET:
                    fold = True
                    fhi = whi
                    flo = wlo
                    whi = Float32(1)
                    wlo = Float32(0)
            var cu = Float32(0)
            if update != 0:
                cu = ws_div(update, whi, wlo)
            if fi:
                var iu = update
                if one_class:
                    iu = fs(iu, fm(eta, alpha))
                if iu != 0:
                    if one_class:
                        var ia = ff_add(intercept, il, iu)
                        intercept = ia[0]
                        il = ia[1]
                    else:
                        intercept = fa(intercept, iu)
            if do_l1:
                u = fa(u, fm(fm(l1_ratio, eta), alpha))
            # AVG (lane w698): sample t's averaging weight, the same in every thread (uniform scalars)
            var amf = Float32(0)
            var awf = Float32(1)
            comptime if AVG:
                var span = sgd_avg_span(t, 1, Int(avg_a))
                amf = i2f(span[0])
                awf = i2f(max(span[1], 1))
                if span[0] > 0:
                    aib = sgd_avg_into(aib, fa(intercept, il) if one_class else intercept, amf, awf)
            # C: the weights, thread j
            var ixd = i * d
            for j in range(tid, d, nt):
                var wj = ld(w, woff + j)
                if fold:
                    wj = ws_mul(wj, fhi, flo)
                if update != 0:
                    wj = fmad(cu, ld(x, ixd + j), wj)
                comptime if AVG:
                    # before the L1 truncation (the host's `sgd_one` order, scikit-learn's `_plain_sgd`)
                    if amf > 0:
                        st(avg, woff + j, sgd_avg_into(ld(avg, woff + j), ws_mul(wj, whi, wlo), amf, awf))
                if do_l1:
                    var rq = ws_clip(wj, u, ld(q, woff + j), whi)
                    st(q, woff + j, rq[1])
                    wj = rq[0]
                st(w, woff + j, wj)
            t += 1
        team_barrier()
    if tid == 0:
        st(ps, SGD_PS_ST * c, intercept)
        st(ps, SGD_PS_ST * c + 1, u)
        st(ps, SGD_PS_ST * c + 2, objective)
        st(ps, SGD_PS_ST * c + 3, il)
        st(ps, SGD_PS_ST * c + 4, whi)
        st(ps, SGD_PS_ST * c + 5, wlo)
        sti(pt, c, t)
        comptime if AVG:
            st(avg_b, c, aib)


# lane/apple-fast-gap-clus3 (2026-10-03): SGD_FAST_PS_SIMD, FAST + Apple default
# for d <= SPS_MAX_D = SPS_W * SPS_MAXC, the register bound. M3 A/Bs (n=1):
# sgd-ocsvm taxi (d 11) 58,334 -> 42,252 ms (-27.6%), fraction_flagged .05557
# identical (clus3-sgdoc-simd-taxi); sgd-ocsvm istella (d 220) 75,506 ->
# 106,443 ms (+41%, clus3-sgdoc-simd-istella), hence the old small-d gate. Cause: the per-sample fit above runs a
# whole block per problem and, per SAMPLE, writes the MB_DBLK block partials
# to device memory, crosses a device-memory `team_barrier`, re-reads them and
# reloads/stores every weight from device memory: ~3.7 us a sample on the M3,
# 75 s for SGDOneClassSVM's 20 epochs of a million Istella rows (0.8.34's
# warp form, since deleted, was ~1.8x scikit-learn). Here a problem is ONE
# simdgroup (SPS_W threads): lane l keeps weights l, l + 32, ... (and their
# q) in registers for the whole launch, the predictor and the penalty norms
# are a butterfly over the simdgroup with lane 0's word broadcast (uniform
# scalars in every lane, no barrier: a lane only touches its own columns),
# and the weights go back to device memory once a launch. d <= SPS_W *
# SPS_MAXC, else the block form. FAST: the predictor's fold order changes.
# SGDOC_FAST_TAIL: FAST+Apple DEFAULT (the `_OFF` rollback was deleted 2026-11-15).
# SGDOneClassSVM at
# learning_rate='optimal', tol=None on centered data: main's per-sample
# kernels over the LAST SGDOC_TAIL_K steps of the real schedule from w = 0,
# intercept = 1 (the 1/t schedule makes the final state a stationary chain's
# draw; derivation and gate in x_linear/sgdoc_tail.mojo). Non-centered data
# keeps the full run bit for bit. M3, source 97ea50da3, one run per arm:
# taxi 42142.4 -> 153.7 ms, istella 75533.9 -> 407.0 ms (w2-sgdoc-tail-*);
# w2-sgdoc-q PASS (flag fraction, objective, |w|, score spread, Jaccard vs
# main's own seed spread). Still main's serial per-sample chain, 300x
# shorter: a parallel SGD one-class algorithm remains owed.
# TOMBSTONE: MOJOLEARN_SGDOC_FAST_TAIL_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at 43214c2e1e.
# Restore: git apply experiments/removed/MOJOLEARN_SGDOC_FAST_TAIL_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_SGDOC_FAST_TAIL` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime SGDOC_FAST_TAIL = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_SGDOC_FAST_TAIL
# TOMBSTONE: MOJOLEARN_SGDOC_FAST_TAIL_LONG (unmeasured Apple FAST opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at ea2d15591a.
# Restore: git apply experiments/removed/MOJOLEARN_SGDOC_FAST_TAIL_LONG.patch; record in docs/TOMBSTONES.md.
comptime SGDOC_TAIL_K = 65536
# The tail must exceed the (S, R) chain's mixing time, which grows with d
# (x_linear/sgdoc_tail.mojo: tens of steps at d ~ 10, up to thousands at
# d ~ 200, i.e. at most ~20 steps per feature). A fixed K was only checked at
# those two widths, so the tail is max(SGDOC_TAIL_K, SGDOC_TAIL_K_PER_D * d):
# a >= 10x margin over that per-feature mixing at every d. At d <= 256 this is
# SGDOC_TAIL_K exactly (no change); wider fits get a proportionally longer
# tail (FAST only; longer tail = closer to main's full run, never worse).
comptime SGDOC_TAIL_K_PER_D = 256


def sgdoc_tail_k(d: Int) -> Int:
    return max(SGDOC_TAIL_K, SGDOC_TAIL_K_PER_D * d)


# TOMBSTONE: MOJOLEARN_SGD_FAST_PS_SIMD_OFF (old path beside the EXP:236 KEPT FAST + Apple default) deleted 2026-12-03 by
# lane/purge-classical; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SGD_FAST_PS_SIMD_OFF.purge-classical.patch; record in docs/TOMBSTONES.md.
comptime SGD_FAST_PS_SIMD = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
comptime SPS_W = 32
comptime SPS_MAXC = 8
#: Kernel limit (register footprint): each of the SPS_W lanes holds SPS_MAXC
#: weights and their q in registers, so d <= SPS_W * SPS_MAXC.
comptime SPS_MAX_D = SPS_W * SPS_MAXC
# TOMBSTONE: MOJOLEARN_LEGACY_NARROW_SGD_PS_SIMD (unmeasured old benchmark-tuned d <= 32 gate, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 51a85b3df6.
# Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_SGD_PS_SIMD.patch; record in docs/TOMBSTONES.md.


@always_inline
def _sps_sum(v: Float32) -> Float32:
    var a = v
    comptime for k in range(5):
        a = fa(a, shuffle_xor(a, UInt32(16 >> k)))
    return shuffle_idx(a, UInt32(0))


def _sgd_ps_simd_body(
    x: FP, lab: FP, swp: FP, idx: IP, w: FP, q: FP, sqp: FP, part: FP,
    ps: FP, pt: IP, act: IP, pf: FP, ci: IP, cf: FP, start: Int32, cnt: Int32,
):
    """ci: n, d, loss, penalty, lr, fit_intercept, need_obj, one_class, has_sw,
    has_cw, k, has_sq; cf: alpha, l1_ratio (the penalty's), eta0, power_t,
    eps, optimal_init, decay_factor; per problem c: pf[3c..] eta, wpos, wneg;
    ps[SGD_PS_ST c..] intercept, u, objective, intercept lo (one-class), wscale hi, lo; pt[c] t; act[c] 1 while it trains."""
    var c = Int(block_idx.x)
    if ldi(act, c) == 0:
        return
    var nn = ldi(ci, 0)
    var d = ldi(ci, 1)
    var loss = ldi(ci, 2)
    var penalty = ldi(ci, 3)
    var lr = ldi(ci, 4)
    var fi = ldi(ci, 5) != 0
    var need_obj = ldi(ci, 6) != 0
    var one_class = ldi(ci, 7) != 0
    var has_sw = ldi(ci, 8) != 0
    var has_cw = ldi(ci, 9) != 0
    var k = ldi(ci, 10)
    var alpha = ld(cf, 0)
    var l1_ratio = ld(cf, 1)
    var eta0 = ld(cf, 2)
    var power_t = ld(cf, 3)
    var eps = ld(cf, 4)
    var optimal_init = ld(cf, 5)
    var decay_factor = ld(cf, 6)
    var pa_rate = lr == LR_PA1 or lr == LR_PA2
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var nb = (d + MB_DBLK - 1) // MB_DBLK
    var need_reg = need_obj and penalty != P_NONE and not pa_rate
    var ntask = 2 * nb if need_reg else nb
    var woff = c * d
    var poff = c * 3 * nb
    var do_decay = penalty == P_L2 or penalty == P_EN
    var do_l1 = penalty == P_L1 or penalty == P_EN
    var intercept = ld(ps, SGD_PS_ST * c)
    var u = ld(ps, SGD_PS_ST * c + 1)
    var objective = Float32(0) if Int(start) == 0 else ld(ps, SGD_PS_ST * c + 2)
    var il = ld(ps, SGD_PS_ST * c + 3)
    var whi = ld(ps, SGD_PS_ST * c + 4)
    var wlo = ld(ps, SGD_PS_ST * c + 5)
    var t = ldi(pt, c)
    var eta = ld(pf, 3 * c)
    var wpos = ld(pf, 3 * c + 1)
    var wneg = ld(pf, 3 * c + 2)
    var wv = SIMD[DType.float32, SPS_MAXC](0)
    var qv = SIMD[DType.float32, SPS_MAXC](0)
    comptime for uu in range(SPS_MAXC):
        var j = tid + uu * SPS_W
        if j < d:
            wv[uu] = ld(w, woff + j)
            if do_l1:
                qv[uu] = ld(q, woff + j)
    for r in range(Int(start), Int(start) + Int(cnt)):
        var i = ldi(idx, c * nn + r)
        # A: lane l's columns l, l + 32, ... from the registers, the row's
        # loads coalesced; the simdgroup's butterfly, lane 0's word broadcast
        var ixd = i * d
        var accd = Float32(0)
        comptime for ua in range(SPS_MAXC):
            var j = tid + ua * SPS_W
            if j < d:
                accd = fmad(ld(x, ixd + j), wv[ua], accd)
        var dot = _sps_sum(accd)
        var y = _sgd_target(k, c, ld(lab, i))
        var dotw = ws_mul(dot, whi, wlo)
        var p = fa(fa(dotw, il), intercept) if one_class else fa(dotw, intercept)
        if lr == LR_OPTIMAL:
            eta = fd(Float32(1), fm(alpha, fs(fa(optimal_init, i2f(t)), Float32(1))))
        elif lr == LR_INVSCALING:
            eta = fd(eta0, identical_pow(i2f(t), power_t))
        var oc = one_class and loss == L_HINGE
        var och = oc_hinge(dotw, intercept, il)
        var cur = och[0] if oc else sgd_loss(loss, y, p, eps)
        if need_obj:
            objective = fa(objective, cur)
            if not pa_rate:
                if penalty != P_NONE:
                    var a2 = Float32(0)
                    var a1 = Float32(0)
                    comptime for ub in range(SPS_MAXC):
                        if tid + ub * SPS_W < d:
                            a2 = fmad(wv[ub], wv[ub], a2)
                            a1 = fa(a1, fabs(wv[ub]))
                    var n2 = _sps_sum(a2)
                    var n1 = _sps_sum(a1)
                    n2 = fm(fm(whi, whi), n2)
                    n1 = fm(whi, n1)
                    var reg = fa(fm(fm(fs(Float32(1), l1_ratio), Float32(0.5)), n2), fm(l1_ratio, n1))
                    objective = fa(objective, fm(alpha, reg))
                if one_class:
                    objective = fa(objective, fm(intercept, alpha))
        var skip = False
        var update = Float32(0)
        if pa_rate:
            var sq = ld(sqp, i)
            if lr == LR_PA1:
                if sq == 0:
                    skip = True
                else:
                    update = fmin(eta0, fd(cur, sq))
            else:
                update = fd(cur, fa(sq, fd(Float32(0.5), eta0)))
            if not skip:
                if loss == L_HINGE:
                    update = fm(update, y)
                elif fs(y, p) < 0:
                    update = -update
        else:
            var dl = och[1] if oc else sgd_dloss(loss, y, p, eps)
            if dl < Float32(-1e12):
                dl = Float32(-1e12)
            elif dl > Float32(1e12):
                dl = Float32(1e12)
            update = fm(-eta, dl)
        if not skip:
            if has_cw or has_sw:
                var cwv = Float32(1)
                if has_cw:
                    cwv = wpos if y > 0 else wneg
                var swi = ld(swp, i) if has_sw else Float32(1)
                update = fm(update, fm(cwv, swi))
            # their w.scale on wscale, the fold into v below 1e-9 (C)
            var fold = False
            var fhi = Float32(1)
            var flo = Float32(0)
            if do_decay:
                var ws = ws_decay(whi, wlo, fm(decay_factor, eta))
                whi = ws[0]
                wlo = ws[1]
                if whi < WS_RESET:
                    fold = True
                    fhi = whi
                    flo = wlo
                    whi = Float32(1)
                    wlo = Float32(0)
            var cu = Float32(0)
            if update != 0:
                cu = ws_div(update, whi, wlo)
            if fi:
                var iu = update
                if one_class:
                    iu = fs(iu, fm(eta, alpha))
                if iu != 0:
                    if one_class:
                        var ia = ff_add(intercept, il, iu)
                        intercept = ia[0]
                        il = ia[1]
                    else:
                        intercept = fa(intercept, iu)
            if do_l1:
                u = fa(u, fm(fm(l1_ratio, eta), alpha))
            # C: the weights, thread j
            comptime for uu in range(SPS_MAXC):
                var j = tid + uu * SPS_W
                if j < d:
                    var wj = wv[uu]
                    if fold:
                        wj = ws_mul(wj, fhi, flo)
                    if update != 0:
                        wj = fmad(cu, ld(x, ixd + j), wj)
                    if do_l1:
                        var rq = ws_clip(wj, u, qv[uu], whi)
                        qv[uu] = rq[1]
                        wj = rq[0]
                    wv[uu] = wj
            t += 1
    comptime for uu in range(SPS_MAXC):
        var j = tid + uu * SPS_W
        if j < d:
            st(w, woff + j, wv[uu])
            if do_l1:
                st(q, woff + j, qv[uu])
    if tid == 0:
        st(ps, SGD_PS_ST * c, intercept)
        st(ps, SGD_PS_ST * c + 1, u)
        st(ps, SGD_PS_ST * c + 2, objective)
        st(ps, SGD_PS_ST * c + 3, il)
        st(ps, SGD_PS_ST * c + 4, whi)
        st(ps, SGD_PS_ST * c + 5, wlo)
        sti(pt, c, t)


# lane/idn-sgd-multiblock (2026-10-04): SGD_IDN_PS_WARP, IDENTICAL on NVIDIA
# and AMD for d <= SPS_W * MB_DBLK.
# The block form above pays, per SAMPLE, the partials' stores, two device-
# ordering barriers and a device load and store of every weight. Here a
# problem is ONE warp of SPS_W lanes: lane l keeps the weights (and q) of
# column block l (MB_DBLK columns) in registers for the whole launch and
# runs that block's chain (`mb_block_dot`'s, `sgd_reg_block`'s); every lane
# then folds the blocks' partials ascending from zero, each read from its
# lane (`shuffle_idx`), so the scalars are uniform without a barrier, and
# updates its own block's weights. The same chains folded in the same order
# as the block form and the host's `sgd_one`: no bit moves.
# TOMBSTONE: MOJOLEARN_SGD_IDN_PS_WARP_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 29555cd114.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_IDN_PS_WARP_OFF.patch; record in docs/TOMBSTONES.md.
comptime SGD_IDN_PS_WARP = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and not TARGET_HAS_APPLE_GPU
)


@always_inline
def _spw_fold(v: Float32, nb: Int) -> Float32:
    """fa-fold of lanes 0 .. nb - 1's words, ascending from zero."""
    var acc = Float32(0)
    for b in range(nb):
        acc = fa(acc, shuffle_idx(v, UInt32(b)))
    return acc


# lane/sp-online-linear (2026-11-20) SGD_FAST_PS_PRELOAD: at the start of
# sample r every lane loaded sample r + 1's MB_DBLK columns (`_spw_row`), its
# label, PA norm and sample weight into registers, and the order word of
# r + 2, and computed r from the registers filled one sample earlier.
# A/B nvc-ab-20261124T115722Z-d8f8b2 (NVIDIA L40S, wheel 4519097d380a, job
# nvc1-0003), 16 cells, median 1.01: istella (220 features) fits 0.87..0.92
# (pa-clf 113672 -> 99467 ms, pa-reg 112634 -> 97625), taxi (11 features)
# fits 1.10..1.15 SLOWER (perceptron 59490 -> 68189 ms, sgd-ocsvm 61088 ->
# 70359), infers 1.00..1.02. WHY (lane ab-outcome-3, o3-trees): the gain is
# the row's load latency, which this body exposes once a sample at the `x`
# loads of the A step (the order word `ldi(idx, obase + r)` is read in
# order, so it is a cache hit and its preload saved nothing). An istella row
# is 880 bytes, 7 lines of a large X: a miss to device memory every sample,
# hidden by the preload. A taxi row is 44 bytes, one line: little latency to
# hide. The cost is fixed per sample and does not shrink with d: the double
# buffer is two SIMD[float32, MB_DBLK = 32] row registers per lane (x_linear/
# sgd.mojo:666) held live through the whole sample beside wv and qv (128 row
# and weight words a lane instead of 64), zero-filled and copied (`xv = nxv`)
# 32 words wide every sample even when one lane uses 11 of its 32 slots
# (taxi: nb = 1). That cost is the mechanism itself, so no single form of
# the register preload keeps the wide gain without the narrow loss; a rule
# by width is not allowed (Andrew, 2026-11-24): the arm is deleted. A form
# that holds no registers (a cache prefetch of r + 1's row) is the open idea.
# TOMBSTONE: MOJOLEARN_SGD_FAST_PS_PRELOAD (SPLIT -> inherent, deleted: NV L40S 16 cells, median 1.01; istella fits 0.87..0.92, taxi fits 1.10..1.15 slower) deleted 2026-11-24 by lane/ab-outcome-3 (o3-trees); code recoverable at 2a10031298.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SGD_FAST_PS_PRELOAD.ab-outcome-3.patch


def _sgd_ps_warp_body(
    x: FP, lab: FP, swp: FP, idx: IP, w: FP, q: FP, sqp: FP, part: FP,
    ps: FP, pt: IP, act: IP, pf: FP, ci: IP, cf: FP, start: Int32, cnt: Int32,
):
    """ci: n, d, loss, penalty, lr, fit_intercept, need_obj, one_class, has_sw,
    has_cw, k, has_sq; cf: alpha, l1_ratio (the penalty's), eta0, power_t,
    eps, optimal_init, decay_factor; per problem c: pf[3c..] eta, wpos, wneg;
    ps[SGD_PS_ST c..] intercept, u, objective, intercept lo (one-class), wscale hi, lo; pt[c] t; act[c] 1 while it trains."""
    var c = Int(block_idx.x)
    if ldi(act, c) == 0:
        return
    var nn = ldi(ci, 0)
    var d = ldi(ci, 1)
    var loss = ldi(ci, 2)
    var penalty = ldi(ci, 3)
    var lr = ldi(ci, 4)
    var fi = ldi(ci, 5) != 0
    var need_obj = ldi(ci, 6) != 0
    var one_class = ldi(ci, 7) != 0
    var has_sw = ldi(ci, 8) != 0
    var has_cw = ldi(ci, 9) != 0
    var k = ldi(ci, 10)
    var alpha = ld(cf, 0)
    var l1_ratio = ld(cf, 1)
    var eta0 = ld(cf, 2)
    var power_t = ld(cf, 3)
    var eps = ld(cf, 4)
    var optimal_init = ld(cf, 5)
    var decay_factor = ld(cf, 6)
    var pa_rate = lr == LR_PA1 or lr == LR_PA2
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var nb = (d + MB_DBLK - 1) // MB_DBLK
    var need_reg = need_obj and penalty != P_NONE and not pa_rate
    var ntask = 2 * nb if need_reg else nb
    var woff = c * d
    var j0 = tid * MB_DBLK
    var poff = c * 3 * nb
    var do_decay = penalty == P_L2 or penalty == P_EN
    var do_l1 = penalty == P_L1 or penalty == P_EN
    var intercept = ld(ps, SGD_PS_ST * c)
    var u = ld(ps, SGD_PS_ST * c + 1)
    var objective = Float32(0) if Int(start) == 0 else ld(ps, SGD_PS_ST * c + 2)
    var il = ld(ps, SGD_PS_ST * c + 3)
    var whi = ld(ps, SGD_PS_ST * c + 4)
    var wlo = ld(ps, SGD_PS_ST * c + 5)
    var t = ldi(pt, c)
    var eta = ld(pf, 3 * c)
    var wpos = ld(pf, 3 * c + 1)
    var wneg = ld(pf, 3 * c + 2)
    var wv = SIMD[DType.float32, MB_DBLK](0)
    var qv = SIMD[DType.float32, MB_DBLK](0)
    comptime for uu in range(MB_DBLK):
        var j = j0 + uu
        if j < d:
            wv[uu] = ld(w, woff + j)
            if do_l1:
                qv[uu] = ld(q, woff + j)
    # TOMBSTONE: MOJOLEARN_SGD_FAST_PS_PRELOAD (SPLIT -> inherent, deleted: NV L40S 16 cells, median 1.01; istella fits 0.87..0.92, taxi fits 1.10..1.15 slower) deleted 2026-11-24 by lane/ab-outcome-3 (o3-trees); code recoverable at 2a10031298.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SGD_FAST_PS_PRELOAD.ab-outcome-3.patch
    var r_end = Int(start) + Int(cnt)
    var obase = c * nn
    for r in range(Int(start), r_end):
        var i = ldi(idx, obase + r)
        # A: lane l's block (`mb_block_dot`'s chain, the weights from the
        # registers); the blocks' partials folded ascending in every lane
        var ixd = i * d
        var accd = Float32(0)
        comptime for ua in range(MB_DBLK):
            var j = j0 + ua
            if j < d:
                accd = fmad(ld(x, ixd + j), wv[ua], accd)
        var dot = _spw_fold(accd, nb)
        var labv = ld(lab, i)
        var y = _sgd_target(k, c, labv)
        var dotw = ws_mul(dot, whi, wlo)
        var p = fa(fa(dotw, il), intercept) if one_class else fa(dotw, intercept)
        if lr == LR_OPTIMAL:
            eta = fd(Float32(1), fm(alpha, fs(fa(optimal_init, i2f(t)), Float32(1))))
        elif lr == LR_INVSCALING:
            eta = fd(eta0, identical_pow(i2f(t), power_t))
        var oc = one_class and loss == L_HINGE
        var och = oc_hinge(dotw, intercept, il)
        var cur = och[0] if oc else sgd_loss(loss, y, p, eps)
        if need_obj:
            objective = fa(objective, cur)
            if not pa_rate:
                if penalty != P_NONE:
                    var a2 = Float32(0)
                    var a1 = Float32(0)
                    comptime for ub in range(MB_DBLK):
                        if j0 + ub < d:
                            a2 = fmad(wv[ub], wv[ub], a2)
                            a1 = fa(a1, fabs(wv[ub]))
                    var n2 = _spw_fold(a2, nb)
                    var n1 = _spw_fold(a1, nb)
                    n2 = fm(fm(whi, whi), n2)
                    n1 = fm(whi, n1)
                    var reg = fa(fm(fm(fs(Float32(1), l1_ratio), Float32(0.5)), n2), fm(l1_ratio, n1))
                    objective = fa(objective, fm(alpha, reg))
                if one_class:
                    objective = fa(objective, fm(intercept, alpha))
        var skip = False
        var update = Float32(0)
        if pa_rate:
            var sq = ld(sqp, i)
            if lr == LR_PA1:
                if sq == 0:
                    skip = True
                else:
                    update = fmin(eta0, fd(cur, sq))
            else:
                update = fd(cur, fa(sq, fd(Float32(0.5), eta0)))
            if not skip:
                if loss == L_HINGE:
                    update = fm(update, y)
                elif fs(y, p) < 0:
                    update = -update
        else:
            var dl = och[1] if oc else sgd_dloss(loss, y, p, eps)
            if dl < Float32(-1e12):
                dl = Float32(-1e12)
            elif dl > Float32(1e12):
                dl = Float32(1e12)
            update = fm(-eta, dl)
        if not skip:
            if has_cw or has_sw:
                var cwv = Float32(1)
                if has_cw:
                    cwv = wpos if y > 0 else wneg
                var swi = ld(swp, i) if has_sw else Float32(1)
                update = fm(update, fm(cwv, swi))
            # their w.scale on wscale, the fold into v below 1e-9 (C)
            var fold = False
            var fhi = Float32(1)
            var flo = Float32(0)
            if do_decay:
                var ws = ws_decay(whi, wlo, fm(decay_factor, eta))
                whi = ws[0]
                wlo = ws[1]
                if whi < WS_RESET:
                    fold = True
                    fhi = whi
                    flo = wlo
                    whi = Float32(1)
                    wlo = Float32(0)
            var cu = Float32(0)
            if update != 0:
                cu = ws_div(update, whi, wlo)
            if fi:
                var iu = update
                if one_class:
                    iu = fs(iu, fm(eta, alpha))
                if iu != 0:
                    if one_class:
                        var ia = ff_add(intercept, il, iu)
                        intercept = ia[0]
                        il = ia[1]
                    else:
                        intercept = fa(intercept, iu)
            if do_l1:
                u = fa(u, fm(fm(l1_ratio, eta), alpha))
            # C: the weights, thread j
            comptime for uu in range(MB_DBLK):
                var j = j0 + uu
                if j < d:
                    var wj = wv[uu]
                    if fold:
                        wj = ws_mul(wj, fhi, flo)
                    if update != 0:
                        wj = fmad(cu, ld(x, ixd + j), wj)
                    if do_l1:
                        var rq = ws_clip(wj, u, qv[uu], whi)
                        qv[uu] = rq[1]
                        wj = rq[0]
                    wv[uu] = wj
            t += 1
    comptime for uu in range(MB_DBLK):
        var j = j0 + uu
        if j < d:
            st(w, woff + j, wv[uu])
            if do_l1:
                st(q, woff + j, qv[uu])
    if tid == 0:
        st(ps, SGD_PS_ST * c, intercept)
        st(ps, SGD_PS_ST * c + 1, u)
        st(ps, SGD_PS_ST * c + 2, objective)
        st(ps, SGD_PS_ST * c + 3, il)
        st(ps, SGD_PS_ST * c + 4, whi)
        st(ps, SGD_PS_ST * c + 5, wlo)
        sti(pt, c, t)


def sgd_ps_warp_kernel(
    x: FP, lab: FP, swp: FP, idx: IP, w: FP, q: FP, sqp: FP, part: FP,
    ps: FP, pt: IP, act: IP, pf: FP, ci: IP, cf: FP, start: Int32, cnt: Int32,
    wf: IP, woff: Int32, nonce: Int32,
):
    _sgd_ps_warp_body(x, lab, swp, idx, w, q, sqp, part, ps, pt, act, pf, ci, cf, start, cnt)
    witness_end(wf, woff, nonce)


def sgd_ps_simd_kernel(
    x: FP, lab: FP, swp: FP, idx: IP, w: FP, q: FP, sqp: FP, part: FP,
    ps: FP, pt: IP, act: IP, pf: FP, ci: IP, cf: FP, start: Int32, cnt: Int32,
    wf: IP, woff: Int32, nonce: Int32,
):
    _sgd_ps_simd_body(x, lab, swp, idx, w, q, sqp, part, ps, pt, act, pf, ci, cf, start, cnt)
    witness_end(wf, woff, nonce)


def sgd_ps_kernel(
    x: FP, lab: FP, swp: FP, idx: IP, w: FP, q: FP, sqp: FP, part: FP,
    ps: FP, pt: IP, act: IP, pf: FP, ci: IP, cf: FP, start: Int32, cnt: Int32,
    wf: IP, woff: Int32, nonce: Int32,
):
    # (no average: the default instantiation reads none of the last three words)
    _sgd_ps_kernel_body[False](x, lab, swp, idx, w, q, sqp, part, ps, pt, act, pf, ci, cf, start, cnt, ps, ps, Int32(0))
    witness_end(wf, woff, nonce)


def sgd_ps_avg_kernel(
    x: FP, lab: FP, swp: FP, idx: IP, w: FP, q: FP, sqp: FP, part: FP,
    ps: FP, pt: IP, act: IP, pf: FP, ci: IP, cf: FP, start: Int32, cnt: Int32,
    wf: IP, woff: Int32, nonce: Int32, avg: FP, avg_b: FP, avg_a: Int32,
):
    """`sgd_ps_kernel` of an averaged fit (lane w698; the body's AVG variant): problem c's running averages in
    avg[c d .. c d + d) and avg_b[c], from the avg_a-th sample on."""
    _sgd_ps_kernel_body[True](x, lab, swp, idx, w, q, sqp, part, ps, pt, act, pf, ci, cf, start, cnt, avg, avg_b, avg_a)
    witness_end(wf, woff, nonce)


struct _SgdPsEpochs[ASKS: Bool](LoopStep, Movable):
    """`_sgd_ps_grid`'s fit and one epoch of every live problem as a step of
    the bounded device loop. The per-sample kernels skip a stopped problem
    (`act`, the epoch end's); the loop is done when none is live. `ASKS`
    (lane w698, chosen once per fit): the fit averages or stops early;
    False compiles neither's statements into the epoch."""
    var ctx: DeviceContext
    var wit: Witness
    var dx: DeviceBuffer[DType.float32]
    var dlab: DeviceBuffer[DType.float32]
    var dsw: DeviceBuffer[DType.float32]
    var didx: DeviceBuffer[DType.int32]
    var dw: DeviceBuffer[DType.float32]
    var dq: DeviceBuffer[DType.float32]
    var dsq: DeviceBuffer[DType.float32]
    var dpart: DeviceBuffer[DType.float32]
    var dps: DeviceBuffer[DType.float32]
    var dpt: DeviceBuffer[DType.int32]
    var dact: DeviceBuffer[DType.int32]
    var dpf: DeviceBuffer[DType.float32]
    var dci: DeviceBuffer[DType.int32]
    var dcf: DeviceBuffer[DType.float32]
    var dws: DeviceBuffer[DType.float32]
    var dqs: DeviceBuffer[DType.float32]
    var dpss: DeviceBuffer[DType.float32]
    var dpts: DeviceBuffer[DType.int32]
    var dstt: DeviceBuffer[DType.float32]
    var dlive: DeviceBuffer[DType.int32]
    var dres: DeviceBuffer[DType.float32]
    var hci: List[Int32]
    var hcf: List[Float32]
    var hps: List[Float32]
    var hpt: List[Int32]
    var hact: List[Int32]
    var hpf: List[Float32]
    var hst: List[Float32]
    var lr: Int
    var max_iter: Int
    var nic: Int
    var do_shuffle: Bool
    var seed_lo: Int32
    var seed_hi: Int32
    var n: Int
    var d: Int
    var problems: Int
    var one_class: Bool
    var tol: Float32
    var need_obj: Bool
    var chunk: Int
    var sps: Bool
    var spw: Bool
    var e0: Int
    var r0: Int
    var epoch_base: Int
    # store_history (lane w530-t11): ip[SGD_IP_HISTORY]; the epoch end's HIST variant writes every problem's block
    # of dres (x_linear/sgd_loop_words.mojo), home with the result words in their one copy
    var keep_hist: Bool
    # AVERAGED SGD AND EARLY STOPPING (lane w698, x_linear/sgd.mojo; `_SgdAvgEs`): read once per fit; a fit that asks
    # for either takes the block kernel (`sgd_ps_avg_kernel` / `sgd_ps_kernel`; the SPS forms serve neither)
    var ae: _SgdAvgEs
    var k: Int
    var has_sw: Bool
    # the rows an epoch visits: n, or the training rows (ES)
    var rows: Int
    # AVG: every problem's running averages (P x d weights, P intercepts) and their epoch-start copies (a Metal
    # witness rerun restores them)
    var davg: DeviceBuffer[DType.float32]
    var davgb: DeviceBuffer[DType.float32]
    var davs: DeviceBuffer[DType.float32]
    var davbs: DeviceBuffer[DType.float32]
    var havgb: List[Float32]
    # ES: the order words, every problem's held-out terms, the folds' scratch, the denominator
    var dord: DeviceBuffer[DType.int32]
    var dterm: DeviceBuffer[DType.float32]
    var dvsc: DeviceBuffer[DType.float32]
    var dvden: DeviceBuffer[DType.float32]

    def __init__(out self, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                 n_out: Int, yh: FP) raises:
        # (`yh`, lane w1090c: `_sgd_block_host(y, ..)`, the block's words behind the targets and the weights as host words)
        var ctx = linear_ctx()
        var k = Int(ip[0])
        var ae = _sgd_avg_es_of(ip, n, d, Int(ip[10]) != 0, k)
        var loss = Int(ip[1])
        var penalty = Int(ip[2])
        var lr = Int(ip[3])
        var fi = Int(ip[4]) != 0
        var max_iter = Int(ip[5])
        var do_shuffle = Int(ip[7]) != 0
        var has_sw = Int(ip[10]) != 0
        var has_cw = Int(ip[11]) != 0
        var alpha = fp[0]
        var l1_ratio = fp[1]
        var eta0 = fp[2]
        var power_t = fp[3]
        var eps = fp[4]
        var tol = fp[5]
        if penalty == P_L2:
            l1_ratio = Float32(0)
        elif penalty == P_L1:
            l1_ratio = Float32(1)
        var problems = k if k > 2 else 1
        var one_class = k == 1
        var pa_rate = lr == LR_PA1 or lr == LR_PA2
        var need_obj = tol > Float32(-3.0e38)
        var nb = (d + MB_DBLK - 1) // MB_DBLK
        var optimal_init = mb_optimal_init(loss, alpha, eps) if lr == LR_OPTIMAL else Float32(0)
        var decay_factor = fm(fs(Float32(1), l1_ratio), alpha)
        var chunk = SGD_PS_CHUNK
        var sps = False
        comptime if SGD_FAST_PS_SIMD:
            sps = d >= 1 and d <= SPS_MAX_D
        var spw = False
        comptime if SGD_IDN_PS_WARP:
            spw = d >= 1 and nb <= SPS_W
        if ae.avg or ae.es:
            # lane w698: the block kernel, whose body has the AVG variant and whose words the host's `sgd_one` gives
            # (the warp form gives the same words; a fit asking for neither keeps its form)
            sps = False
            spw = False
        self.dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
        self.dlab = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        self.dsw = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        self.didx = ctx.enqueue_create_buffer[DType.int32](max(problems * n, 1))
        self.dw = ctx.enqueue_create_buffer[DType.float32](max(problems * d, 1))
        self.dq = ctx.enqueue_create_buffer[DType.float32](max(problems * d, 1))
        self.dsq = ctx.enqueue_create_buffer[DType.float32](max(n, 1) if pa_rate else 1)
        self.dpart = ctx.enqueue_create_buffer[DType.float32](max(problems * 3 * nb, 1))
        self.dps = ctx.enqueue_create_buffer[DType.float32](SGD_PS_ST * problems)
        self.dpt = ctx.enqueue_create_buffer[DType.int32](problems)
        self.dact = ctx.enqueue_create_buffer[DType.int32](problems)
        self.dpf = ctx.enqueue_create_buffer[DType.float32](3 * problems)
        self.dci = ctx.enqueue_create_buffer[DType.int32](12)
        self.dcf = ctx.enqueue_create_buffer[DType.float32](7)
        self.dws = ctx.enqueue_create_buffer[DType.float32](max(problems * d, 1))
        self.dqs = ctx.enqueue_create_buffer[DType.float32](max(problems * d, 1))
        self.dpss = ctx.enqueue_create_buffer[DType.float32](SGD_PS_ST * problems)
        self.dpts = ctx.enqueue_create_buffer[DType.int32](problems)
        var launches = (n + chunk - 1) // chunk
        var wcap = launches * problems + (_xg_blocks(n) if pa_rate else 0)
        if ae.es:
            # the ES epoch end's unit: the held-out terms' blocks, then the end kernel's block a problem (lane w698)
            wcap = max(wcap, _sgd_end_blocks(ae.n_val * problems) + problems)
        var wit = Witness(ctx, max(wcap, 1))
        var hci = List[Int32](length=12, fill=Int32(0))
        hci[0] = Int32(n)
        hci[1] = Int32(d)
        hci[2] = Int32(loss)
        hci[3] = Int32(penalty)
        hci[4] = Int32(lr)
        hci[5] = Int32(1 if fi else 0)
        # (ES, lane w698: no training objective is summed, as scikit-learn's; the end kernel's need_obj is its own)
        hci[6] = Int32(1 if need_obj and not ae.es else 0)
        hci[7] = Int32(1 if one_class else 0)
        hci[8] = Int32(1 if has_sw else 0)
        hci[9] = Int32(1 if has_cw else 0)
        hci[10] = Int32(k)
        hci[11] = Int32(1 if pa_rate else 0)
        var hcf = List[Float32](length=7, fill=Float32(0))
        hcf[0] = alpha
        hcf[1] = l1_ratio
        hcf[2] = eta0
        hcf[3] = power_t
        hcf[4] = eps
        hcf[5] = optimal_init
        hcf[6] = decay_factor
        var seed = (UInt64(UInt32(ip[9])) << 32) | UInt64(UInt32(ip[8]))
        self.seed_lo = Int32(Int(UInt32(seed & UInt64(0xFFFFFFFF))))
        self.seed_hi = Int32(Int(UInt32(seed >> 32)))
        # THE WARM START (lane w520-s1): the start weights, intercepts and t
        var warm = _sgd_warm_of(ip, n, has_sw)
        var hps = List[Float32](length=SGD_PS_ST * problems, fill=Float32(0))
        var hpt = List[Int32](length=problems, fill=Int32(warm.t0))
        var hact = List[Int32](length=problems, fill=Int32(1))
        var hpf = List[Float32](length=3 * problems, fill=Float32(0))
        # the epoch end's state on the device (x_linear/sgd_end.mojo), parity 0
        # at the start: best, no-improve, eta, active, epochs, failed
        var hst = List[Float32](length=2 * problems * SGD_END_ST, fill=Float32(0))
        self.dstt = ctx.enqueue_create_buffer[DType.float32](2 * problems * SGD_END_ST)
        self.dlive = ctx.enqueue_create_buffer[DType.int32](1)
        self.dres = ctx.enqueue_create_buffer[DType.float32](max(n_out, 1))
        self.dres.enqueue_fill(Float32(0))
        for c in range(problems):  # small-loop(problems: OvR problems): per-problem launch constants and start state, a few words a class
            hps[SGD_PS_ST * c] = _sgd_warm_intercept(yh, warm, problems, d, c, one_class)
            hps[SGD_PS_ST * c + 4] = Float32(1)
            hpf[3 * c] = eta0
            hpf[3 * c + 1] = fp[6 + c] if has_cw else Float32(1)
            hpf[3 * c + 2] = fp[6 + problems + c] if has_cw else Float32(1)
            # (ES, lane w698: the best score starts at -3.0e38, their -inf)
            hst[c * SGD_END_ST] = Float32(-3.0e38) if ae.es else Float32(3.0e38)
            hst[c * SGD_END_ST + 2] = eta0
            hst[c * SGD_END_ST + 3] = bitcast[DType.float32](Int32(1))
        if n_x > 0:
            fold_x_fill(ctx, self.dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
        # SGDOC_FAST_TAIL: the first epoch e0 and its first position r0 of the
        # last SGDOC_TAIL_K steps, t of that step (0, 0 and t = 1: the full run)
        var e0 = 0
        var r0 = 0
        comptime if SGDOC_FAST_TAIL:
            if (one_class and lr == LR_OPTIMAL and penalty == P_L2 and fi and do_shuffle and not need_obj
                    and not has_sw and not warm.warm and not ae.avg and max_iter * n > sgdoc_tail_k(d)):
                if sgdoc_centered(ctx, FP(unsafe_from_address=Int(self.dx.unsafe_ptr())), n, d):
                    var s0 = max_iter * n - sgdoc_tail_k(d)
                    e0 = s0 // n
                    r0 = s0 - e0 * n
                    hpt[0] = Int32(s0 + 1)
        fold_x_fill_at(ctx, self.dlab, Int(y), 0, n)  # host words as before, or the block's slot (lane w1090c)
        if has_sw:
            fold_x_fill_at(ctx, self.dsw, Int(y), n, n)  # host words as before, or the block's slot (lane w1090c)
        comptime if SGD_IDN_DEV_FINITE:
            _sgd_finite_device(ctx, FP(unsafe_from_address=Int(self.dx.unsafe_ptr())), n_x, y, n_y)
        ctx.enqueue_copy(dst_buf=self.dci, src_ptr=hci.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dcf, src_ptr=hcf.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dps, src_ptr=hps.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dpt, src_ptr=hpt.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dact, src_ptr=hact.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dpf, src_ptr=hpf.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.dstt, src_ptr=hst.unsafe_ptr())
        if warm.warm:
            # the P x d start weights from the host target block (THE WARM START)
            ctx.enqueue_copy(dst_buf=self.dw, src_ptr=yh.unsafe_offset(warm.at))
        else:
            self.dw.enqueue_fill(Float32(0))
        self.dq.enqueue_fill(Float32(0))
        ctx.enqueue_function[sgd_iota_kernel](self.didx.unsafe_ptr(), Int32(n), Int32(problems),
                                              grid_dim=_xg_blocks(problems * n), block_dim=XG_TPB)
        if pa_rate:
            # the PA rows' norms, once a fit (X does not change between epochs)
            _sgd_rowsq_once(ctx, wit, FP(unsafe_from_address=Int(self.dx.unsafe_ptr())), n, d,
                            FP(unsafe_from_address=Int(self.dsq.unsafe_ptr())))
        # AVG (lane w698): problem c's running average weights at [c d, c d + d), its intercept at [c] (one word each
        # for a fit without), from zero or from the warm start's average words (a partial_fit continues them;
        # SGDOneClassSVM's word is its averaged offset_ o: the averaged intercept 1 - o)
        var na = max(problems * d, 1) if ae.avg else 1
        var nab = problems if ae.avg else 1
        self.davg = ctx.enqueue_create_buffer[DType.float32](na)
        self.davgb = ctx.enqueue_create_buffer[DType.float32](nab)
        self.davs = ctx.enqueue_create_buffer[DType.float32](na)
        self.davbs = ctx.enqueue_create_buffer[DType.float32](nab)
        self.havgb = List[Float32](length=nab, fill=Float32(0))
        if ae.avg:
            if ae.avg_at != 0:
                ctx.enqueue_copy(dst_buf=self.davg, src_ptr=yh.unsafe_offset(ae.avg_at))
                for c in range(problems):  # small-loop(problems: OvR problems): one start word a class, once a fit
                    var v = ld(yh, ae.avg_at + problems * d + c)
                    self.havgb[c] = fs(Float32(1), v) if one_class else v
            else:
                self.davg.enqueue_fill(Float32(0))
            ctx.enqueue_copy(dst_buf=self.davgb, src_ptr=self.havgb.unsafe_ptr())
        # ES (lane w698): the order words (n: [training | held-out]), problem c's n_val terms at [c n_val, + n_val),
        # its fold's scratch at [c vscratch(n_val), + vscratch(n_val)) (`_vfold_team` writes parts[0, 2 vchunks)), the
        # denominator (the terms' and the scratch's first problem serve its one fold, before any epoch)
        self.dord = ctx.enqueue_create_buffer[DType.int32](max(n, 1) if ae.es else 1)
        self.dterm = ctx.enqueue_create_buffer[DType.float32](max(problems * ae.n_val, 1) if ae.es else 1)
        self.dvsc = ctx.enqueue_create_buffer[DType.float32](problems * vscratch(max(ae.n_val, 1)) if ae.es else 1)
        self.dvden = ctx.enqueue_create_buffer[DType.float32](1)
        if ae.es:
            ctx.enqueue_copy(dst_buf=self.dord, src_ptr=IP(unsafe_from_address=Int(yh.unsafe_offset(ae.ord_at))))
            _sgd_val_den_once(ctx, wit, FP(unsafe_from_address=Int(self.dlab.unsafe_ptr())),
                              FP(unsafe_from_address=Int(self.dsw.unsafe_ptr())),
                              IP(unsafe_from_address=Int(self.dord.unsafe_ptr())), ae, has_sw,
                              FP(unsafe_from_address=Int(self.dterm.unsafe_ptr())),
                              FP(unsafe_from_address=Int(self.dvsc.unsafe_ptr())),
                              FP(unsafe_from_address=Int(self.dvden.unsafe_ptr())))
        self.rows = ae.n_tr if ae.es else n
        self.k = k
        self.has_sw = has_sw
        self.ae = ae.copy()
        self.wit = wit^
        self.hci = hci^
        self.hcf = hcf^
        self.hps = hps^
        self.hpt = hpt^
        self.hact = hact^
        self.hpf = hpf^
        self.hst = hst^
        self.lr = lr
        self.max_iter = max_iter
        self.nic = Int(ip[6])
        self.do_shuffle = do_shuffle
        self.n = n
        self.d = d
        self.problems = problems
        self.one_class = one_class
        self.tol = tol
        self.need_obj = need_obj
        self.chunk = chunk
        self.sps = sps
        self.spw = spw
        self.e0 = e0
        self.r0 = r0
        self.epoch_base = warm.epoch_base
        self.keep_hist = len(ip) > SGD_IP_HISTORY and Int(ip[SGD_IP_HISTORY]) != 0
        self.ctx = ctx^

    def epoch_launches(self) -> Int:
        """The launches of one epoch (the sample chunks, the order, the epoch
        end, the criterion)."""
        return (self.n + self.chunk - 1) // max(self.chunk, 1) + 4

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        """Epoch `e0 + it - 1`: every live problem's samples in order, the
        epoch end, the criterion. The stop state's parity counts from e0
        (parity 0 holds the initial words)."""
        var cx = self.ctx.copy()
        var epoch = self.e0 + it - 1
        var gate = _sgd_gate(registers)
        var n = self.n
        var d = self.d
        var problems = self.problems
        var par = (it - 1) % 2
        # the epoch as ONE guarded unit: it updates w, q, the scalar state
        # and t in place, so a cut epoch restores them and replays
        cx.enqueue_copy(dst_buf=self.dws, src_buf=self.dw)
        cx.enqueue_copy(dst_buf=self.dqs, src_buf=self.dq)
        cx.enqueue_copy(dst_buf=self.dpss, src_buf=self.dps)
        cx.enqueue_copy(dst_buf=self.dpts, src_buf=self.dpt)
        # (lane w698: `Self.ASKS` is a compile-time word; every test behind it is folded away in the default fit's epoch)
        if Self.ASKS and self.ae.avg:
            # the running averages are part of the guarded epoch too
            cx.enqueue_copy(dst_buf=self.davs, src_buf=self.davg)
            cx.enqueue_copy(dst_buf=self.davbs, src_buf=self.davgb)
        var rows = self.rows
        var tries = 0
        while True:  # driver-loop: over Metal witness reruns of one epoch (x_linear/witness.mojo), at most WITNESS_TRIES
            var nonce = self.wit.begin()
            var wo = 0
            if Self.ASKS and self.ae.es:
                # early stopping (lane w698): the training rows, in every problem's keyed epoch order, or ascending
                # (unshuffled: the first epoch writes them, every later one reads the same words)
                if self.do_shuffle or it == 1:
                    cx.enqueue_function[sgd_perm_es_kernel](
                        self.didx.unsafe_ptr(), self.dord.unsafe_ptr(), Int32(self.ae.n_tr), Int32(n), self.seed_lo,
                        self.seed_hi, Int32(self.epoch_base + epoch), Int32(0), Int32(problems),
                        Int32(1 if self.do_shuffle else 0), gate,
                        grid_dim=_sgd_end_blocks(problems * self.ae.n_tr), block_dim=SGD_END_TPB,
                    )
            elif self.do_shuffle:
                # which problems still run is the device's (dact); every
                # problem's order is written (a stopped one's is never read)
                cx.enqueue_function[sgd_perm_kernel](
                    self.didx.unsafe_ptr(), Int32(n), self.seed_lo, self.seed_hi, Int32(self.epoch_base + epoch),
                    Int32(0), Int32(problems), gate, grid_dim=_xg_blocks(problems * n), block_dim=XG_TPB,
                )
            var start = self.r0 if epoch == self.e0 else 0
            while start < rows:  # driver-loop: over the epoch's sample chunks, one launch each (the samples' order is the algorithm)
                var cnt = min(self.chunk, rows - start)
                if Self.ASKS and self.ae.avg:
                    cx.enqueue_function[sgd_ps_avg_kernel](
                        self.dx.unsafe_ptr(), self.dlab.unsafe_ptr(), self.dsw.unsafe_ptr(), self.didx.unsafe_ptr(),
                        self.dw.unsafe_ptr(), self.dq.unsafe_ptr(), self.dsq.unsafe_ptr(), self.dpart.unsafe_ptr(),
                        self.dps.unsafe_ptr(), self.dpt.unsafe_ptr(), self.dact.unsafe_ptr(), self.dpf.unsafe_ptr(),
                        self.dci.unsafe_ptr(), self.dcf.unsafe_ptr(), Int32(start), Int32(cnt),
                        self.wit.p(), Int32(wo), nonce, self.davg.unsafe_ptr(), self.davgb.unsafe_ptr(),
                        Int32(self.ae.avg_a), grid_dim=problems, block_dim=XG_TPB,
                    )
                elif self.spw:
                    cx.enqueue_function[sgd_ps_warp_kernel](
                        self.dx.unsafe_ptr(), self.dlab.unsafe_ptr(), self.dsw.unsafe_ptr(), self.didx.unsafe_ptr(),
                        self.dw.unsafe_ptr(), self.dq.unsafe_ptr(), self.dsq.unsafe_ptr(), self.dpart.unsafe_ptr(),
                        self.dps.unsafe_ptr(), self.dpt.unsafe_ptr(), self.dact.unsafe_ptr(), self.dpf.unsafe_ptr(),
                        self.dci.unsafe_ptr(), self.dcf.unsafe_ptr(), Int32(start), Int32(cnt),
                        self.wit.p(), Int32(wo), nonce, grid_dim=problems, block_dim=SPS_W,
                    )
                elif self.sps:
                    cx.enqueue_function[sgd_ps_simd_kernel](
                        self.dx.unsafe_ptr(), self.dlab.unsafe_ptr(), self.dsw.unsafe_ptr(), self.didx.unsafe_ptr(),
                        self.dw.unsafe_ptr(), self.dq.unsafe_ptr(), self.dsq.unsafe_ptr(), self.dpart.unsafe_ptr(),
                        self.dps.unsafe_ptr(), self.dpt.unsafe_ptr(), self.dact.unsafe_ptr(), self.dpf.unsafe_ptr(),
                        self.dci.unsafe_ptr(), self.dcf.unsafe_ptr(), Int32(start), Int32(cnt),
                        self.wit.p(), Int32(wo), nonce, grid_dim=problems, block_dim=SPS_W,
                    )
                else:
                    cx.enqueue_function[sgd_ps_kernel](
                        self.dx.unsafe_ptr(), self.dlab.unsafe_ptr(), self.dsw.unsafe_ptr(), self.didx.unsafe_ptr(),
                        self.dw.unsafe_ptr(), self.dq.unsafe_ptr(), self.dsq.unsafe_ptr(), self.dpart.unsafe_ptr(),
                        self.dps.unsafe_ptr(), self.dpt.unsafe_ptr(), self.dact.unsafe_ptr(), self.dpf.unsafe_ptr(),
                        self.dci.unsafe_ptr(), self.dcf.unsafe_ptr(), Int32(start), Int32(cnt),
                        self.wit.p(), Int32(wo), nonce, grid_dim=problems, block_dim=XG_TPB,
                    )
                wo += problems
                start += cnt
            if self.wit.ok(cx, wo, "SGD per-sample epoch"):
                break
            tries += 1
            if tries >= WITNESS_TRIES:
                self.wit.fail()
            cx.enqueue_copy(dst_buf=self.dw, src_buf=self.dws)
            cx.enqueue_copy(dst_buf=self.dq, src_buf=self.dqs)
            cx.enqueue_copy(dst_buf=self.dps, src_buf=self.dpss)
            cx.enqueue_copy(dst_buf=self.dpt, src_buf=self.dpts)
            if Self.ASKS and self.ae.avg:
                cx.enqueue_copy(dst_buf=self.davg, src_buf=self.davs)
                cx.enqueue_copy(dst_buf=self.davgb, src_buf=self.davbs)
        # the epoch end (a block a problem, its own guarded unit; reads
        # parity par, writes 1 - par), then the criterion over the live count
        tries = 0
        # ES (lane w698): the held-out terms' blocks run first in the unit, the end kernel's words after them
        var vb = 0
        if Self.ASKS and self.ae.es:
            vb = _sgd_end_blocks(self.ae.n_val * problems)
        while True:  # driver-loop: over Metal witness reruns of the epoch end, at most WITNESS_TRIES
            var nonce = self.wit.begin()
            self.dlive.enqueue_fill(Int32(0))
            if Self.ASKS and self.ae.es:
                self._es_end(cx, gate, nonce, par, epoch, vb)
            elif self.keep_hist:
                # store_history (lane w530-t11): the HIST variant over every problem's history block of dres
                var a_hist = Int(self.dres.unsafe_ptr()) + 4 * sgd_history_word(problems, d)
                cx.enqueue_function[sgd_ps_end_kernel[True]](
                    self.dw.unsafe_ptr(), self.dps.unsafe_ptr(), self.dact.unsafe_ptr(), self.dpf.unsafe_ptr(),
                    self.dstt.unsafe_ptr(), self.dlive.unsafe_ptr(), Int32(d), Int32(n), Int32(problems), self.tol,
                    Int32(self.nic), Int32(self.lr), Int32(1 if self.need_obj else 0), Int32(par), Int32(epoch),
                    Int32(SGD_PS_ST), gate, self.wit.p(), Int32(0), nonce,
                    FP(unsafe_from_address=a_hist), Int32(1 + self.max_iter),
                    grid_dim=problems, block_dim=SGD_END_TPB,
                )
            else:
                cx.enqueue_function[sgd_ps_end_kernel[False]](
                    self.dw.unsafe_ptr(), self.dps.unsafe_ptr(), self.dact.unsafe_ptr(), self.dpf.unsafe_ptr(),
                    self.dstt.unsafe_ptr(), self.dlive.unsafe_ptr(), Int32(d), Int32(n), Int32(problems), self.tol,
                    Int32(self.nic), Int32(self.lr), Int32(1 if self.need_obj else 0), Int32(par), Int32(epoch),
                    Int32(SGD_PS_ST), gate, self.wit.p(), Int32(0), nonce,
                    FP(unsafe_from_address=Int(self.dres.unsafe_ptr())), Int32(0),
                    grid_dim=problems, block_dim=SGD_END_TPB,
                )
            if self.wit.ok(cx, vb + problems, "SGD per-sample epoch end"):
                break
            tries += 1
            if tries >= WITNESS_TRIES:
                self.wit.fail()
        cx.enqueue_function[sgd_live_crit_kernel](  # small-launch(one word): the epoch loop's stop criterion
            gate, self.dlive.unsafe_ptr(), Int32(it), grid_dim=1, block_dim=1,
        )
        loop_lap(ctx, timers, "sgd_ps_epoch")

    def _es_end(mut self, mut cx: DeviceContext, gate: IP, nonce: Int32, par: Int, epoch: Int, vb: Int) raises:
        """Early stopping's epoch end (lane w698): every live problem's held-out terms (`sgd_ps_val_kernel`, vb
        blocks, witness words [0, vb)), then the end kernel's ES variant, a block a problem (words [vb, vb + P)),
        HIST when store_history: the host's `sgd_one` ES statements."""
        var d = self.d
        var problems = self.problems
        cx.enqueue_function[sgd_ps_val_kernel](
            self.dx.unsafe_ptr(), self.dlab.unsafe_ptr(), self.dsw.unsafe_ptr(), self.dord.unsafe_ptr(),
            self.dw.unsafe_ptr(), self.dps.unsafe_ptr(), self.dact.unsafe_ptr(), self.dterm.unsafe_ptr(),
            Int32(self.ae.n_tr), Int32(self.ae.n_val), Int32(d), Int32(problems), Int32(self.k),
            Int32(1 if self.has_sw else 0), Int32(1 if self.ae.regression else 0), Int32(SGD_PS_ST), gate,
            self.wit.p(), Int32(0), nonce, grid_dim=vb, block_dim=SGD_END_TPB,
        )
        if self.keep_hist:
            var a_hist = Int(self.dres.unsafe_ptr()) + 4 * sgd_history_word(problems, d)
            cx.enqueue_function[sgd_ps_end_es_kernel[True]](
                self.dw.unsafe_ptr(), self.dps.unsafe_ptr(), self.dact.unsafe_ptr(), self.dpf.unsafe_ptr(),
                self.dstt.unsafe_ptr(), self.dlive.unsafe_ptr(), Int32(d), Int32(self.rows), Int32(problems), self.tol,
                Int32(self.nic), Int32(self.lr), Int32(1 if self.need_obj else 0), Int32(par), Int32(epoch),
                Int32(SGD_PS_ST), gate, self.wit.p(), Int32(vb), nonce,
                FP(unsafe_from_address=a_hist), Int32(1 + self.max_iter), self.dterm.unsafe_ptr(),
                self.dvsc.unsafe_ptr(), self.dvden.unsafe_ptr(), Int32(self.ae.n_val),
                Int32(1 if self.ae.regression else 0), grid_dim=problems, block_dim=SGD_END_TPB,
            )
        else:
            cx.enqueue_function[sgd_ps_end_es_kernel[False]](
                self.dw.unsafe_ptr(), self.dps.unsafe_ptr(), self.dact.unsafe_ptr(), self.dpf.unsafe_ptr(),
                self.dstt.unsafe_ptr(), self.dlive.unsafe_ptr(), Int32(d), Int32(self.rows), Int32(problems), self.tol,
                Int32(self.nic), Int32(self.lr), Int32(1 if self.need_obj else 0), Int32(par), Int32(epoch),
                Int32(SGD_PS_ST), gate, self.wit.p(), Int32(vb), nonce,
                FP(unsafe_from_address=Int(self.dres.unsafe_ptr())), Int32(0), self.dterm.unsafe_ptr(),
                self.dvsc.unsafe_ptr(), self.dvden.unsafe_ptr(), Int32(self.ae.n_val),
                Int32(1 if self.ae.regression else 0), grid_dim=problems, block_dim=SGD_END_TPB,
            )

    def finish(mut self, outcome: LoopOutcome, res: FP) raises:
        """The result words from the stopping epoch's state: its end wrote
        parity 1 - par; no epoch past it wrote any."""
        var cx = self.ctx.copy()
        var ran = outcome.stop_iteration if outcome.converged else max(self.max_iter - self.e0, 0)
        var fin_par = 0
        if ran > 0:
            fin_par = 1 - ((ran - 1) % 2)
        cx.enqueue_function[sgd_ps_res_kernel](
            self.dw.unsafe_ptr(), self.dps.unsafe_ptr(), self.dstt.unsafe_ptr(), self.dres.unsafe_ptr(), Int32(self.d),
            Int32(self.problems), Int32(1 if self.one_class else 0), Int32(fin_par), Int32(SGD_PS_ST),
            grid_dim=_xg_blocks(self.problems * self.d + self.problems + 1), block_dim=XG_TPB,
        )
        if self.ae.avg:
            # lane w698: every problem's average block words behind the tail and the history
            var at = sgd_avg_word(self.problems, self.d, self.max_iter if self.keep_hist else 0)
            cx.enqueue_function[sgd_avg_res_kernel](
                self.davg.unsafe_ptr(), self.davgb.unsafe_ptr(), self.dres.unsafe_ptr(), Int32(at), Int32(0),
                Int32(self.problems), Int32(self.d), Int32(self.problems), Int32(1 if self.one_class else 0),
                self.dpt.unsafe_ptr(), Int32(-1), Int32(self.ae.avg_a),
                grid_dim=_sgd_end_blocks(self.problems * self.d + 2 * self.problems), block_dim=SGD_END_TPB,
            )
        cx.enqueue_copy(dst_ptr=res, src_buf=self.dres)
        cx.synchronize()


def _sgd_ps_grid(x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                 n_out: Int, res: FP) raises:
    """The per-sample fit (batch_size 0) on the device: `sgd_fit` with every
    problem's `sgd_one` as `sgd_ps_kernel` launches; the same words. The
    epochs are the bounded device loop over `_SgdPsEpochs`, whose variant
    is chosen here once a fit."""
    if _sgd_asks(ip):
        _sgd_ps_run[True](x, n_x, y, n_y, n, d, ip, fp, n_out, res)
    else:
        _sgd_ps_run[False](x, n_x, y, n_y, n, d, ip, fp, n_out, res)


def _sgd_ps_run[ASKS: Bool](x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                            n_out: Int, res: FP) raises:
    """`_sgd_ps_grid`'s loop, `ASKS` as `_SgdPsEpochs`."""
    var ctx = linear_ctx()
    var tail = List[Float32]()  # (lane w1090c) a block in a slot: its start words, read by the step through `yh`
    var yh = _sgd_block_host(y, n_y, n, ip, tail)
    var step = _SgdPsEpochs[ASKS](x, n_x, y, n_y, n, d, ip, fp, n_out, yh)
    var registers = LoopRegisters(ctx)
    var timers = LoopTimers("sgd.ps")
    # fit_loop_ (lane alm-linear): bounded_device_loop's last flag read waits
    # on the stream, so the clock stops right after it (no synchronization
    # added); the epochs are the n_iter word `finish` brings home
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    ctx.synchronize()
    var loop_start = fit_loop_start()
    var outcome = bounded_device_loop(
        ctx, step, registers, 1, step.max_iter - step.e0,
        sgd_loop_check_every(step.epoch_launches(), step.max_iter - step.e0, step.need_obj), timers,
    )
    var loop = fit_loop_stop(loop_start, 0)
    timers.report()
    step.finish(outcome, res)
    sgd_loop_store(res, step.problems, d, loop)
    _ = registers^
    _ = step^
    _ = len(tail)  # read through `yh` until the step is done


# ------------------------------------------------ GLM on the grid (lane/neural-pass89)
# The GLM Newton loop driven from the host, each pass a kernel over the whole
# grid: the rows' derivatives and loss terms (one thread a row) and the
# gradient / Hessian cells (one thread a cell chain over the rows ascending,
# in glm_fit's warp-uniform slots). The folds that define the objective run on
# one block (`t_fold_fa_staged`), the m x m step on one thread
# (`_glm_step`), and the control (the line search, the stall count) on the
# host with the same fa / fm words. Every value is glm_fit's: the same
# helpers, the same order. glm_fit ran all of it on ONE block: istella's
# 24,531 cells were ~96 million-row chains a thread (the L40S board timed
# out). The one-block fit is no longer reachable (cpu-gpu-cleanup c-linear).


# lane/gap-serial-gpu (2026-10-02): the prologue on the grid. One thread a
# FOLD_BLOCK row block: its weight-sum and y-sum partials from zero (glm_den /
# glm_start's blocks); then one thread folds the partials ascending, the same
# words as glm_fit's blocked folds. The one-thread prologue walked all n rows
# twice (removed, cpu-gpu-cleanup c-linear).
# Lane w749a (2026-12-23): `glm_ydom_kernel`, `glm_init_parts_kernel` and `glm_init_finish_kernel` moved verbatim to
# x_linear/glm_init_device.mojo (imported above), which the L-BFGS grid (x_linear/glm_lbfgs_grid.mojo) launches too;
# `_glm_fit_grid` launches them as before (GLM_INIT_TPB there is XG_TPB's number).

def glm_obj_map_kernel(x: FP, y: FP, n: Int32, d: Int32, fi: Int32, power: Float32, link: Int32, sw: Int32,
                       theta: FP, eta: FP, lt: FP, wf: IP, woff: Int32, nonce: Int32):
    """`_objective_team`'s row statements, one thread a row."""
    var i = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if i < nn:
        var dd = Int(d)
        var b = ld(theta, dd) if fi != 0 else Float32(0)
        var e = fa(row_dot(x, i, dd, theta, 0), b)
        st(eta, i, e)
        var l = Float32(0)
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C16_GLM_FUSED (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at ff5b5b6e52.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C16_GLM_FUSED.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
        l = _unit(power, Int(link), ld(y, i), e, 0)
        if sw != 0:
            l = fm(ld(y, nn + i), l)
        st(lt, i, l)
    witness_end(wf, woff, nonce)

# lane/gap-serial-gpu (2026-10-02): the objective fold's FOLD_BLOCK partials
# one thread a block over the grid (t_fold_fa_blocked ran them on one block
# of LINEAR_TPB threads: nb / 256 blocks a thread past 1M rows), then one
# thread folds them ascending: t_fold_fa_blocked's words.
# (the one-block fold was removed, cpu-gpu-cleanup c-linear).
def glm_obj_parts_kernel(lt: FP, n: Int32, nb: Int32, parts: FP, wf: IP, woff: Int32, nonce: Int32):
    var b = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if b < Int(nb):
        var lo = b * FOLD_BLOCK
        st(parts, b, fold_fa(lt, lo, 1, min(FOLD_BLOCK, Int(n) - lo)))
    witness_end(wf, woff, nonce)

def glm_obj_finish_kernel(parts: FP, nb: Int32, d: Int32, theta: FP, alpha: Float32, sc: FP, slot: Int32,
                          wf: IP, woff: Int32, nonce: Int32):
    """`glm_obj_fold_kernel`'s value from the partials: sc[slot] = f."""
    var acc = fold_parts(parts, 0, Int(nb))
    var reg = Float32(0)
    for j in range(Int(d)):
        var w = ld(theta, j)
        reg = fmad(w, w, reg)
    st(sc, Int(slot), fa(fd(acc, ld(sc, 0)), fm(fm(Float32(0.5), alpha), reg)))
    witness_end(wf, woff, nonce)

def glm_deriv_kernel(y: FP, n: Int32, power: Float32, link: Int32, sw: Int32, eta: FP, gr: FP, hr: FP, wf: IP, woff: Int32, nonce: Int32):
    var i = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if i < Int(n):
        _glm_deriv_row(y, Int(n), i, power, Int(link), eta, sw != 0, gr, hr)
    witness_end(wf, woff, nonce)

#: Apple: macOS silently aborts a command buffer that holds the GPU for
#: seconds and leaves its output partly stale. The GLM cells run in row
#: slices of at most GLM_APPLE_SLICE_MACS chain steps a launch, each waited
#: on (the same words).
comptime GLM_APPLE_SLICE_MACS = 1 << 29

def _glm_rows_slice(n: Int, slots: Int) -> Int:
    comptime if TARGET_HAS_APPLE_GPU:
        return max(64, min(n, (GLM_APPLE_SLICE_MACS // max(slots, 1)) // 64 * 64))
    return n


def _glm_blocks_slice(nb: Int, slots: Int) -> Int:
    """The row blocks a parts launch takes: all of them off Apple."""
    comptime if TARGET_HAS_APPLE_GPU:
        return max(1, min(nb, GLM_APPLE_SLICE_MACS // (max(slots, 1) * FOLD_BLOCK)))
    return nb


def glm_cell_parts_kernel(x: FP, gr: FP, hr: FP, n: Int32, d: Int32, m: Int32, nb: Int32, b0: Int32, bcnt: Int32,
                          parts: FP, wf: IP, woff: Int32, nonce: Int32):
    """lane/neural-pass97: one thread a (slot, row block): the slot's cell
    chain over the block from zero into parts[slot * nb + block]; the row
    blocks [b0, b0 + bcnt) only (the Apple slices, `_glm_blocks_slice`)."""
    var q = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var mm = Int(m)
    var nbb = Int(nb)
    # block-major: neighbouring threads are neighbouring slots over the same
    # rows, so their x words share cache lines (and a warp keeps one kind)
    var slots = _glm_slot_count(dd, mm)
    var bq = q // slots
    var sl = q - bq * slots
    var b = Int(b0) + bq
    if bq < Int(bcnt) and b < nbb:
        var c = _glm_slot_cell(sl, dd, mm)
        if c >= 0:
            var lo = b * FOLD_BLOCK
            st(parts, sl * nbb + b, _glm_cell_part(c, x, gr, hr, dd, mm, lo, min(FOLD_BLOCK, Int(n) - lo)))
    witness_end(wf, woff, nonce)

def glm_cell_combine_kernel(parts: FP, d: Int32, m: Int32, nb: Int32, g: FP, h: FP, wf: IP, woff: Int32, nonce: Int32):
    """One thread a slot: its partials folded blocks ascending."""
    var sl = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var mm = Int(m)
    if sl < _glm_slot_count(dd, mm):
        var c = _glm_slot_cell(sl, dd, mm)
        if c >= 0:
            _glm_cell_store(c, fold_parts(parts, sl * Int(nb), Int(nb)), g, h, mm)
    witness_end(wf, woff, nonce)

# cpu-gpu-cleanup c-linear (2026-10-02): `_glm_step` (x_linear/glm.mojo) as
# parallel launches, the host column's statements: the gradient cells and
# the order-free gmax (an integer max over the non-negative float bits),
# the Hessian cells, the Cholesky one launch per column (out of place, every
# row recomputing the pivot's chain), the column-form substitutions one
# launch per column, the slope in GLM_SLOPE_BLK partials. sc: [den, f, flag,
# slope, chol ok]. Replaces the one-thread `glm_step_kernel`.
@always_inline
def _gt() -> Int:
    return Int(block_idx.x) * XG_TPB + Int(thread_idx.x)


def glm_sg_kernel(g: FP, step: FP, res: FP, m: Int32, d: Int32, alpha: Float32, sc: FP, gm: IP):
    var j = _gt()
    if j < Int(m):
        var term = glm_g_item(j, g, step, res, Int(d), alpha, fd(Float32(1), ld(sc, 0)))
        _ = Atomic[Int32].max(gm, Int32(Int(bitcast[DType.uint32](term))))


def glm_flag_kernel(gm: IP, sc: FP, tol: Float32):
    if _gt() == 0:
        var gmax = bitcast[DType.float32](UInt32(Int(gm.unsafe_load(0))))
        st(sc, 2, Float32(1) if gmax <= tol else Float32(0))
        st(sc, 3, Float32(0))
        st(sc, 4, Float32(1))


def glm_sh_kernel(h: FP, m: Int32, d: Int32, alpha: Float32, sc: FP):
    var t = _gt()
    if t < Int(m) * Int(m):
        glm_h_item(t, h, Int(m), Int(d), alpha, fd(Float32(1), ld(sc, 0)))


def glm_chol_col_kernel(h: FP, l: FP, m: Int32, j: Int32, sc: FP):
    """`cholesky`'s column j (x_linear/ops.mojo), out of place into l, row
    i = j + t; row j clears sc[4] on a pivot that is not positive."""
    var mm = Int(m)
    var jj = Int(j)
    var i = jj + _gt()
    if i >= mm:
        return
    var s = ld(h, jj * mm + jj)
    for k in range(jj):
        var lv = ld(l, jj * mm + k)
        s = fs(s, fm(lv, lv))
    if i == jj and not (s > 0):
        st(sc, 4, Float32(0))
    var r = fsqrt(s)
    if i == jj:
        st(l, jj * mm + jj, r)
        return
    var t = ld(h, i * mm + jj)
    for k in range(jj):
        t = fs(t, fm(ld(l, i * mm + k), ld(l, jj * mm + k)))
    st(l, i * mm + jj, fd(t, r))


def glm_fwd_kernel(l: FP, m: Int32, j: Int32, b: FP, y: FP, sc: FP):
    var i = Int(j) + _gt()
    if i < Int(m) and ld(sc, 4) != Float32(0):
        glm_fwd_col(l, Int(m), Int(j), i, b, y)


def glm_back_kernel(l: FP, m: Int32, j: Int32, c: FP, x: FP, sc: FP):
    var i = _gt()
    if i <= Int(j) and ld(sc, 4) != Float32(0):
        glm_back_col(l, Int(m), Int(j), i, c, x)


def glm_slope_parts_kernel(g: FP, step: FP, m: Int32, parts: FP):
    var b = _gt()
    if b < glm_slope_blocks(Int(m)):
        st(parts, b, glm_slope_part(g, step, Int(m), b))


def glm_slope_fin_kernel(parts: FP, nb: Int32, sc: FP):
    if _gt() == 0 and ld(sc, 2) == Float32(0):
        var acc = Float32(0)
        for b in range(Int(nb)):
            acc = fa(acc, ld(parts, b))
        st(sc, 3, acc)
        if not (acc < 0):
            st(sc, 2, Float32(2))


def _glm_step_device(
    ctx: DeviceContext, g: FP, h: FP, step: FP, res: FP, l: FP, yv: FP, parts: FP, gm: IP, sc: FP,
    m: Int, d: Int, alpha: Float32, tol: Float32,
) raises:
    """`_glm_step` on the device (enqueued): sc[2] flag, sc[3] slope."""
    ctx.enqueue_function[glm_fill_i_kernel](gm, grid_dim=1, block_dim=1)
    ctx.enqueue_function[glm_sg_kernel](g, step, res, Int32(m), Int32(d), alpha, sc, gm,
                                        grid_dim=_xg_blocks(m), block_dim=XG_TPB)
    ctx.enqueue_function[glm_flag_kernel](gm, sc, tol, grid_dim=1, block_dim=1)
    ctx.enqueue_function[glm_sh_kernel](h, Int32(m), Int32(d), alpha, sc, grid_dim=_xg_blocks(m * m), block_dim=XG_TPB)
    for j in range(m):
        ctx.enqueue_function[glm_chol_col_kernel](h, l, Int32(m), Int32(j), sc, grid_dim=_xg_blocks(m - j), block_dim=XG_TPB)
    for j in range(m):
        ctx.enqueue_function[glm_fwd_kernel](l, Int32(m), Int32(j), step, yv, sc, grid_dim=_xg_blocks(m - j), block_dim=XG_TPB)
    var j = m - 1
    while j >= 0:
        ctx.enqueue_function[glm_back_kernel](l, Int32(m), Int32(j), yv, step, sc, grid_dim=_xg_blocks(j + 1), block_dim=XG_TPB)
        j -= 1
    var nbs = glm_slope_blocks(m)
    ctx.enqueue_function[glm_slope_parts_kernel](g, step, Int32(m), parts, grid_dim=_xg_blocks(nbs), block_dim=XG_TPB)
    ctx.enqueue_function[glm_slope_fin_kernel](parts, Int32(nbs), sc, grid_dim=1, block_dim=1)


def glm_fill_i_kernel(gm: IP):
    if _gt() == 0:
        gm.unsafe_store(0, Int32(0))


def glm_trial_kernel(step: FP, res: FP, trial: FP, m: Int32, tt: Float32):
    """One thread a coefficient (was one thread over all m)."""
    var j = _gt()
    if j < Int(m):
        st(trial, j, fmad(tt, ld(step, j), ld(res, j)))


def glm_accept_kernel(res: FP, trial: FP, m: Int32):
    var j = _gt()
    if j < Int(m):
        st(res, j, ld(trial, j))


def _glm_grid_objective_enqueue(
    mut ctx: DeviceContext, theta: FP, x: FP, y: FP, eta: FP, lt: FP, fparts: FP, sc: FP,
    n: Int, d: Int, fi: Int, power: Float32, link: Int, sw: Int, alpha: Float32, rows_grid: Int,
    mut wit: Witness, gr: FP, hr: FP,
) raises:
    """`_objective_team` at theta into sc[1], enqueued (the map on the grid,
    the fold); eta holds its linear predictor afterwards. Off Apple nothing
    waits; on Apple the witness checks each try."""
    var tries = 0
    while True:
        var count = glm_objective_queued(ctx, theta, x, y, eta, lt, fparts, sc, n, d, fi, power, link, sw, alpha, wit)
        if wit.ok(ctx, count, "GLM objective"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()


# ---- ONE GUARDED UNIT OF THE NEWTON LOOP, ENQUEUED (lane w1431). Each of these four is the launches of one witnessed
# unit of `_glm_fit_grid` with NO wait and no check: it takes the witness's next nonce and answers the unit's witness
# words. The lone fit checks the unit at once (`Witness.ok`: a wait on Apple, nothing elsewhere); the fits of several
# members (x_linear/glm_members.mojo) enqueue every live member's unit and check them behind one wait. The launches
# were written in both files; they are these now, inlined, so a lone fit runs the statements it ran.
@always_inline
def glm_objective_queued(
    mut ctx: DeviceContext, theta: FP, x: FP, y: FP, eta: FP, lt: FP, fparts: FP, sc: FP,
    n: Int, d: Int, fi: Int, power: Float32, link: Int, sw: Int, alpha: Float32, mut wit: Witness,
) raises -> Int:
    """The objective at theta into sc[1] (the map on the grid, the parts, the finish); eta holds its linear predictor
    afterwards."""
    var rows_grid = _xg_blocks(n)
    var nb = fold_blocks(n)
    var nonce = wit.begin()
    ctx.enqueue_function[glm_obj_map_kernel](x, y, Int32(n), Int32(d), Int32(fi), power, Int32(link), Int32(sw),
                                             theta, eta, lt, wit.p(), Int32(0), nonce,
                                             grid_dim=rows_grid, block_dim=XG_TPB)
    ctx.enqueue_function[glm_obj_parts_kernel](lt, Int32(n), Int32(nb), fparts, wit.p(), Int32(rows_grid), nonce,
                                               grid_dim=_xg_blocks(nb), block_dim=XG_TPB)
    ctx.enqueue_function[glm_obj_finish_kernel](fparts, Int32(nb), Int32(d), theta, alpha, sc, Int32(1),
                                                wit.p(), Int32(rows_grid + _xg_blocks(nb)), nonce,
                                                grid_dim=1, block_dim=1)
    return rows_grid + _xg_blocks(nb) + 1


@always_inline
def glm_deriv_queued(mut ctx: DeviceContext, y: FP, n: Int, power: Float32, link: Int, sw: Int, eta: FP, gr: FP, hr: FP,
                     mut wit: Witness) raises -> Int:
    """The rows' derivatives at the linear predictor `eta` into gr and hr."""
    var rows_grid = _xg_blocks(n)
    var nonce = wit.begin()
    ctx.enqueue_function[glm_deriv_kernel](y, Int32(n), power, Int32(link), Int32(sw), eta, gr, hr, wit.p(), Int32(0),
                                           nonce, grid_dim=rows_grid, block_dim=XG_TPB)
    return rows_grid


@always_inline
def glm_cell_parts_queued(mut ctx: DeviceContext, x: FP, gr: FP, hr: FP, n: Int, d: Int, m: Int, nb: Int, b0: Int,
                          bc: Int, parts: FP, mut wit: Witness) raises -> Int:
    """The cells' parts of the row blocks b0 .. b0 + bc - 1 (all of them off Apple: `_glm_blocks_slice`)."""
    var grid = _xg_blocks(glm_slot_bound(m) * bc)
    var nonce = wit.begin()
    ctx.enqueue_function[glm_cell_parts_kernel](x, gr, hr, Int32(n), Int32(d), Int32(m), Int32(nb), Int32(b0), Int32(bc),
                                                parts, wit.p(), Int32(0), nonce, grid_dim=grid, block_dim=XG_TPB)
    return grid


@always_inline
def glm_cell_combine_queued(mut ctx: DeviceContext, parts: FP, d: Int, m: Int, nb: Int, g: FP, h: FP,
                            mut wit: Witness) raises -> Int:
    """g and h rebuilt from the cells' parts."""
    var grid = _xg_blocks(glm_slot_bound(m))
    var nonce = wit.begin()
    ctx.enqueue_function[glm_cell_combine_kernel](parts, Int32(d), Int32(m), Int32(nb), g, h, wit.p(), Int32(0), nonce,
                                                  grid_dim=grid, block_dim=XG_TPB)
    return grid


@always_inline
def glm_slot_bound(m: Int) -> Int:
    """The bound of the cells' slots a Newton step's parts are sized and launched by."""
    return m + m * (m + 1) // 2 + 4 * 64


def _glm_grid_objective(
    mut ctx: DeviceContext, theta: FP, x: FP, y: FP, eta: FP, lt: FP, fparts: FP, sc: FP,
    sc_buf: DeviceBuffer[DType.float32], hsc: FP,
    n: Int, d: Int, fi: Int, power: Float32, link: Int, sw: Int, alpha: Float32, rows_grid: Int,
    mut wit: Witness, gr: FP, hr: FP,
) raises -> Float32:
    """`_glm_grid_objective_enqueue`, then the value home behind one wait
    (lane n2-cd-qn-glm-loops: a bare `synchronize` before the ordered copy
    read nothing and is gone)."""
    _glm_grid_objective_enqueue(ctx, theta, x, y, eta, lt, fparts, sc, n, d, fi, power, link, sw, alpha,
                                rows_grid, wit, gr, hr)
    ctx.enqueue_copy(dst_ptr=hsc, src_buf=sc_buf)
    ctx.synchronize()
    return hsc.unsafe_load(1)


def glm_ls_first_kernel(sc: FP, res: FP, trial: FP, m: Int32, f: Float32, tt: Float32):
    """The line search's first trial decided on the device (lane
    n2-cd-qn-glm-loops): when the step flag sc[2] is 0, the host's Armijo
    test (`ft == ft and ft <= f + 1e-4 * tt * slope`, the same fa / fm
    roundings) on the trial objective sc[1] and the slope sc[3]; accepted,
    the trial goes into res (one thread a coefficient). sc[5] = 1 accepted,
    else 0. Every thread reads the same three words, written by earlier
    launches."""
    var ok = False
    if ld(sc, 2) == Float32(0):
        var ft = ld(sc, 1)
        ok = ft == ft and ft <= fa(f, fm(fm(Float32(1e-4), tt), ld(sc, 3)))
    var j = _gt()
    if ok and j < Int(m):
        st(res, j, ld(trial, j))
    if j == 0:
        st(sc, 5, Float32(1) if ok else Float32(0))


def _glm_fit_grid(x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                  n_out: Int, res: FP) raises:
    var ctx = linear_ctx()
    var max_iter = Int(ip[0])
    var fi = Int(ip[1])
    var link = Int(ip[2])
    var sw = Int(ip[3])
    var power = fp[0]
    var alpha = fp[1]
    var tol = fp[2]
    var m = d + 1 if fi != 0 else d
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
    var dres = ctx.enqueue_create_buffer[DType.float32](max(n_out, d + 3))
    var deta = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var dlt = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var dgr = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var dhr = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var dg = ctx.enqueue_create_buffer[DType.float32](m)
    var dh = ctx.enqueue_create_buffer[DType.float32](m * m)
    var dstep = ctx.enqueue_create_buffer[DType.float32](m)
    var dtrial = ctx.enqueue_create_buffer[DType.float32](m)
    var dsc = ctx.enqueue_create_buffer[DType.float32](8)
    var dl_ = ctx.enqueue_create_buffer[DType.float32](m * m)
    var dyv = ctx.enqueue_create_buffer[DType.float32](m)
    var dslp = ctx.enqueue_create_buffer[DType.float32](glm_slope_blocks(m))
    var dgm = ctx.enqueue_create_buffer[DType.int32](1)
    # (lane w1431: a team scratch `dtw` was made and zeroed here and handed to `_glm_grid_objective`, whose launches
    # never read it; it is gone, with its fill)
    var dfparts = ctx.enqueue_create_buffer[DType.float32](max(2 * fold_blocks(n), 1))
    var hsc_l = List[Float32](length=8, fill=Float32(0))
    var hscp = FP(unsafe_from_address=Int(hsc_l.unsafe_ptr()))
    if n_x > 0:
        fold_x_fill(ctx, dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    if n_y > 0:
        fold_x_fill(ctx, dy, Int(y), n_y)  # (lane w1090f) host words as before, or a fit's targets in a slot
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(ctx, dx, n_x, y, n_y)
    dsc.enqueue_fill(Float32(0))
    dh.enqueue_fill(Float32(0))
    var rows_grid = _xg_blocks(n)
    var slot_ub = glm_slot_bound(m)
    var slot_grid = _xg_blocks(slot_ub)
    var nb = fold_blocks(n)
    var dparts = ctx.enqueue_create_buffer[DType.float32](max(slot_ub * nb, 1))
    var rows_slice = _glm_rows_slice(n, _glm_slot_count(d, m))
    var blocks_slice = _glm_blocks_slice(nb, _glm_slot_count(d, m))
    var wit = Witness(ctx, max(rows_grid + _xg_blocks(nb) + 1, max(_xg_blocks(slot_ub * blocks_slice), slot_grid + 1)))
    var dydom = ctx.enqueue_create_buffer[DType.int32](4)
    dydom.enqueue_fill(Int32(0))
    var tries0 = 0
    while True:
        var nonce = wit.begin()
        var nbi = fold_blocks(n)
        ctx.enqueue_function[glm_init_parts_kernel](dy.unsafe_ptr(), Int32(n), Int32(nbi), Int32(sw), dfparts.unsafe_ptr(),
                                                    wit.p(), Int32(0), nonce, grid_dim=_xg_blocks(nbi), block_dim=XG_TPB)
        ctx.enqueue_function[glm_init_finish_kernel](dfparts.unsafe_ptr(), i2f(n), Int32(nbi), Int32(d), Int32(fi),
                                                     Int32(link), Int32(sw), dres.unsafe_ptr(), dsc.unsafe_ptr(),
                                                     wit.p(), Int32(_xg_blocks(nbi)), nonce, grid_dim=1, block_dim=1)
        var count0 = _xg_blocks(nbi) + 1
        comptime if XLIN_GLM_DEV_YDOM:
            # lane fam2-linear: the targets' range on the device, in the same
            # guarded unit (the Python layer no longer walks y)
            ctx.enqueue_function[glm_ydom_kernel](dy.unsafe_ptr(), Int32(n), dydom.unsafe_ptr(),
                                                  wit.p(), Int32(count0), nonce, grid_dim=rows_grid, block_dim=XG_TPB)
            count0 += rows_grid
        if wit.ok(ctx, count0, "GLM init"):
            break
        tries0 += 1
        if tries0 >= WITNESS_TRIES:
            wit.fail()
    comptime if XLIN_GLM_DEV_YDOM:
        var hyd = List[Int32](length=4, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=hyd.unsafe_ptr(), src_buf=dydom)
        ctx.synchronize()
        _ = dydom^  # past the drain: the queued download reads it (lane w697c)
        var yd_bad = glm_ydom_bad(power, hyd[0] != Int32(0), hyd[1] != Int32(0), hyd[2] != Int32(0))
        _ = hyd^
        if yd_bad:
            for i in range(d + 2):
                res.unsafe_store(i, Float32(0))
            res.unsafe_store(d + 2, GLM_YDOM_REFUSED)
            return
    if len(ip) > 4 and Int(ip[4]) != 0 and len(fp) >= 4 + d:
        # lane w659 (warm_start=True; scikit-learn's _GeneralizedLinearRegressor.fit: coef = (coef_, intercept_)): the
        # previous fit's d + 1 words (fp[3:], sent by the member) over the init kernel's zero start and intercept
        # start, one upload per fit; the init's den word in dsc stays. x_linear/glm_host.mojo glm_fit does the same
        # on the host column. A cold fit tests the length and the word.
        var dstart = dres.create_sub_buffer[DType.float32](0, d + 1)
        ctx.enqueue_copy(dst_buf=dstart, src_ptr=FP(unsafe_from_address=Int(fp.unsafe_ptr()) + 3 * 4))
        ctx.synchronize()
        _ = dstart^

    var iters = 0
    var converged = False
    var f = _glm_grid_objective(ctx, FP(unsafe_from_address=Int(dres.unsafe_ptr())), FP(unsafe_from_address=Int(dx.unsafe_ptr())), FP(unsafe_from_address=Int(dy.unsafe_ptr())), FP(unsafe_from_address=Int(deta.unsafe_ptr())), FP(unsafe_from_address=Int(dlt.unsafe_ptr())), FP(unsafe_from_address=Int(dfparts.unsafe_ptr())), FP(unsafe_from_address=Int(dsc.unsafe_ptr())), dsc, hscp, n, d, fi, power, link, sw, alpha, rows_grid, wit, FP(unsafe_from_address=Int(dgr.unsafe_ptr())), FP(unsafe_from_address=Int(dhr.unsafe_ptr())))
    var stall = 0
    for it in range(max_iter):
        var tries1 = 0
        while True:
            var count1 = glm_deriv_queued(ctx, FP(unsafe_from_address=Int(dy.unsafe_ptr())), n, power, link, sw,
                                          FP(unsafe_from_address=Int(deta.unsafe_ptr())),
                                          FP(unsafe_from_address=Int(dgr.unsafe_ptr())),
                                          FP(unsafe_from_address=Int(dhr.unsafe_ptr())), wit)
            if wit.ok(ctx, count1, "GLM derivatives"):
                break
            tries1 += 1
            if tries1 >= WITNESS_TRIES:
                wit.fail()
        var b0 = 0
        while b0 < nb:
            var bc = min(blocks_slice, nb - b0)
            var tries2 = 0
            while True:
                var count2 = glm_cell_parts_queued(ctx, FP(unsafe_from_address=Int(dx.unsafe_ptr())),
                                                   FP(unsafe_from_address=Int(dgr.unsafe_ptr())),
                                                   FP(unsafe_from_address=Int(dhr.unsafe_ptr())), n, d, m, nb, b0, bc,
                                                   FP(unsafe_from_address=Int(dparts.unsafe_ptr())), wit)
                if wit.ok(ctx, count2, "GLM cell parts"):
                    break
                tries2 += 1
                if tries2 >= WITNESS_TRIES:
                    wit.fail()
            b0 += bc
            if b0 < nb and blocks_slice < nb:
                ctx.synchronize()
        # the combine rebuilds g and h from the parts; the step (which scales
        # them in place) runs once the combine is witnessed
        var tries3 = 0
        while True:
            var count3 = glm_cell_combine_queued(ctx, FP(unsafe_from_address=Int(dparts.unsafe_ptr())), d, m, nb,
                                                 FP(unsafe_from_address=Int(dg.unsafe_ptr())),
                                                 FP(unsafe_from_address=Int(dh.unsafe_ptr())), wit)
            if wit.ok(ctx, count3, "GLM combine"):
                break
            tries3 += 1
            if tries3 >= WITNESS_TRIES:
                wit.fail()
        _glm_step_device(ctx, FP(unsafe_from_address=Int(dg.unsafe_ptr())), FP(unsafe_from_address=Int(dh.unsafe_ptr())),
                         FP(unsafe_from_address=Int(dstep.unsafe_ptr())), FP(unsafe_from_address=Int(dres.unsafe_ptr())),
                         FP(unsafe_from_address=Int(dl_.unsafe_ptr())), FP(unsafe_from_address=Int(dyv.unsafe_ptr())),
                         FP(unsafe_from_address=Int(dslp.unsafe_ptr())), IP(unsafe_from_address=Int(dgm.unsafe_ptr())),
                         FP(unsafe_from_address=Int(dsc.unsafe_ptr())), m, d, alpha, tol)
        # lane n2-cd-qn-glm-loops: the first trial (tt = 1) is enqueued behind
        # the step and decided on the device (`glm_ls_first_kernel`), so the
        # step's flag and slope, the trial objective and the verdict come home
        # behind ONE wait; a Newton step that is accepted at once (the common
        # case) costs one wait an iteration where it cost two (three with the
        # objective's bare sync). A rejected first trial halves on the host as
        # before. Same launches, same words: no bit moves. At a converged or
        # failed step the trial objective is computed and never read.
        ctx.enqueue_function[glm_trial_kernel](dstep.unsafe_ptr(), dres.unsafe_ptr(), dtrial.unsafe_ptr(), Int32(m),
                                               Float32(1), grid_dim=_xg_blocks(m), block_dim=XG_TPB)
        _glm_grid_objective_enqueue(ctx, FP(unsafe_from_address=Int(dtrial.unsafe_ptr())), FP(unsafe_from_address=Int(dx.unsafe_ptr())), FP(unsafe_from_address=Int(dy.unsafe_ptr())), FP(unsafe_from_address=Int(deta.unsafe_ptr())), FP(unsafe_from_address=Int(dlt.unsafe_ptr())), FP(unsafe_from_address=Int(dfparts.unsafe_ptr())), FP(unsafe_from_address=Int(dsc.unsafe_ptr())), n, d, fi, power, link, sw, alpha, rows_grid, wit, FP(unsafe_from_address=Int(dgr.unsafe_ptr())), FP(unsafe_from_address=Int(dhr.unsafe_ptr())))
        ctx.enqueue_function[glm_ls_first_kernel](FP(unsafe_from_address=Int(dsc.unsafe_ptr())),
                                                  FP(unsafe_from_address=Int(dres.unsafe_ptr())),
                                                  FP(unsafe_from_address=Int(dtrial.unsafe_ptr())), Int32(m), f,
                                                  Float32(1), grid_dim=_xg_blocks(m), block_dim=XG_TPB)
        ctx.enqueue_copy(dst_ptr=hscp, src_buf=dsc)
        ctx.synchronize()
        var flag = Int(hscp.unsafe_load(2))
        var slope = hscp.unsafe_load(3)
        if flag == 1:
            converged = True
            break
        iters = it + 1
        if flag == 2:
            break
        var tt = Float32(1)
        var accepted = False
        if hscp.unsafe_load(5) != Float32(0):
            var ft1 = hscp.unsafe_load(1)
            if ft1 == f:
                stall += 1
            else:
                stall = 0
            f = ft1
            accepted = True
        else:
            tt = fm(tt, Float32(0.5))
        for _ in range(39 if not accepted else 0):
            ctx.enqueue_function[glm_trial_kernel](dstep.unsafe_ptr(), dres.unsafe_ptr(), dtrial.unsafe_ptr(), Int32(m), tt,
                                                   grid_dim=_xg_blocks(m), block_dim=XG_TPB)
            var ft = _glm_grid_objective(ctx, FP(unsafe_from_address=Int(dtrial.unsafe_ptr())), FP(unsafe_from_address=Int(dx.unsafe_ptr())), FP(unsafe_from_address=Int(dy.unsafe_ptr())), FP(unsafe_from_address=Int(deta.unsafe_ptr())), FP(unsafe_from_address=Int(dlt.unsafe_ptr())), FP(unsafe_from_address=Int(dfparts.unsafe_ptr())), FP(unsafe_from_address=Int(dsc.unsafe_ptr())), dsc, hscp, n, d, fi, power, link, sw, alpha, rows_grid, wit, FP(unsafe_from_address=Int(dgr.unsafe_ptr())), FP(unsafe_from_address=Int(dhr.unsafe_ptr())))
            if ft == ft and ft <= fa(f, fm(fm(Float32(1e-4), tt), slope)):
                ctx.enqueue_function[glm_accept_kernel](dres.unsafe_ptr(), dtrial.unsafe_ptr(), Int32(m),
                                                        grid_dim=_xg_blocks(m), block_dim=XG_TPB)
                if ft == f:
                    stall += 1
                else:
                    stall = 0
                f = ft
                accepted = True
                break
            tt = fm(tt, Float32(0.5))
        if not accepted:
            break  # (the objective at `dres` was taken here again and never read)
        if stall >= GLM_STALL_ITERS:
            converged = True
            break
    ctx.enqueue_copy(dst_ptr=res, src_buf=dres)
    ctx.synchronize()
    if fi == 0:
        res.unsafe_store(d, Float32(0))
    res.unsafe_store(d + 1, i2f(iters))
    res.unsafe_store(d + 2, Float32(1) if converged else Float32(0))
    _ = dx^
    _ = dy^
    _ = dres^
    _ = deta^
    _ = dlt^
    _ = dgr^
    _ = dhr^
    _ = dg^
    _ = dh^
    _ = dstep^
    _ = dtrial^
    _ = dl_^
    _ = dyv^
    _ = dslp^
    _ = dgm^
    _ = dsc^
    _ = dparts^
    _ = hsc_l^
    _ = wit^



# ------------------------------------------------ k-fold RidgeCV on the grid (lane/neural-pass91)
# x_linear/ridgecv.mojo's chains, one thread each: the training means (d + 1
# threads), the centered Gram cells and X'y (one thread a cell), the solves
# (one thread an alpha, its own scratch), the held-out predictions (one
# thread a row and alpha) and the fold scores (one thread an alpha, summed
# folds ascending). The same helpers as the host fit, so the same words.
@always_inline
def _kf_means_kernel_body(x: FP, y: FP, n: Int32, d: Int32, s: Int32, e: Int32, fi: Int32, xm: FP):
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    if j < dd:
        st(xm, j, kf_mean(x, dd, j, Int(n), Int(s), Int(e)) if fi != 0 else Float32(0))
    elif j == dd:
        st(xm, dd, kf_mean(y, 1, 0, Int(n), Int(s), Int(e)) if fi != 0 else Float32(0))


def kf_means_kernel(x: FP, y: FP, n: Int32, d: Int32, s: Int32, e: Int32, fi: Int32, xm: FP, wf: IP, woff: Int32, nonce: Int32):
    _kf_means_kernel_body(x, y, n, d, s, e, fi, xm)
    witness_end(wf, woff, nonce)

@always_inline
def _kf_cells_kernel_body(x: FP, y: FP, n: Int32, d: Int32, s: Int32, e: Int32, xm: FP, g: FP, xty: FP):
    var c = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    var cells = dd * (dd + 1) // 2
    if c < cells:
        var jk = upper_cell(c, dd)
        var j = jk[0]
        var k = jk[1]
        var v = kf_cross(x, dd, j, ld(xm, j), x, dd, k, ld(xm, k), Int(n), Int(s), Int(e))
        st(g, j * dd + k, v)
        st(g, k * dd + j, v)
    elif c < cells + dd:
        var j = c - cells
        st(xty, j, kf_cross(x, dd, j, ld(xm, j), y, 1, 0, ld(xm, dd), Int(n), Int(s), Int(e)))


def kf_cells_kernel(x: FP, y: FP, n: Int32, d: Int32, s: Int32, e: Int32, xm: FP, g: FP, xty: FP, wf: IP, woff: Int32, nonce: Int32):
    _kf_cells_kernel_body(x, y, n, d, s, e, xm, g, xty)
    witness_end(wf, woff, nonce)

@always_inline
def _kf_solve_kernel_body(g: FP, xty: FP, xm: FP, d: Int32, alphas: FP, na: Int32, fi: Int32, aw: FP, w: FP, b: FP,
                    trust: FP):
    var a = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var dd = Int(d)
    if a < Int(na):
        var r = kf_solve(g, xty, xm, ld(xm, dd), dd, ld(alphas, a), fi != 0, aw.unsafe_offset(a * dd * dd), w.unsafe_offset(a * dd))
        st(b, a, r[0])
        st(trust, a, Float32(1) if r[1] else Float32(0))


def kf_solve_kernel(g: FP, xty: FP, xm: FP, d: Int32, alphas: FP, na: Int32, fi: Int32, aw: FP, w: FP, b: FP,
                    trust: FP, wf: IP, woff: Int32, nonce: Int32):
    _kf_solve_kernel_body(g, xty, xm, d, alphas, na, fi, aw, w, b, trust)
    witness_end(wf, woff, nonce)

@always_inline
def _kf_ff_unit_kernel_body(x: FP, y: FP, n: Int32, d: Int32, fi: Int32, s: Int32, e: Int32, u0: Int32, count: Int32,
                      sh: FP, sl: FP):
    var u = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if u < Int(count):
        ridge_ff_unit(Int(u0) + u, x, y, Int(n), Int(d), 1, fi != 0, False, Int(n), sh, sl, Int(s), Int(e))


def kf_ff_unit_kernel(x: FP, y: FP, n: Int32, d: Int32, fi: Int32, s: Int32, e: Int32, u0: Int32, count: Int32,
                      sh: FP, sl: FP, wf: IP, woff: Int32, nonce: Int32):
    _kf_ff_unit_kernel_body(x, y, n, d, fi, s, e, u0, count, sh, sl)
    witness_end(wf, woff, nonce)

@always_inline
def _kf_ff_solve_kernel_body(d: Int32, fi: Int32, alpha: Float32, sh: FP, sl: FP, bh: FP, bl: FP, fh: FP, fl: FP, tmp: FP,
                       w: FP, b: FP, a: Int32):
    var dd = Int(d)
    st(b, Int(a), kf_ff_solve(dd, fi != 0, alpha, sh, sl, bh, bl, fh, fl, tmp, w.unsafe_offset(Int(a) * dd)))


def kf_ff_solve_kernel(d: Int32, fi: Int32, alpha: Float32, sh: FP, sl: FP, bh: FP, bl: FP, fh: FP, fl: FP, tmp: FP,
                       w: FP, b: FP, a: Int32, wf: IP, woff: Int32, nonce: Int32):
    _kf_ff_solve_kernel_body(d, fi, alpha, sh, sl, bh, bl, fh, fl, tmp, w, b, a)
    witness_end(wf, woff, nonce)

#: OWED A/B (lane w1433): -D MOJOLEARN_RIDGE_FAST_KFOLD_GATED, default off, off Apple alone (there each fold's
#: launches are witnessed by a wait). The float-float statistics and solves are queued for every fold and alpha and run only
#: where a trust flag asks for them, read on the device, so the folds follow one another behind one wait; the default reads
#: the flags on the host, a wait a fold. Measured by nothing yet: it costs an empty launch an alpha and two a fold.
comptime RIDGE_KFOLD_GATED = is_defined["MOJOLEARN_RIDGE_FAST_KFOLD_GATED"]() and not TARGET_HAS_APPLE_GPU


def kf_ff_unit_gated_kernel(x: FP, y: FP, n: Int32, d: Int32, fi: Int32, s: Int32, e: Int32, u0: Int32, count: Int32,
                            sh: FP, sl: FP, trust: FP, na: Int32, wf: IP, woff: Int32, nonce: Int32):
    """`kf_ff_unit_kernel` where an alpha of the fold is not trusted."""
    var asked = False
    for a in range(Int(na)):  # small-loop(the alphas)
        asked = asked or ld(trust, a) != Float32(1)
    if asked:
        _kf_ff_unit_kernel_body(x, y, n, d, fi, s, e, u0, count, sh, sl)
    witness_end(wf, woff, nonce)


def kf_ff_solve_gated_kernel(d: Int32, fi: Int32, alpha: Float32, sh: FP, sl: FP, bh: FP, bl: FP, fh: FP, fl: FP, tmp: FP,
                             w: FP, b: FP, a: Int32, trust: FP, wf: IP, woff: Int32, nonce: Int32):
    """`kf_ff_solve_kernel` where alpha `a` is not trusted."""
    if ld(trust, Int(a)) != Float32(1):
        _kf_ff_solve_kernel_body(d, fi, alpha, sh, sl, bh, bl, fh, fl, tmp, w, b, a)
    witness_end(wf, woff, nonce)


@always_inline
def _kf_pred_kernel_body(x: FP, d: Int32, s: Int32, e: Int32, na: Int32, w: FP, b: FP, p: FP, stride: Int32):
    var q = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nt = Int(e) - Int(s)
    if q < nt * Int(na):
        var a = q // nt
        var r = q - a * nt
        st(p, a * Int(stride) + r, kf_pred(x, Int(s) + r, Int(d), w.unsafe_offset(a * Int(d)), ld(b, a)))


def kf_pred_kernel(x: FP, d: Int32, s: Int32, e: Int32, na: Int32, w: FP, b: FP, p: FP, stride: Int32, wf: IP, woff: Int32, nonce: Int32):
    _kf_pred_kernel_body(x, d, s, e, na, w, b, p, stride)
    witness_end(wf, woff, nonce)

# the held-out R^2 on the grid, float64 words (x_linear/ridgecv.mojo THE HELD-OUT R^2): the leaves of the targets' mean, one
# thread's fold of them, a thread per (alpha, leaf) for the two sums of squares, then a thread per alpha
def kf_mean_leaf_kernel(y: FP, s: Int32, e: Int32, means: FP, wf: IP, woff: Int32, nonce: Int32):
    var b = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if b < wsum_blocks(Int(e) - Int(s)):
        kf_mean_leaf(b, y, Int(s), Int(e), means)
    witness_end(wf, woff, nonce)


def kf_mean_fold_kernel(s: Int32, e: Int32, means: FP, wf: IP, woff: Int32, nonce: Int32):
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        kf_leaves_fold(means, wsum_blocks(Int(e) - Int(s)))
    witness_end(wf, woff, nonce)


def kf_sq_kernel(y: FP, p: FP, s: Int32, e: Int32, na: Int32, stride: Int32, means: FP, slots: FP,
                 wf: IP, woff: Int32, nonce: Int32):
    var t = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nb = wsum_blocks(Int(e) - Int(s))
    if t < Int(na) * nb:
        var a = t // nb
        kf_sq_leaf(t - a * nb, y, p.unsafe_offset(a * Int(stride)), Int(s), Int(e), means, slots.unsafe_offset(4 * nb * a))
    witness_end(wf, woff, nonce)


def kf_score_kernel(s: Int32, e: Int32, na: Int32, slots: FP, sums: FP, wf: IP, woff: Int32, nonce: Int32):
    var a = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if a < Int(na):
        var nb = wsum_blocks(Int(e) - Int(s))
        var own = slots.unsafe_offset(4 * nb * a)
        kf_leaves_fold(own, nb)
        st64(sums, 2 * a, dadd(ld64(sums, 2 * a), kf_score_word(own)))
    witness_end(wf, woff, nonce)

def classical_kf_means_kernel(x: FP, y: FP, n: Int32, d: Int32, folds: Int32, fi: Int32, cache: FP,
                               wf: IP, woff: Int32, nonce: Int32):
    var u = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var width = Int(d) + 1
    if u < Int(folds) * width:
        kfold_mean_cell(x, y, Int(n), Int(d), Int(folds), u // width, u % width, fi != 0, cache)
    witness_end(wf, woff, nonce)


def classical_kf_grams_kernel(x: FP, y: FP, n: Int32, d: Int32, folds: Int32, cache: FP,
                               wf: IP, woff: Int32, nonce: Int32):
    var u = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var width = Int(d) + 1
    if u < Int(folds) * width * width:
        var f = u // (width * width)
        var i = (u // width) % width
        var j = u % width
        if j >= i:
            kfold_gram_cell(x, y, Int(n), Int(d), Int(folds), f, i, j, cache)
    witness_end(wf, woff, nonce)


def classical_kf_combine_kernel(cache: FP, d: Int32, folds: Int32, held: Int32, xm: FP, g: FP, xty: FP,
                                 wf: IP, woff: Int32, nonce: Int32):
    var u = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if u < Int(d) + 1 + Int(d) * Int(d) + Int(d):
        kfold_combine_unit(u, cache, Int(d), Int(folds), Int(held), xm, g, xty)
    witness_end(wf, woff, nonce)


def _ridge_kfold_grid(x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
                      res: FP) raises:
    var ctx = linear_ctx()
    var k = Int(ip[0])
    var fi = Int(ip[1])
    var na = Int(ip[2])
    var stride = n // k + 1
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
    var dcache = ctx.enqueue_create_buffer[DType.float32](k * fold_stat_words(d) if C13_FOLD_STATS else 1)
    var dal = ctx.enqueue_create_buffer[DType.float32](max(na, 1))
    var dxm = ctx.enqueue_create_buffer[DType.float32](d + 1)
    var dg = ctx.enqueue_create_buffer[DType.float32](max(d * d, 1))
    var dxty = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    var daw = ctx.enqueue_create_buffer[DType.float32](max(na * d * d, 1))
    var dw = ctx.enqueue_create_buffer[DType.float32](max(na * d, 1))
    var db = ctx.enqueue_create_buffer[DType.float32](max(na, 1))
    var dp = ctx.enqueue_create_buffer[DType.float32](max(na * stride, 1))
    var dsum = ctx.enqueue_create_buffer[DType.float32](max(2 * na, 1))  # (a float64 word an alpha)
    var kbm = wsum_blocks(stride)
    var dkyp = ctx.enqueue_create_buffer[DType.float32](4 * kbm)
    var dksp = ctx.enqueue_create_buffer[DType.float32](max(4 * na * kbm, 1))
    var dtr = ctx.enqueue_create_buffer[DType.float32](max(na, 1))
    var htr = List[Float32](length=max(na, 1), fill=Float32(0))
    var ffw = d + 1 + d * d + d
    var ff_units = ridge_ff_units(n, d, 1)
    var dsh = ctx.enqueue_create_buffer[DType.float32](ffw)
    var dsl = ctx.enqueue_create_buffer[DType.float32](ffw)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 5ff76a71a1.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
    # the float-float solve scratch: one alpha's words
    var dbh = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    var dbl = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    var dfh = ctx.enqueue_create_buffer[DType.float32](max(d * d, 1))
    var dfl = ctx.enqueue_create_buffer[DType.float32](max(d * d, 1))
    var dtmp = ctx.enqueue_create_buffer[DType.float32](d + 1)
    var hfp = fp.copy()
    if n_x > 0:
        fold_x_fill(ctx, dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    if n_y > 0:
        fold_x_fill(ctx, dy, Int(y), n_y)  # (lane w1090f) host words as before, or a fit's targets in a slot
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(ctx, dx, n_x, y, n_y)
    ctx.enqueue_copy(dst_buf=dal, src_ptr=hfp.unsafe_ptr())
    dsum.enqueue_fill(Float32(0))
    var cells = d * (d + 1) // 2
    # lane/neural-pass93 + the Metal witness (x_linear/witness.mojo): per
    # fold, unit A (means, Gram, solves and the trust flags home) rebuilds
    # from the data; unit B (float-float re-solves, predictions, the score
    # added into the sums) reruns from the sums as they stood before it
    var nt_max = n // k + 1
    var wcap = max(_xg_blocks(d + 1) + _xg_blocks(cells + d) + _xg_blocks(na),
                   _xg_blocks(d + 1) + _xg_blocks(max(ff_units - (d + 1), 1)) + na + _xg_blocks(nt_max * na) + _xg_blocks(na)
                   + _xg_blocks(kbm) + 1 + _xg_blocks(na * kbm))
    comptime if C13_FOLD_STATS:
        wcap = max(wcap, _xg_blocks(d + 1 + d * d + d) + _xg_blocks(na))
    # C13 fold cache fill. This block MUST sit under C13_FOLD_STATS: eeda2f55b
    # (RIDGECV_FF_BLOCKED, 2026-10-07) inserted its wcap lines above it and
    # captured it under the default-off FF_BLOCKED branch, so the default
    # IDENTICAL build allocated dcache and never wrote it; the combine kernel
    # below then read uninitialized device memory (fresh allocation on the
    # first fit, recycled memory on the next: NVIDIA round0 212af61b9c4418de,
    # round1 d7ee935c9f08d72d on taxi rows-small, lane/idn-warm-cold).
    comptime if C13_FOLD_STATS:
        var prep_wit = Witness(ctx, _xg_blocks(k * (d + 1)) + _xg_blocks(k * (d + 1) * (d + 1)))
        var attempt = 0
        while True:
            var nonce = prep_wit.begin()
            var wo = 0
            ctx.enqueue_function[classical_kf_means_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(k),
                Int32(fi), dcache.unsafe_ptr(), prep_wit.p(), Int32(wo), nonce,
                grid_dim=_xg_blocks(k * (d + 1)), block_dim=XG_TPB)
            wo += _xg_blocks(k * (d + 1))
            ctx.enqueue_function[classical_kf_grams_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(k),
                dcache.unsafe_ptr(), prep_wit.p(), Int32(wo), nonce,
                grid_dim=_xg_blocks(k * (d + 1) * (d + 1)), block_dim=XG_TPB)
            wo += _xg_blocks(k * (d + 1) * (d + 1))
            if prep_wit.ok(ctx, wo, "RidgeCV disjoint-fold cache"):
                break
            attempt += 1
            if attempt >= WITNESS_TRIES:
                prep_wit.fail()
    var wit = Witness(ctx, wcap)
    var dsum_save = ctx.enqueue_create_buffer[DType.float32](max(2 * na, 1))
    # lane/apple-fast-gram (2026-10-02), FAST on Apple (default since the M3 A/B;
    # every other build takes `kf_cells_kernel`)
    # builds each fold's means, centered Gram and X'y with the shared grid
    # Gram (x_linear/fast_gram.mojo; the same dxm / dg / dxty words) instead
    # of `kf_cells_kernel`, one thread per cell walking the fold's rows
    # (136 threads at taxi's 16 features). Its launches are not witnessed
    # (it waits for them itself); the unit's solve that follows is.
    var fold_fast_gram = False
    comptime if (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_RIDGE_GRAM:  # lane fast-2-classical: NV/AMD fast too (core/classical_fast_nvamd.mojo)
        fold_fast_gram = _ridge_fast_gram() and d > 0
    for f in range(k):
        var s = Int32(kf_start(n, k, f))
        var e = Int32(kf_end(n, k, f))
        var ta = 0
        while True:
            var nonce = wit.begin()
            var wo = 0
            if C13_FOLD_STATS:
                ctx.enqueue_function[classical_kf_combine_kernel](dcache.unsafe_ptr(), Int32(d), Int32(k), Int32(f),
                    dxm.unsafe_ptr(), dg.unsafe_ptr(), dxty.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                    grid_dim=_xg_blocks(d + 1 + d * d + d), block_dim=XG_TPB)
                wo += _xg_blocks(d + 1 + d * d + d)
            elif fold_fast_gram:
                var pxm = FP(unsafe_from_address=Int(dxm.unsafe_ptr()))
                fast_gram_into(ctx, FP(unsafe_from_address=Int(dx.unsafe_ptr())), FP(unsafe_from_address=Int(dy.unsafe_ptr())),
                               Int(s), Int(e) - Int(s), d, 1, fi != 0, pxm, pxm.unsafe_offset(d),
                               FP(unsafe_from_address=Int(dg.unsafe_ptr())), FP(unsafe_from_address=Int(dxty.unsafe_ptr())))
            else:
                ctx.enqueue_function[kf_means_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), s, e, Int32(fi),
                                                      dxm.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                      grid_dim=_xg_blocks(d + 1), block_dim=XG_TPB)
                wo += _xg_blocks(d + 1)
                ctx.enqueue_function[kf_cells_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), s, e, dxm.unsafe_ptr(),
                                                      dg.unsafe_ptr(), dxty.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                      grid_dim=_xg_blocks(cells + d), block_dim=XG_TPB)
                wo += _xg_blocks(cells + d)
            ctx.enqueue_function[kf_solve_kernel](dg.unsafe_ptr(), dxty.unsafe_ptr(), dxm.unsafe_ptr(), Int32(d), dal.unsafe_ptr(),
                                                  Int32(na), Int32(fi), daw.unsafe_ptr(), dw.unsafe_ptr(), db.unsafe_ptr(),
                                                  dtr.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                  grid_dim=_xg_blocks(na), block_dim=XG_TPB)
            wo += _xg_blocks(na)
            # lane/neural-pass93: the alphas whose float32 factor is not trusted, in float-float
            comptime if not RIDGE_KFOLD_GATED:
                ctx.enqueue_copy(dst_ptr=htr.unsafe_ptr(), src_buf=dtr)
            if wit.ok(ctx, wo, "RidgeCV fold"):
                break
            ta += 1
            if ta >= WITNESS_TRIES:
                wit.fail()
        comptime if not RIDGE_KFOLD_GATED:
            ctx.synchronize()
        ctx.enqueue_copy(dst_buf=dsum_save, src_buf=dsum)
        var tb = 0
        while True:
            var nonce = wit.begin()
            var wo = 0
            var have_ff = False
            comptime if RIDGE_KFOLD_GATED:
                for part in range(2):  # small-loop(the means' units, then the others')
                    var u0 = 0 if part == 0 else d + 1
                    var units = d + 1 if part == 0 else ff_units - (d + 1)
                    ctx.enqueue_function[kf_ff_unit_gated_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(fi), s, e,
                                                                  Int32(u0), Int32(units), dsh.unsafe_ptr(), dsl.unsafe_ptr(),
                                                                  dtr.unsafe_ptr(), Int32(na), wit.p(), Int32(wo), nonce,
                                                                  grid_dim=_xg_blocks(units), block_dim=XG_TPB)
                    wo += _xg_blocks(units)
                for a in range(na):  # driver-loop: over the alphas (a solve each, which the device runs or passes over)
                    ctx.enqueue_function[kf_ff_solve_gated_kernel](Int32(d), Int32(fi), hfp[a], dsh.unsafe_ptr(), dsl.unsafe_ptr(),
                                                                   dbh.unsafe_ptr(), dbl.unsafe_ptr(), dfh.unsafe_ptr(), dfl.unsafe_ptr(),
                                                                   dtmp.unsafe_ptr(), dw.unsafe_ptr(), db.unsafe_ptr(), Int32(a),
                                                                   dtr.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=1)
                    wo += 1
            for a in range(0 if RIDGE_KFOLD_GATED else na):
                if htr[a] == Float32(1):
                    continue
                if not have_ff:
                    ctx.enqueue_function[kf_ff_unit_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(fi), s, e,
                                                            Int32(0), Int32(d + 1), dsh.unsafe_ptr(), dsl.unsafe_ptr(),
                                                            wit.p(), Int32(wo), nonce,
                                                            grid_dim=_xg_blocks(d + 1), block_dim=XG_TPB)
                    wo += _xg_blocks(d + 1)
                    ctx.enqueue_function[kf_ff_unit_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(fi), s, e,
                                                            Int32(d + 1), Int32(ff_units - (d + 1)), dsh.unsafe_ptr(), dsl.unsafe_ptr(),
                                                            wit.p(), Int32(wo), nonce,
                                                            grid_dim=_xg_blocks(ff_units - (d + 1)), block_dim=XG_TPB)
                    wo += _xg_blocks(ff_units - (d + 1))
                    have_ff = True
                ctx.enqueue_function[kf_ff_solve_kernel](Int32(d), Int32(fi), hfp[a], dsh.unsafe_ptr(), dsl.unsafe_ptr(),
                                                         dbh.unsafe_ptr(), dbl.unsafe_ptr(), dfh.unsafe_ptr(), dfl.unsafe_ptr(),
                                                         dtmp.unsafe_ptr(), dw.unsafe_ptr(), db.unsafe_ptr(), Int32(a),
                                                         wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=1)
                wo += 1
            var nt = Int(e) - Int(s)
            ctx.enqueue_function[kf_pred_kernel](dx.unsafe_ptr(), Int32(d), s, e, Int32(na), dw.unsafe_ptr(), db.unsafe_ptr(),
                                                 dp.unsafe_ptr(), Int32(stride), wit.p(), Int32(wo), nonce,
                                                 grid_dim=_xg_blocks(nt * na), block_dim=XG_TPB)
            wo += _xg_blocks(nt * na)
            var kb = wsum_blocks(nt)
            ctx.enqueue_function[kf_mean_leaf_kernel](dy.unsafe_ptr(), s, e, dkyp.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                      grid_dim=_xg_blocks(kb), block_dim=XG_TPB)
            wo += _xg_blocks(kb)
            ctx.enqueue_function[kf_mean_fold_kernel](s, e, dkyp.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=1,  # small-launch(kb: the leaves of 256 rows): one thread folds two sums a leaf, which every (alpha, leaf) thread folded for itself before
                                                      block_dim=1)
            wo += 1
            ctx.enqueue_function[kf_sq_kernel](dy.unsafe_ptr(), dp.unsafe_ptr(), s, e, Int32(na), Int32(stride),
                                               dkyp.unsafe_ptr(), dksp.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                               grid_dim=_xg_blocks(na * kb), block_dim=XG_TPB)
            wo += _xg_blocks(na * kb)
            ctx.enqueue_function[kf_score_kernel](s, e, Int32(na), dksp.unsafe_ptr(), dsum.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                  grid_dim=_xg_blocks(na), block_dim=XG_TPB)
            wo += _xg_blocks(na)
            if wit.ok(ctx, wo, "RidgeCV scores"):
                break
            tb += 1
            if tb >= WITNESS_TRIES:
                wit.fail()
            ctx.enqueue_copy(dst_buf=dsum, src_buf=dsum_save)
    var hs = List[Float32](length=max(2 * na, 1), fill=Float32(0))
    ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=dsum)
    ctx.synchronize()
    var words = FP(unsafe_from_address=Int(hs.unsafe_ptr()))
    for a in range(na):  # small-loop(the alphas: one division each)
        st64(res, 2 * a, ddiv(ld64(words, 2 * a), dfrom_int(k)))
    _ = hfp^
    _ = hs^
    _ = dx^
    _ = dy^
    _ = dal^
    _ = dcache^
    _ = dxm^
    _ = dg^
    _ = dxty^
    _ = daw^
    _ = dw^
    _ = db^
    _ = dp^
    _ = dsum^
    _ = dkyp^
    _ = dksp^
    _ = dtr^
    _ = htr^
    _ = dsh^
    _ = dsl^
    _ = dbh^
    _ = wit^
    _ = dsum_save^
    _ = dbl^
    _ = dfh^
    _ = dfl^
    _ = dtmp^



# ------------------------------------------------ Ridge's float-float refit on the grid (lane/neural-pass93)
def ridge_ff_unit_kernel(x: FP, y: FP, n: Int32, d: Int32, t_n: Int32, fi: Int32, sw: Int32, u0: Int32, count: Int32,
                         sh: FP, sl: FP, wf: IP, woff: Int32, nonce: Int32):
    var u = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if u < Int(count):
        ridge_ff_unit(Int(u0) + u, x, y, Int(n), Int(d), Int(t_n), fi != 0, sw != 0, Int(n) * Int(t_n), sh, sl)
    witness_end(wf, woff, nonce)


def ridge_ff_solve_kernel(d: Int32, t_n: Int32, fi: Int32, alpha: Float32, sh: FP, sl: FP, bh: FP, bl: FP, dst: FP,
                          fh: FP, fl: FP, wf: IP, woff: Int32, nonce: Int32):
    """dst: coef T*d | intercept T | ok (1 / 0)."""
    var ok = ridge_ff_solve(Int(d), Int(t_n), fi != 0, alpha, sh, sl, bh, bl, dst, fh, fl)
    st(dst, Int(t_n) * Int(d) + Int(t_n), Float32(1) if ok else Float32(0))
    witness_end(wf, woff, nonce)


def _ridge_ff_grid(mut ctx: DeviceContext, x: FP, y: FP, n: Int, d: Int, t_n: Int, fi: Bool, sw: Bool, alpha: Float32,
                   res: FP, sidx: Int, positive: Bool = False, tol: Float32 = 0.0, max_iter: Int = 0) raises:
    """`positive` (positive=True, lane w708): the non-negative fit over the same statistics
    (x_linear/ridge_grid.mojo `ridge_positive_grid`) in place of the solve, one branch a refit."""
    var nm = d + t_n
    var units = ridge_ff_units(n, d, t_n)
    var words = d + t_n + d * d + d * t_n
    var dsh = ctx.enqueue_create_buffer[DType.float32](words)
    var dsl = ctx.enqueue_create_buffer[DType.float32](words)
    var dbh = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    var dbl = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    var dout = ctx.enqueue_create_buffer[DType.float32](t_n * d + t_n + 1)
    var dfh = ctx.enqueue_create_buffer[DType.float32](max(d * d, 1))
    var dfl = ctx.enqueue_create_buffer[DType.float32](max(d * d, 1))
    # lane/neural-xlw: the refit as ONE guarded unit from zeroed sums (the M2
    # under load returned an all-zero RidgeClassifier from a cut unit launch)
    var h = List[Float32](length=t_n * d + t_n + 1, fill=Float32(0))
    var b1 = _xg_blocks(nm)
    var b2 = _xg_blocks(units - nm)
    var cap = b1 + b2 + (0 if positive else 1)
    var wit = Witness(ctx, cap)
    var tries = 0
    while True:
        var nonce = wit.begin()
        dsh.enqueue_fill(Float32(0))
        dsl.enqueue_fill(Float32(0))
        ctx.enqueue_function[ridge_ff_unit_kernel](x, y, Int32(n), Int32(d), Int32(t_n), Int32(1 if fi else 0),
                                                   Int32(1 if sw else 0), Int32(0), Int32(nm), dsh.unsafe_ptr(),
                                                   dsl.unsafe_ptr(), wit.p(), Int32(0), nonce,
                                                   grid_dim=b1, block_dim=XG_TPB)
        ctx.enqueue_function[ridge_ff_unit_kernel](x, y, Int32(n), Int32(d), Int32(t_n), Int32(1 if fi else 0),
                                                   Int32(1 if sw else 0), Int32(nm), Int32(units - nm), dsh.unsafe_ptr(),
                                                   dsl.unsafe_ptr(), wit.p(), Int32(b1), nonce,
                                                   grid_dim=b2, block_dim=XG_TPB)
        if not positive:
            ctx.enqueue_function[ridge_ff_solve_kernel](
                Int32(d), Int32(t_n), Int32(1 if fi else 0), alpha, dsh.unsafe_ptr(), dsl.unsafe_ptr(), dbh.unsafe_ptr(),
                dbl.unsafe_ptr(), dout.unsafe_ptr(), dfh.unsafe_ptr(), dfl.unsafe_ptr(), wit.p(), Int32(b1 + b2), nonce,
                grid_dim=1, block_dim=1)
            ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=dout)
        if wit.ok(ctx, cap, "Ridge float-float refit"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    if positive:
        dout.enqueue_fill(Float32(0))
        var shp = FP(unsafe_from_address=Int(dsh.unsafe_ptr()))
        var slp = FP(unsafe_from_address=Int(dsl.unsafe_ptr()))
        var outp = FP(unsafe_from_address=Int(dout.unsafe_ptr()))
        var ended = ridge_positive_grid[True](ctx, shp, slp, outp, d, t_n, 1 if fi else 0, alpha, tol, max_iter)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=dout)
        ctx.synchronize()
        h[t_n * d + t_n] = Float32(0) if ended == NN_UNTRUSTED else Float32(1)
        res.unsafe_store(t_n * d + t_n + 1, Float32(1) if ended == NN_CUT else Float32(0))
    ctx.synchronize()
    _ = wit^
    var ok = h[t_n * d + t_n] == Float32(1)
    if ok:
        for i in range(t_n * d + t_n):
            res.unsafe_store(i, h[i])
    res.unsafe_store(sidx, Float32(0) if ok else Float32(2))
    _ = h^
    _ = dsh^
    _ = dsl^
    _ = dbh^
    _ = dbl^
    _ = dout^
    _ = dfh^
    _ = dfl^


# ------------------------------------------------ isotonic on the grid (lane/neural-pass107)
# The fit's sort as an LSD radix sort on the device: the rows start in index
# order and are stably sorted by y's key, then by x's key, then (a weighted
# fit) by a one-bit key that puts the rows of weight <= 0 last. The keys
# order exactly as the host's comparison (`_iso_less`: x, then y, then the
# row): IEEE order with -0 folded onto +0 (the comparison has -0 == +0).
# The order (x, y, row) is total, so the first nk rows of the permutation
# are the host sort's (x_linear/isotonic_host.mojo, the rows of positive
# weight) whatever the algorithm, and so is every word after it. The group
# bounds, the groups, PAVA (chunked then merged, cgr-linear) and the trim are
# grid launches. Predict: one thread a query.
#
# cpu-gpu-cleanup c-linear (2026-10-02): every scan is a parallel block scan
# (the one-thread scans of the block totals are gone), the 4096-row tile
# sort and its `MOJOLEARN_X_LINEAR_ISO_BLOCK_RADIX` switch are deleted (the
# block radix's page fits every GPU column), the group bounds are a pointer
# jumping pass over the x change points (no one-thread walk), and a weighted
# fit runs here too (it used to fall through to the team fit, which no
# longer runs isotonic on a device). No word changes: the sort's
# permutation, the starts and the counts are integers, and the float chains
# (`iso_group`, `iso_after_unique`) are the host's statements.


from core.sort_key_words import order_key_zeros_one as _iso_key


@always_inline
def _iso_kept(y: FP, n: Int, has_w: Int, i: Int) -> Bool:
    """Row i takes part in the fit: every row unweighted, a row of positive
    weight weighted (the host's filter, x_linear/isotonic_host.mojo)."""
    return has_w == 0 or y.unsafe_load(n + i) > Float32(0)


@always_inline
def _iso_keys_kernel_body(x: FP, y: FP, kx: IP, ky: IP, kw: IP, perm: IP, n: Int32, has_w: Int32):
    var i = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if i < Int(n):
        kx.unsafe_store(i, bitcast[DType.int32](_iso_key(x.unsafe_load(i))))
        ky.unsafe_store(i, bitcast[DType.int32](_iso_key(y.unsafe_load(i))))
        kw.unsafe_store(i, Int32(0) if _iso_kept(y, Int(n), Int(has_w), i) else Int32(1))
        perm.unsafe_store(i, Int32(i))


def iso_keys_kernel(x: FP, y: FP, kx: IP, ky: IP, kw: IP, perm: IP, n: Int32, has_w: Int32,
                    wf: IP, woff: Int32, nonce: Int32):
    _iso_keys_kernel_body(x, y, kx, ky, kw, perm, n, has_w)
    witness_end(wf, woff, nonce)


from x_linear.scan import SC_NT, _sc_block_excl, _sc_block_sum


@always_inline
def _iso_scan1_kernel_body(cnt: IP, nb: Int32, tot: IP):
    """Exclusive prefix of cnt[0:nb] in place; the total at cnt[nb] and tot[0]."""
    var part = stack_allocation[SC_NT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var total = _sc_block_excl(cnt, cnt, 0, Int(nb), Int32(0), part)
    if Int(thread_idx.x) == 0:
        cnt.unsafe_store(Int(nb), total)
        tot.unsafe_store(0, total)


def iso_scan1_kernel(cnt: IP, nb: Int32, tot: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_scan1_kernel_body(cnt, nb, tot)
    witness_end(wf, woff, nonce)


# ---------------------------------------------- block radix (lane/neural-pass118)
# A pass is three launches: block b (RS_NT threads x RS_IPT contiguous rows)
# counts each thread's rows per 4-bit digit in threadgroup memory and
# publishes the block's per-digit totals; block d of the scan launch turns
# digit d's totals (digit-major, block-minor) into global offsets (the
# counts of every earlier digit, then a block scan of its own row) and notes
# whether digit d holds every row; block b recounts, scans its thread
# counters (digit-major, thread-minor) and writes each row to its digit's
# global offset + its thread's offset + its rank within the thread: the
# stable order, so the LSD passes give the (x, y, row) order. A one-digit
# pass is a copy.
comptime RS_BITS = 4
comptime RS_D = 1 << RS_BITS
comptime RS_NT = 256
comptime RS_IPT = 16
comptime RS_TILE = RS_NT * RS_IPT
comptime RS_BYTES = (RS_D * RS_NT + RS_NT) * 4


@always_inline
def _rdig(keys: IP, row: Int, shift: Int) -> Int:
    return Int((bitcast[DType.uint32](keys.unsafe_load(row)) >> UInt32(shift)) & UInt32(RS_D - 1))


@always_inline
def _rs_count_kernel_body(keys: IP, src: IP, n: Int32, shift: Int32, btot: IP, nb: Int32):
    var cnt = stack_allocation[RS_D * RS_NT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    for d in range(RS_D):
        cnt[unsafe_offset=d * RS_NT + tid] = Int32(0)
    var lo0 = Int(block_idx.x) * RS_TILE + tid * RS_IPT
    for u in range(RS_IPT):
        var i = lo0 + u
        if i < Int(n):
            var d = _rdig(keys, Int(src.unsafe_load(i)), Int(shift))
            cnt[unsafe_offset=d * RS_NT + tid] = cnt[unsafe_offset=d * RS_NT + tid] + 1
    barrier()
    if tid < RS_D:
        var c = Int32(0)
        for t in range(RS_NT):
            c += cnt[unsafe_offset=tid * RS_NT + t]
        btot.unsafe_store(tid * Int(nb) + Int(block_idx.x), c)


def rs_count_kernel(keys: IP, src: IP, n: Int32, shift: Int32, btot: IP, nb: Int32, wf: IP, woff: Int32, nonce: Int32):
    _rs_count_kernel_body(keys, src, n, shift, btot, nb)
    witness_end(wf, woff, nonce)

@always_inline
def _rs_scan_kernel_body(btot: IP, nb: Int32, n: Int32, boff: IP, flag: IP):
    """Block d (RS_D blocks): boff's row d = the exclusive prefix of btot
    (digit-major, block-minor) over that row; flag[d] = 1 when digit d holds
    every row (the pass is a copy). btot is read only, so the blocks never
    race on it."""
    var part = stack_allocation[SC_NT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var d = Int(block_idx.x)
    var nbi = Int(nb)
    var base = _sc_block_sum(btot, d * nbi, part)
    var dt = _sc_block_excl(btot, boff, d * nbi, nbi, base, part)
    if Int(thread_idx.x) == 0:
        flag.unsafe_store(d, Int32(1) if dt == n else Int32(0))


def rs_scan_kernel(btot: IP, nb: Int32, n: Int32, boff: IP, flag: IP, wf: IP, woff: Int32, nonce: Int32):
    _rs_scan_kernel_body(btot, nb, n, boff, flag)
    witness_end(wf, woff, nonce)

@always_inline
def _rs_scatter_kernel_body(keys: IP, src: IP, dst: IP, n: Int32, shift: Int32, btot: IP, nb: Int32, flag: IP):
    var nn = Int(n)
    var tid = Int(thread_idx.x)
    var lo = Int(block_idx.x) * RS_TILE + tid * RS_IPT
    var one = False
    for q in range(RS_D):
        if flag.unsafe_load(q) != 0:
            one = True
    if one:
        for u in range(RS_IPT):
            var i = lo + u
            if i < nn:
                dst.unsafe_store(i, src.unsafe_load(i))
        return
    var cnt = stack_allocation[RS_D * RS_NT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var part = stack_allocation[RS_NT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    for d in range(RS_D):
        cnt[unsafe_offset=d * RS_NT + tid] = Int32(0)
    var lo0 = Int(block_idx.x) * RS_TILE + tid * RS_IPT
    for u in range(RS_IPT):
        var i = lo0 + u
        if i < Int(n):
            var d = _rdig(keys, Int(src.unsafe_load(i)), Int(shift))
            cnt[unsafe_offset=d * RS_NT + tid] = cnt[unsafe_offset=d * RS_NT + tid] + 1
    barrier()
    # exclusive scan of cnt (digit-major, thread-minor) within the block:
    # thread t owns the RS_D consecutive entries [t * RS_D, t * RS_D + RS_D)
    var own = SIMD[DType.int32, RS_D]()
    var s = Int32(0)
    comptime for q in range(RS_D):
        own[q] = cnt[unsafe_offset=tid * RS_D + q]
        s += own[q]
    part[unsafe_offset=tid] = s
    barrier()
    var off = 1
    while off < RS_NT:
        var v = part[unsafe_offset=tid] + (part[unsafe_offset=tid - off] if tid >= off else Int32(0))
        barrier()
        part[unsafe_offset=tid] = v
        barrier()
        off *= 2
    var base = part[unsafe_offset=tid] - s
    barrier()
    comptime for q in range(RS_D):
        cnt[unsafe_offset=tid * RS_D + q] = base
        base += own[q]
    barrier()
    # the block's in-tile offset of (digit d, thread t) is cnt[d * RS_NT + t]
    # minus the block's first offset of digit d, which is cnt[d * RS_NT]
    var run = SIMD[DType.int32, RS_D](0)
    for u in range(RS_IPT):
        var i = lo + u
        if i < nn:
            var r = src.unsafe_load(i)
            var d = _rdig(keys, Int(r), Int(shift))
            var at = btot.unsafe_load(d * Int(nb) + Int(block_idx.x)) + (cnt[unsafe_offset=d * RS_NT + tid] - cnt[unsafe_offset=d * RS_NT]) + run[d]
            dst.unsafe_store(Int(at), r)
            run[d] += 1


def rs_scatter_kernel(keys: IP, src: IP, dst: IP, n: Int32, shift: Int32, btot: IP, nb: Int32, flag: IP, wf: IP, woff: Int32, nonce: Int32):
    _rs_scatter_kernel_body(keys, src, dst, n, shift, btot, nb, flag)
    witness_end(wf, woff, nonce)


# ---------------------------------------------- the rows that take part (nk)
@always_inline
def _iso_kept_count_kernel_body(y: FP, n: Int32, has_w: Int32, bcnt: IP):
    var nn = Int(n)
    var tid = Int(thread_idx.x)
    var j = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = Int32(1) if (j < nn and _iso_kept(y, nn, Int(has_w), j)) else Int32(0)
    barrier()
    if tid == 0:
        var c = Int32(0)
        for u in range(XG_TPB):
            c += sh[unsafe_offset=u]
        bcnt.unsafe_store(Int(block_idx.x), c)


def iso_kept_count_kernel(y: FP, n: Int32, has_w: Int32, bcnt: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_kept_count_kernel_body(y, n, has_w, bcnt)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_gather_kernel_body(x: FP, y: FP, n: Int32, has_w: Int32, perm: IP, fw: FP, nkp: IP):
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if j < Int(nkp.unsafe_load(0)):
        iso_gather_one(j, x, y, nn, has_w != 0, perm, fw.unsafe_offset(3 * nn), fw.unsafe_offset(4 * nn), fw.unsafe_offset(5 * nn))


def iso_gather_kernel(x: FP, y: FP, n: Int32, has_w: Int32, perm: IP, fw: FP, nkp: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_gather_kernel_body(x, y, n, has_w, perm, fw, nkp)
    witness_end(wf, woff, nonce)

# The group bounds (lane/neural-pass117, cpu-gpu-cleanup c-linear). A row
# whose x equals the row before never starts a group, so only the rows where
# x changes (flagged and compacted in order by the grid) are candidates.
# Node 0 is row 0 and node q + 1 the q-th candidate; next(k) is the first
# node after k at least 1e-6 above k's x (a binary search: the nodes' x
# ascend and `fs` is monotone), N (= the node count) when none is. The
# groups start at the nodes the chain 0, next(0), next(next(0)), ... visits,
# which is the host walk `iso_bounds` exactly. The chain is marked by
# pointer jumping: round r marks P(k) for every marked k with
# P = next^(2^r), then P = P o P; after R rounds (2^R > N) every node of
# the chain is marked. A mark is only ever written onto a node of the chain,
# so the races inside a round are benign and the set is the same on every
# run. The marked nodes compact, in order, to the starts.
@always_inline
def _iso_changed(xs: FP, j: Int, nk: Int) -> Int:
    if j >= 1 and j < nk and xs.unsafe_load(j) != xs.unsafe_load(j - 1):
        return 1
    return 0


@always_inline
def _iso_flag_count_kernel_body(fw: FP, n: Int32, bcnt: IP, nkp: IP):
    var nn = Int(n)
    var tid = Int(thread_idx.x)
    var j = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = Int32(_iso_changed(fw.unsafe_offset(3 * nn), j, Int(nkp.unsafe_load(0))))
    barrier()
    if tid == 0:
        var c = Int32(0)
        for u in range(XG_TPB):
            c += sh[unsafe_offset=u]
        bcnt.unsafe_store(Int(block_idx.x), c)


def iso_flag_count_kernel(fw: FP, n: Int32, bcnt: IP, nkp: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_flag_count_kernel_body(fw, n, bcnt, nkp)
    witness_end(wf, woff, nonce)

@always_inline
def _iso_flag_write_kernel_body(fw: FP, n: Int32, bcnt: IP, cand: IP, nkp: IP):
    var nn = Int(n)
    var tid = Int(thread_idx.x)
    var j = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var f = _iso_changed(fw.unsafe_offset(3 * nn), j, Int(nkp.unsafe_load(0)))
    sh[unsafe_offset=tid] = Int32(f)
    barrier()
    if f != 0:
        var r = Int32(0)
        for u in range(tid):
            r += sh[unsafe_offset=u]
        cand.unsafe_store(Int(bcnt.unsafe_load(Int(block_idx.x)) + r), Int32(j))


def iso_flag_write_kernel(fw: FP, n: Int32, bcnt: IP, cand: IP, nkp: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_flag_write_kernel_body(fw, n, bcnt, cand, nkp)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_nodes(ncp: IP, nkp: IP) -> Int:
    """The node count N: row 0 and the candidates (none when no row takes part)."""
    if Int(nkp.unsafe_load(0)) < 1:
        return 0
    return Int(ncp.unsafe_load(0)) + 1


@always_inline
def _iso_node_row(cand: IP, k: Int) -> Int:
    if k == 0:
        return 0
    return Int(cand.unsafe_load(k - 1))


@always_inline
def _iso_next_kernel_body(fw: FP, n: Int32, cand: IP, ncp: IP, nkp: IP, nxt: IP, mk: IP):
    var k = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    var nodes = _iso_nodes(ncp, nkp)
    var xs = fw.unsafe_offset(3 * nn)
    if k < nodes:
        var xk = xs.unsafe_load(_iso_node_row(cand, k))
        var lo = k + 1
        var hi = nodes
        while lo < hi:
            var mid = (lo + hi) // 2
            if fs(xs.unsafe_load(_iso_node_row(cand, mid)), xk) >= Float32(1e-6):
                hi = mid
            else:
                lo = mid + 1
        nxt.unsafe_store(k, Int32(lo))
        mk.unsafe_store(k, Int32(1) if k == 0 else Int32(0))
    elif k == nodes:
        nxt.unsafe_store(k, Int32(nodes))
        mk.unsafe_store(k, Int32(0))


def iso_next_kernel(fw: FP, n: Int32, cand: IP, ncp: IP, nkp: IP, nxt: IP, mk: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_next_kernel_body(fw, n, cand, ncp, nkp, nxt, mk)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_mark_kernel_body(ncp: IP, nkp: IP, p: IP, mk: IP):
    var k = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nodes = _iso_nodes(ncp, nkp)
    if k < nodes and mk.unsafe_load(k) != 0:
        var t = Int(p.unsafe_load(k))
        if t < nodes:
            mk.unsafe_store(t, Int32(1))


def iso_mark_kernel(ncp: IP, nkp: IP, p: IP, mk: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_mark_kernel_body(ncp, nkp, p, mk)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_jump_kernel_body(ncp: IP, nkp: IP, p: IP, q: IP):
    var k = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if k <= _iso_nodes(ncp, nkp):
        q.unsafe_store(k, p.unsafe_load(Int(p.unsafe_load(k))))


def iso_jump_kernel(ncp: IP, nkp: IP, p: IP, q: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_jump_kernel_body(ncp, nkp, p, q)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_mark_count_kernel_body(ncp: IP, nkp: IP, mk: IP, bcnt: IP):
    var tid = Int(thread_idx.x)
    var k = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = Int32(1) if (k < _iso_nodes(ncp, nkp) and mk.unsafe_load(k) != 0) else Int32(0)
    barrier()
    if tid == 0:
        var c = Int32(0)
        for u in range(XG_TPB):
            c += sh[unsafe_offset=u]
        bcnt.unsafe_store(Int(block_idx.x), c)


def iso_mark_count_kernel(ncp: IP, nkp: IP, mk: IP, bcnt: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_mark_count_kernel_body(ncp, nkp, mk, bcnt)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_starts_kernel_body(n: Int32, cand: IP, ncp: IP, nkp: IP, mk: IP, bcnt: IP, nb: Int32, iw: IP, mslot: IP):
    """starts (iw + n) = the rows of the marked nodes in order, then nk at
    starts[m]; mslot[0] = m (`iso_bounds`' layout and answer)."""
    var nn = Int(n)
    var tid = Int(thread_idx.x)
    var k = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var f = 1 if (k < _iso_nodes(ncp, nkp) and mk.unsafe_load(k) != 0) else 0
    sh[unsafe_offset=tid] = Int32(f)
    barrier()
    var starts = iw.unsafe_offset(nn)
    if f != 0:
        var r = Int32(0)
        for u in range(tid):
            r += sh[unsafe_offset=u]
        starts.unsafe_store(Int(bcnt.unsafe_load(Int(block_idx.x)) + r), Int32(_iso_node_row(cand, k)))
    if k == 0:
        var m = bcnt.unsafe_load(Int(nb))
        starts.unsafe_store(Int(m), nkp.unsafe_load(0))
        mslot.unsafe_store(0, m)


def iso_starts_kernel(n: Int32, cand: IP, ncp: IP, nkp: IP, mk: IP, bcnt: IP, nb: Int32, iw: IP, mslot: IP,
                      wf: IP, woff: Int32, nonce: Int32):
    _iso_starts_kernel_body(n, cand, ncp, nkp, mk, bcnt, nb, iw, mslot)
    witness_end(wf, woff, nonce)


def iso_rounds(n: Int) -> Int:
    """Pointer-jumping rounds for up to n + 1 nodes: 2^R > n + 1."""
    var r = 0
    while (1 << r) <= n + 1:
        r += 1
    return r


@always_inline
def _iso_group_kernel_body(fw: FP, n: Int32, iw: IP, mslot: IP):
    var g = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if g < Int(mslot.unsafe_load(0)):
        iso_group(g, fw.unsafe_offset(3 * nn), fw.unsafe_offset(4 * nn), fw.unsafe_offset(5 * nn), iw.unsafe_offset(nn), fw, nn)


def iso_group_kernel(fw: FP, n: Int32, iw: IP, mslot: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_group_kernel_body(fw, n, iw, mslot)
    witness_end(wf, woff, nonce)


def iso_ordered_kernel(y: FP, n: Int32, has_w: Int32, fw: FP, mslot: IP, wf: IP, woff: Int32, nonce: Int32):
    """Lane w550-a3a (ISO_IP_ORDERED, isotonic_regression): thread j row j's value and weight as group j
    (`iso_ordered_one`, the host's body); thread 0 writes m = n."""
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if j < Int(n):
        iso_ordered_one(j, y, Int(n), has_w != 0, fw)
    if j == 0:
        sti(mslot, 0, Int(n))
    witness_end(wf, woff, nonce)


def iso_ordered_out_kernel(n: Int32, fw: FP, res: FP, wf: IP, woff: Int32, nonce: Int32):
    """Lane w550-a3a (ISO_IP_ORDERED): thread j row j's fitted value into res[j] (the host's `iso_ordered_out`)."""
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if j < Int(n):
        st(res, j, ld(fw, Int(n) + j))
    witness_end(wf, woff, nonce)


@always_inline
def _iso_pools_mark(n: Int, inc: Bool, fw: FP, iw: IP, j: Int) -> Int32:
    return Int32(1) if j < n and iso_pool_weight(j, n, inc, fw, iw) > Float32(0) else Int32(0)


def iso_pools_count_kernel(n: Int32, inc: Int32, fw: FP, iw: IP, bcnt: IP, wf: IP, woff: Int32, nonce: Int32):
    """Lane w830 (ISO_ORDERED_POOLS): how many of a block's rows start a pool of the ordered fit."""
    var tid = Int(thread_idx.x)
    var j = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = _iso_pools_mark(Int(n), inc != 0, fw, iw, j)
    barrier()
    if tid == 0:
        var c = Int32(0)
        for u in range(XG_TPB):
            c += sh[unsafe_offset=u]
        bcnt.unsafe_store(Int(block_idx.x), c)
    witness_end(wf, woff, nonce)


def iso_pools_write_kernel(n: Int32, inc: Int32, fw: FP, iw: IP, bcnt: IP, nb: Int32, res: FP, wf: IP, woff: Int32,
                           nonce: Int32):
    """Lane w830 (ISO_ORDERED_POOLS): each pool's weight and first row at its place (the blocks' scan and the marks
    before it in its block), and how many there are."""
    var nn = Int(n)
    var tid = Int(thread_idx.x)
    var j = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var mark = _iso_pools_mark(nn, inc != 0, fw, iw, j)
    sh[unsafe_offset=tid] = mark
    barrier()
    if mark != 0:
        var at = Int(bcnt.unsafe_load(Int(block_idx.x)))
        for u in range(tid):
            at += Int(sh[unsafe_offset=u])
        iso_pool_store(at, j, nn, iso_pool_weight(j, nn, inc != 0, fw, iw), res)
    if j == 0:
        res.unsafe_bitcast[Int32]().unsafe_store(3 * nn, bcnt.unsafe_load(Int(nb)))
    witness_end(wf, woff, nonce)


# PAVA on the grid (cgr-linear): x_linear/isotonic.mojo's chunked-then-merged
# order, a thread a chunk, then a thread a segment pair per level; each group
# finds its block's start by pointer jumping over the start flags (iw + n);
# the trim compacts through a block scan. Every launch reads m from mslot and
# sizes itself by n.
@always_inline
def _iso_m(mslot: IP) -> Int:
    return Int(mslot.unsafe_load(0))


@always_inline
def _iso_rev_kernel_body(n: Int32, fw: FP, mslot: IP, both: Int32):
    var a = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var m = _iso_m(mslot)
    if a < m // 2:
        iso_reverse_one(a, m, Int(n), fw, both != 0)


def iso_rev_kernel(n: Int32, fw: FP, mslot: IP, both: Int32, wf: IP, woff: Int32, nonce: Int32):
    """Thread a: groups a and m - 1 - a swapped (uy, and uw with both)."""
    _iso_rev_kernel_body(n, fw, mslot, both)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_chunk_kernel_body(n: Int32, fw: FP, iw: IP, mslot: IP):
    var c = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var m = _iso_m(mslot)
    if c * ISO_CHUNK < m:
        iso_pava_chunk(c, m, Int(n), fw, iw)


def iso_chunk_kernel(n: Int32, fw: FP, iw: IP, mslot: IP, wf: IP, woff: Int32, nonce: Int32):
    """Thread c: PAVA over chunk c's ISO_CHUNK groups."""
    _iso_chunk_kernel_body(n, fw, iw, mslot)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_merge_kernel_body(lvl: Int32, n: Int32, fw: FP, iw: IP, mslot: IP):
    var p = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var m = _iso_m(mslot)
    if p * (2 * ISO_CHUNK << Int(lvl)) < m:
        iso_pava_merge(Int(lvl), p, m, Int(n), fw, iw)


def iso_merge_kernel(lvl: Int32, n: Int32, fw: FP, iw: IP, mslot: IP, wf: IP, woff: Int32, nonce: Int32):
    """Thread p: segment pair p of level lvl pooled at its seam."""
    _iso_merge_kernel_body(lvl, n, fw, iw, mslot)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_start_init_kernel_body(n: Int32, iw: IP, mslot: IP, pt: IP):
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if j < _iso_m(mslot):
        pt.unsafe_store(j, Int32(j) if iw.unsafe_load(Int(n) + j) != 0 else Int32(j - 1))


def iso_start_init_kernel(n: Int32, iw: IP, mslot: IP, pt: IP, wf: IP, woff: Int32, nonce: Int32):
    """Thread j: itself when it starts a block, else the group before it."""
    _iso_start_init_kernel_body(n, iw, mslot, pt)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_start_jump_kernel_body(mslot: IP, pc: IP, pn: IP):
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if j < _iso_m(mslot):
        pn.unsafe_store(j, pc.unsafe_load(Int(pc.unsafe_load(j))))


def iso_start_jump_kernel(mslot: IP, pc: IP, pn: IP, wf: IP, woff: Int32, nonce: Int32):
    """P = P o P: after enough rounds every group points at its block's start."""
    _iso_start_jump_kernel_body(mslot, pc, pn)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_fill_kernel_body(n: Int32, fw: FP, iw: IP, mslot: IP, pt: IP):
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    var nn = Int(n)
    if j < _iso_m(mslot) and iw.unsafe_load(nn + j) == 0:
        st(fw, nn + j, ld(fw, nn + Int(pt.unsafe_load(j))))


def iso_fill_kernel(n: Int32, fw: FP, iw: IP, mslot: IP, pt: IP, wf: IP, woff: Int32, nonce: Int32):
    """Thread j (not a start): its block's pooled value."""
    _iso_fill_kernel_body(n, fw, iw, mslot, pt)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_clip_kernel_body(n: Int32, ip: IP, fp: FP, fw: FP, mslot: IP):
    var j = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if j < _iso_m(mslot):
        iso_clip_one(j, Int(n), ip, fp, fw)


def iso_clip_kernel(n: Int32, ip: IP, fp: FP, fw: FP, mslot: IP, wf: IP, woff: Int32, nonce: Int32):
    _iso_clip_kernel_body(n, ip, fp, fw, mslot)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_keep_flag(n: Int, fw: FP, m: Int, j: Int) -> Int:
    return 1 if (j < m and iso_keep(j, m, n, fw)) else 0


@always_inline
def _iso_keep_count_kernel_body(n: Int32, fw: FP, mslot: IP, bcnt: IP):
    var tid = Int(thread_idx.x)
    var j = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = Int32(_iso_keep_flag(Int(n), fw, _iso_m(mslot), j))
    barrier()
    if tid == 0:
        var c = Int32(0)
        for u in range(XG_TPB):
            c += sh[unsafe_offset=u]
        bcnt.unsafe_store(Int(block_idx.x), c)


def iso_keep_count_kernel(n: Int32, fw: FP, mslot: IP, bcnt: IP, wf: IP, woff: Int32, nonce: Int32):
    """Block b: how many of its groups the trim keeps."""
    _iso_keep_count_kernel_body(n, fw, mslot, bcnt)
    witness_end(wf, woff, nonce)


@always_inline
def _iso_keep_write_kernel_body(n: Int32, fw: FP, mslot: IP, bcnt: IP, nbk: Int32, res: FP):
    var nn = Int(n)
    var m = _iso_m(mslot)
    var tid = Int(thread_idx.x)
    var j = Int(block_idx.x) * XG_TPB + tid
    var sh = stack_allocation[XG_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var f = _iso_keep_flag(nn, fw, m, j)
    sh[unsafe_offset=tid] = Int32(f)
    barrier()
    if f != 0:
        var r = Int32(0)
        for u in range(tid):
            r += sh[unsafe_offset=u]
        var at = Int(bcnt.unsafe_load(Int(block_idx.x)) + r)
        st(res, 3 + at, ld(fw, j))
        st(res, 3 + nn + at, ld(fw, nn + j))
    if j == 0:
        if m > 0:
            st(res, 0, i2f(Int(bcnt.unsafe_load(Int(nbk)))))
            st(res, 1, ld(fw, 0))
            st(res, 2, ld(fw, m - 1))
        else:
            st(res, 0, Float32(0))
            st(res, 1, Float32(0))
            st(res, 2, Float32(0))


def iso_keep_write_kernel(n: Int32, fw: FP, mslot: IP, bcnt: IP, nbk: Int32, res: FP, wf: IP, woff: Int32, nonce: Int32):
    """The kept groups' x and value at their scanned slots; res[0:3]."""
    _iso_keep_write_kernel_body(n, fw, mslot, bcnt, nbk, res)
    witness_end(wf, woff, nonce)

@always_inline
def _iso_predict_kernel_body(x: FP, thr: FP, n: Int32, m: Int32, oob: Int32, fp: FP, res: FP, status: FP):
    """One thread a query: res[q], then the two status words (lane
    fb15-sync-counts, 2026-11-18): status[0] the out_of_bounds='raise' word
    (iso_oob_flag's test, written at index 0 of `status`), status[1] a
    non-finite query (IDENTICAL; the verdict `xlin_finite_kernel` gave in a
    launch, a wait and a download of its own before). Every writer stores
    the same word, so the order of the writes does not matter."""
    var q = Int(block_idx.x) * XG_TPB + Int(thread_idx.x)
    if q < Int(n):
        iso_predict_one(q, x, thr, Int(m), Int(oob), fp, res)
        iso_oob_flag(q, 0, x, Int(oob), fp, status)
        comptime if XLIN_IDN_DEV_FINITE:
            if not isfinite(ld(x, q)):
                st(status, 1, Float32(1))


def iso_predict_kernel(x: FP, thr: FP, n: Int32, m: Int32, oob: Int32, fp: FP, res: FP, status: FP,
                       wf: IP, woff: Int32, nonce: Int32):
    _iso_predict_kernel_body(x, thr, n, m, oob, fp, res, status)
    witness_end(wf, woff, nonce)

def ISO_WIT_CAP(n: Int) -> Int:
    """The witness words of one isotonic fit (an upper bound)."""
    var nb = max((n + RS_TILE - 1) // RS_TILE, 1)
    var passes = 2 * (32 // RS_BITS) + 1
    var nodes = _xg_blocks(n + 1)
    var chunks = max((n + ISO_CHUNK - 1) // ISO_CHUNK, 1)
    var pava = (iso_rounds(n) + 6) * _xg_blocks(n) + (iso_pava_levels(n) + 1) * _xg_blocks(chunks) + 2 * _xg_blocks(max(n // 2, 1)) + 1
    return passes * (2 * nb + RS_D) + 6 * _xg_blocks(n) + (2 * iso_rounds(n) + 3) * nodes + pava + 16


def _iso_fit_grid(x: FP, n_x: Int, y: FP, n_y: Int, n: Int, ip: List[Int32], fp: List[Float32], n_out: Int,
                  n_fw: Int, n_iw: Int, res: FP) raises:
    comptime assert lib_smem_page_fits_for[TARGET_COLUMN, RS_BYTES](), "the isotonic block radix page must fit"
    comptime assert RS_NT == SC_NT, "the radix scan runs the shared block scan"
    var ctx = linear_ctx()
    var hip = ip.copy()
    var hfp = fp.copy()
    var has_w = Int32(1) if (len(hip) > 3 and Int(hip[3]) != 0) else Int32(0)
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
    var dip = ctx.enqueue_create_buffer[DType.int32](max(len(hip), 1))
    var dfp = ctx.enqueue_create_buffer[DType.float32](max(len(hfp), 1))
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n_out, 1))
    var dfw = ctx.enqueue_create_buffer[DType.float32](max(n_fw, 1))
    var diw = ctx.enqueue_create_buffer[DType.int32](max(n_iw, 1))
    var dkx = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var dky = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var dkw = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var dpa = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var dpb = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    if n_x > 0:
        fold_x_fill(ctx, dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    if n_y > 0:
        fold_x_fill(ctx, dy, Int(y), n_y)  # (lane w923) host words, or a hand-off slot: isotonic_regression's lent y
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(ctx, dx, n_x, y, n_y)
    ctx.enqueue_copy(dst_buf=dip, src_ptr=hip.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=dfp, src_ptr=hfp.unsafe_ptr())
    var dm = ctx.enqueue_create_buffer[DType.int32](1)
    var nbk = _xg_blocks(n)
    var nbn = _xg_blocks(n + 1)
    # block counts: the rows that take part (dkc), the x change points (dbc)
    var dkc = ctx.enqueue_create_buffer[DType.int32](nbk + 1)
    var dbc = ctx.enqueue_create_buffer[DType.int32](nbk + 1)
    var dcand = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var dna = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var dnb = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var dmk = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var dmc = ctx.enqueue_create_buffer[DType.int32](nbn + 1)
    var nb = max((n + RS_TILE - 1) // RS_TILE, 1)
    var dbt = ctx.enqueue_create_buffer[DType.int32](RS_D * nb)
    var dbo = ctx.enqueue_create_buffer[DType.int32](RS_D * nb)
    var dfl = ctx.enqueue_create_buffer[DType.int32](RS_D)
    # nk and the candidate count in their own words (a kernel argument is a
    # buffer's own pointer, never an offset into one)
    var dnk = ctx.enqueue_create_buffer[DType.int32](1)
    var dnc = ctx.enqueue_create_buffer[DType.int32](1)
    var dmt = ctx.enqueue_create_buffer[DType.int32](1)
    var nkp = dnk.unsafe_ptr()
    var ncp = dnc.unsafe_ptr()
    var rounds = iso_rounds(n)
    var inc = len(hip) < 1 or Int(hip[0]) != 0
    var clip = len(hip) > 2 and (Int(hip[1]) != 0 or Int(hip[2]) != 0)
    # lane w550-a3a: ip[4] ISO_IP_ORDERED, scikit-learn's isotonic_regression (no x; one compare per fit)
    var ordered = len(hip) > ISO_IP_ORDERED and Int(hip[ISO_IP_ORDERED]) != 0
    # lane w1402: a negative `res` is THE FOLD X WORD of a hand-off slot, which an ordered fit alone is given: its n fitted
    # values, or with the pools its whole record, stay there
    var in_slot = ordered and Int(res) < 0
    var chunks = max((n + ISO_CHUNK - 1) // ISO_CHUNK, 1)
    var levels = iso_pava_levels(n)
    var nbh = _xg_blocks(max(n // 2, 1))
    var nbc = _xg_blocks(chunks)
    # the whole isotonic fit as ONE guarded unit from zeroed scratch (x_linear/witness.mojo)
    var wit = Witness(ctx, ISO_WIT_CAP(n))
    var tries = 0
    while True:
        var nonce = wit.begin()
        var wo = 0
        dout.enqueue_fill(Float32(0))
        dfw.enqueue_fill(Float32(0))
        diw.enqueue_fill(Int32(0))
        if ordered:
            # lane w550-a3a (scikit-learn's isotonic_regression, ISO_IP_ORDERED): the rows ARE the order: every row its
            # own group with its own value and weight, m = n; no x, no sort, no grouping (`iso_ordered_one`)
            ctx.enqueue_function[iso_ordered_kernel](dy.unsafe_ptr(), Int32(n), has_w, dfw.unsafe_ptr(), dm.unsafe_ptr(),
                                                     wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
        else:
            ctx.enqueue_function[iso_keys_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), dkx.unsafe_ptr(), dky.unsafe_ptr(),
                                                  dkw.unsafe_ptr(), dpa.unsafe_ptr(), Int32(n), has_w,
                                                  wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
            ctx.enqueue_function[iso_kept_count_kernel](dy.unsafe_ptr(), Int32(n), has_w, dkc.unsafe_ptr(),
                                                        wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
            ctx.enqueue_function[iso_scan1_kernel](dkc.unsafe_ptr(), Int32(nbk), nkp, wit.p(), Int32(wo), nonce,
                                                   grid_dim=1, block_dim=SC_NT)
            wo += 1
            # y's key, then x's, then (weighted) the kept bit: the most significant last
            var cur_a = True
            for key in range(3 if has_w != 0 else 2):
                var npass = 32 // RS_BITS if key < 2 else 1
                for pas in range(npass):
                    var shift = Int32(RS_BITS * pas)
                    var kaddr = Int(dky.unsafe_ptr()) if key == 0 else (Int(dkx.unsafe_ptr()) if key == 1 else Int(dkw.unsafe_ptr()))
                    var kp = IP(unsafe_from_address=kaddr)
                    var src = IP(unsafe_from_address=Int(dpa.unsafe_ptr()) if cur_a else Int(dpb.unsafe_ptr()))
                    var dst = IP(unsafe_from_address=Int(dpb.unsafe_ptr()) if cur_a else Int(dpa.unsafe_ptr()))
                    ctx.enqueue_function[rs_count_kernel](kp, src, Int32(n), shift, dbt.unsafe_ptr(), Int32(nb),
                                                          wit.p(), Int32(wo), nonce, grid_dim=nb, block_dim=RS_NT)
                    wo += nb
                    ctx.enqueue_function[rs_scan_kernel](dbt.unsafe_ptr(), Int32(nb), Int32(n), dbo.unsafe_ptr(), dfl.unsafe_ptr(),
                                                         wit.p(), Int32(wo), nonce, grid_dim=RS_D, block_dim=SC_NT)
                    wo += RS_D
                    ctx.enqueue_function[rs_scatter_kernel](kp, src, dst, Int32(n), shift, dbo.unsafe_ptr(), Int32(nb),
                                                            dfl.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=nb, block_dim=RS_NT)
                    wo += nb
                    cur_a = not cur_a
            var pp = IP(unsafe_from_address=Int(dpa.unsafe_ptr()) if cur_a else Int(dpb.unsafe_ptr()))
            ctx.enqueue_function[iso_gather_kernel](dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), has_w, pp, dfw.unsafe_ptr(), nkp,
                                                    wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
            ctx.enqueue_function[iso_flag_count_kernel](dfw.unsafe_ptr(), Int32(n), dbc.unsafe_ptr(), nkp,
                                                        wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
            ctx.enqueue_function[iso_scan1_kernel](dbc.unsafe_ptr(), Int32(nbk), ncp, wit.p(), Int32(wo), nonce,
                                                   grid_dim=1, block_dim=SC_NT)
            wo += 1
            ctx.enqueue_function[iso_flag_write_kernel](dfw.unsafe_ptr(), Int32(n), dbc.unsafe_ptr(), dcand.unsafe_ptr(), nkp,
                                                        wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
            # the group starts: next() by binary search, then pointer jumping
            ctx.enqueue_function[iso_next_kernel](dfw.unsafe_ptr(), Int32(n), dcand.unsafe_ptr(), ncp, nkp,
                                                  dna.unsafe_ptr(), dmk.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                  grid_dim=nbn, block_dim=XG_TPB)
            wo += nbn
            var p_a = True
            for r in range(rounds):
                var pcur = IP(unsafe_from_address=Int(dna.unsafe_ptr()) if p_a else Int(dnb.unsafe_ptr()))
                var pnext = IP(unsafe_from_address=Int(dnb.unsafe_ptr()) if p_a else Int(dna.unsafe_ptr()))
                ctx.enqueue_function[iso_mark_kernel](ncp, nkp, pcur, dmk.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                      grid_dim=nbn, block_dim=XG_TPB)
                wo += nbn
                if r + 1 < rounds:
                    ctx.enqueue_function[iso_jump_kernel](ncp, nkp, pcur, pnext, wit.p(), Int32(wo), nonce,
                                                          grid_dim=nbn, block_dim=XG_TPB)
                    wo += nbn
                    p_a = not p_a
            ctx.enqueue_function[iso_mark_count_kernel](ncp, nkp, dmk.unsafe_ptr(), dmc.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                        grid_dim=nbn, block_dim=XG_TPB)
            wo += nbn
            ctx.enqueue_function[iso_scan1_kernel](dmc.unsafe_ptr(), Int32(nbn), dmt.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                   grid_dim=1, block_dim=SC_NT)
            wo += 1
            ctx.enqueue_function[iso_starts_kernel](Int32(n), dcand.unsafe_ptr(), ncp, nkp, dmk.unsafe_ptr(), dmc.unsafe_ptr(),
                                                    Int32(nbn), diw.unsafe_ptr(), dm.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                    grid_dim=nbn, block_dim=XG_TPB)
            wo += nbn
            ctx.enqueue_function[iso_group_kernel](dfw.unsafe_ptr(), Int32(n), diw.unsafe_ptr(), dm.unsafe_ptr(),
                                                   wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
        # PAVA, chunked then merged (x_linear/isotonic.mojo), then the fill,
        # the clip and the trim, every step a grid launch
        var fwq = dfw.unsafe_ptr()
        var iwq = diw.unsafe_ptr()
        if not inc:
            ctx.enqueue_function[iso_rev_kernel](Int32(n), fwq, dm.unsafe_ptr(), Int32(1), wit.p(), Int32(wo), nonce,
                                                 grid_dim=nbh, block_dim=XG_TPB)
            wo += nbh
        ctx.enqueue_function[iso_chunk_kernel](Int32(n), fwq, iwq, dm.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                               grid_dim=nbc, block_dim=XG_TPB)
        wo += nbc
        for l in range(levels):
            var g = _xg_blocks((chunks + (2 << l) - 1) // (2 << l))
            ctx.enqueue_function[iso_merge_kernel](Int32(l), Int32(n), fwq, iwq, dm.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                   grid_dim=g, block_dim=XG_TPB)
            wo += g
        ctx.enqueue_function[iso_start_init_kernel](Int32(n), iwq, dm.unsafe_ptr(), dna.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                    grid_dim=nbk, block_dim=XG_TPB)
        wo += nbk
        var s_a = True
        for _ in range(rounds):
            var pcur = IP(unsafe_from_address=Int(dna.unsafe_ptr()) if s_a else Int(dnb.unsafe_ptr()))
            var pnext = IP(unsafe_from_address=Int(dnb.unsafe_ptr()) if s_a else Int(dna.unsafe_ptr()))
            ctx.enqueue_function[iso_start_jump_kernel](dm.unsafe_ptr(), pcur, pnext, wit.p(), Int32(wo), nonce,
                                                        grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
            s_a = not s_a
        var pfin = IP(unsafe_from_address=Int(dna.unsafe_ptr()) if s_a else Int(dnb.unsafe_ptr()))
        ctx.enqueue_function[iso_fill_kernel](Int32(n), fwq, iwq, dm.unsafe_ptr(), pfin, wit.p(), Int32(wo), nonce,
                                              grid_dim=nbk, block_dim=XG_TPB)
        wo += nbk
        if not inc:
            ctx.enqueue_function[iso_rev_kernel](Int32(n), fwq, dm.unsafe_ptr(), Int32(0), wit.p(), Int32(wo), nonce,
                                                 grid_dim=nbh, block_dim=XG_TPB)
            wo += nbh
        if clip:
            ctx.enqueue_function[iso_clip_kernel](Int32(n), dip.unsafe_ptr(), dfp.unsafe_ptr(), fwq, dm.unsafe_ptr(),
                                                  wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
        if ordered:
            # each row's fitted value in the given order (scikit-learn's isotonic_regression returns y itself)
            ctx.enqueue_function[iso_ordered_out_kernel](Int32(n), fwq, dout.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                         grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
            if Int(hip[ISO_IP_ORDERED]) == ISO_ORDERED_POOLS:
                # lane w830 (SciPy's isotonic_regression): the pools, listed from the blocks the pooling left
                var inc_word = Int32(1 if inc else 0)
                ctx.enqueue_function[iso_pools_count_kernel](Int32(n), inc_word, fwq, iwq, dkc.unsafe_ptr(), wit.p(),
                                                             Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
                wo += nbk
                ctx.enqueue_function[iso_scan1_kernel](dkc.unsafe_ptr(), Int32(nbk), dmt.unsafe_ptr(), wit.p(), Int32(wo),
                                                       nonce, grid_dim=1, block_dim=SC_NT)
                wo += 1
                ctx.enqueue_function[iso_pools_write_kernel](Int32(n), inc_word, fwq, iwq, dkc.unsafe_ptr(), Int32(nbk),
                                                             dout.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=nbk,
                                                             block_dim=XG_TPB)
                wo += nbk
        else:
            ctx.enqueue_function[iso_keep_count_kernel](Int32(n), fwq, dm.unsafe_ptr(), dkc.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                        grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
            ctx.enqueue_function[iso_scan1_kernel](dkc.unsafe_ptr(), Int32(nbk), dmt.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                   grid_dim=1, block_dim=SC_NT)
            wo += 1
            ctx.enqueue_function[iso_keep_write_kernel](Int32(n), fwq, dm.unsafe_ptr(), dkc.unsafe_ptr(), Int32(nbk),
                                                        dout.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=nbk, block_dim=XG_TPB)
            wo += nbk
        if n_out > 0 and not in_slot:
            ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
        if wit.ok(ctx, wo, "isotonic fit"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    if in_slot:  # the one wait, behind the copy
        fold_x_store_into(ctx, Int(res), dout, n_out if Int(hip[ISO_IP_ORDERED]) == ISO_ORDERED_POOLS else n)
    else:
        ctx.synchronize()
    _ = hip^
    _ = hfp^
    _ = dx^
    _ = dy^
    _ = dip^
    _ = dfp^
    _ = dout^
    _ = dfw^
    _ = diw^
    _ = dkx^
    _ = dky^
    _ = dkw^
    _ = dpa^
    _ = dpb^
    _ = dkc^
    _ = dbc^
    _ = dcand^
    _ = dna^
    _ = dnb^
    _ = dmk^
    _ = dmc^
    _ = dbt^
    _ = dbo^
    _ = dfl^
    _ = dnk^
    _ = dnc^
    _ = dmt^
    _ = dm^
    _ = wit^


def _lars_launch[FLOOR: Bool](
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut dy: DeviceBuffer[DType.float32], d: Int,
    mut dip: DeviceBuffer[DType.int32], mut dfp: DeviceBuffer[DType.float32], mut dout: DeviceBuffer[DType.float32],
    mut dfw: DeviceBuffer[DType.float32], mut diw: DeviceBuffer[DType.int32], mut dtw: DeviceBuffer[DType.float32],
    witness: IP, nonce: Int32,
) raises:
    """The one launch of `lars_path_kernel` (the fit from X and the path from a Gram): the buffers are the caller's,
    alive past its wait."""
    ctx.enqueue_function[lars_path_kernel[FLOOR]](
        dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(d), dip.unsafe_ptr(), dfp.unsafe_ptr(), dout.unsafe_ptr(),
        dfw.unsafe_ptr(), diw.unsafe_ptr(), dtw.unsafe_ptr(), witness, Int32(0), nonce,
        grid_dim=1, block_dim=LINEAR_TPB,
    )


def _lars_gram_device(
    var ctx: DeviceContext, x: FP, n_x: Int, y: FP, n_y: Int, d: Int,
    ip: List[Int32], fp: List[Float32], n_out: Int, n_fw: Int, n_iw: Int, res: FP,
) raises:
    """Lane w550-a3 (scikit-learn's lars_path_gram, LARS_GRAM in ip[5]): the LARS path from the caller's Gram (x, d * d
    words) and X'y (y, d words). No row pass and no moments: the two arrays are uploaded and `lars_path_kernel`'s
    `lars_fit` copies them into its work words, the alpha scale ip[6] the caller's n_samples (kept as sent). One block
    team, the same kernel and words as the fit from X (`fit_device`'s LARS unit), under the completion witness."""
    var hip = ip.copy()
    while len(hip) < LARS_IP_WORDS:  # small-loop(at most the padding words of a shorter request)
        hip.append(Int32(0))
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
    var dip = ctx.enqueue_create_buffer[DType.int32](max(len(hip), 1))
    var dfp = ctx.enqueue_create_buffer[DType.float32](max(len(fp), 1))
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n_out, 1))
    var dfw = ctx.enqueue_create_buffer[DType.float32](max(n_fw, 1))
    var diw = ctx.enqueue_create_buffer[DType.int32](max(n_iw, 1))
    var dtw = ctx.enqueue_create_buffer[DType.float32](team_work(0, 3, 0))
    if n_x > 0:
        fold_x_fill(ctx, dx, Int(x), n_x)  # (lane w923) host words, or a hand-off slot: a Gram lent on the device
    if n_y > 0:
        fold_x_fill(ctx, dy, Int(y), n_y)  # (lane w928: X'y too)
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(ctx, dx, n_x, y, n_y)
    ctx.enqueue_copy(dst_buf=dip, src_ptr=hip.unsafe_ptr())
    if len(fp) > 0:
        ctx.enqueue_copy(dst_buf=dfp, src_ptr=fp.unsafe_ptr())
    var wit = Witness(ctx, 2)
    var tries = 0
    while True:
        var nonce = wit.begin()
        dout.enqueue_fill(Float32(0))
        dfw.enqueue_fill(Float32(0))
        diw.enqueue_fill(Int32(0))
        dtw.enqueue_fill(Float32(0))
        if (Int(hip[5]) & LARS_FLOOR) != 0:
            _lars_launch[True](ctx, dx, dy, d, dip, dfp, dout, dfw, diw, dtw, wit.p(), nonce)
        else:
            _lars_launch[False](ctx, dx, dy, d, dip, dfp, dout, dfw, diw, dtw, wit.p(), nonce)
        if wit.ok(ctx, 1, "LARS path from a Gram"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    if n_out > 0:
        ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
    ctx.synchronize()
    _ = hip^
    _ = dx^
    _ = dy^
    _ = dip^
    _ = dfp^
    _ = dout^
    _ = dfw^
    _ = diw^
    _ = dtw^
    _ = wit^


def _iso_predict_grid(x: FP, n_x: Int, thr: FP, n_thr: Int, n: Int, ip: List[Int32], fp: List[Float32], res: FP) raises:
    """IsotonicRegression.predict on the grid: ONE upload of the queries, ONE
    upload of [knots | X_min, X_max | two zero status words], ONE launch, the
    predictions and the two status words downloaded, ONE wait (lane
    fb15-sync-counts, 2026-11-18). Before: four uploads (the queries, the
    knots, the knots AGAIN for their own finite test, the bounds), two
    memsets, three launches (the queries' and the knots' finite tests and
    the predict), two waits. The knots are the fitted thresholds, finite by
    construction, so their per-predict finite test is gone; the queries'
    test is the predict kernel's status[1] word, raised after the one wait
    with the binding's text. Off Apple the witness (whose words are never
    written there) allocates nothing. No predicted word moves."""
    var ctx = linear_ctx()
    # [knots n_thr | X_min, X_max | status 2]: the status words go up as zeros
    var bounds_at = n_thr
    var status_at = n_thr + 2
    var hk = List[Float32](length=n_thr + 4, fill=Float32(0))
    copy_f32(thr, hk.unsafe_ptr(), n_thr)
    if len(fp) > 0:
        hk[bounds_at] = fp[0]
    if len(fp) > 1:
        hk[bounds_at + 1] = fp[1]
    var hs = List[Float32](length=2, fill=Float32(0))
    # OOB_RAISE: the binding reads the out-of-bounds word at res[n]
    var raise_oob = len(ip) > 1 and Int(ip[1]) == OOB_RAISE
    # lane w1041: a negative `res` is THE FOLD X WORD of a hand-off slot (core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT);
    # the word after the predictions has no place there: a flagged query is refused below (audit w1041a)
    var in_slot = Int(res) < 0
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
    var dk = ctx.enqueue_create_buffer[DType.float32](n_thr + 4)
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    fold_x_fill(ctx, dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    ctx.enqueue_copy(dst_buf=dk, src_ptr=hk.unsafe_ptr())
    # check-only count (compiles to nothing by default): the knots ride the one upload that carries the
    # zero status words of this call, so there is no separate fitted copy to keep resident
    resident_upload_note(RUC_ISOTONIC, n_thr)
    # thresholds, bounds and status ride ONE upload; the kernel takes them as three views of it
    # (three pointers computed from one are refused as mutable aliases of each other)
    var dstat = dk.create_sub_buffer[DType.float32](status_at, 2)
    var dbnd = dk.create_sub_buffer[DType.float32](bounds_at, 2)
    var kp = dk.unsafe_ptr()
    comptime if TARGET_HAS_APPLE_GPU:
        # the whole isotonic predict as ONE guarded unit (x_linear/witness.mojo):
        # the launch rebuilds every word it writes from inputs it does not write
        var wit = Witness(ctx, _xg_blocks(n))
        var tries = 0
        while True:
            var nonce = wit.begin()
            var wo = 0
            ctx.enqueue_function[iso_predict_kernel](dx.unsafe_ptr(), kp, Int32(n), ip[0], ip[1], dbnd.unsafe_ptr(),
                                                     dout.unsafe_ptr(), dstat.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                                                     grid_dim=_xg_blocks(n), block_dim=XG_TPB)
            wo += _xg_blocks(n)
            if not in_slot:
                ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
            ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=dstat)
            if wit.ok(ctx, wo, "isotonic predict"):
                break
            tries += 1
            if tries >= WITNESS_TRIES:
                wit.fail()
        _ = wit^
    else:
        # witness_end compiles to nothing off Apple: the word pointer is never read
        ctx.enqueue_function[iso_predict_kernel](dx.unsafe_ptr(), kp, Int32(n), ip[0], ip[1], dbnd.unsafe_ptr(),
                                                 dout.unsafe_ptr(), dstat.unsafe_ptr(), IP(unsafe_from_address=Int(kp)),
                                                 Int32(0), Int32(0), grid_dim=_xg_blocks(n), block_dim=XG_TPB)
        if not in_slot:
            ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
        ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=dstat)
    if in_slot:
        fold_x_store_into(ctx, Int(res), dout, n)  # the predictions stay in the caller's slot; the call's one wait
    else:
        ctx.synchronize()
    var bad = hs[1] != Float32(0)
    var oob_word = hs[0]
    _ = hs^
    _ = hk^
    _ = dstat^
    _ = dbnd^
    _ = dx^
    _ = dk^
    _ = dout^
    if bad:
        raise Error("mojolearn: X contains NaN or infinity")
    if raise_oob and not in_slot:
        st(res, n, oob_word)
    elif raise_oob and oob_word != Float32(0):
        raise Error(ISO_OOB_REFUSAL)


def fit_device(
    algo: Int, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int,
    ip: List[Int32], fp: List[Float32], n_out: Int, n_fw: Int, n_iw: Int, res: FP,
) raises:
    # lane/neural-pass107: isotonic on the grid (the radix sort, the bounds,
    # the groups and PAVA on the grid; one thread a predicted query);
    # weighted fits too (cpu-gpu-cleanup c-linear)
    if algo == ALGO_ISOTONIC and n > 0:
        _iso_fit_grid(x, n_x, y, n_y, n, ip, fp, n_out, n_fw, n_iw, res)
        return
    if algo == ALGO_ISOTONIC_PREDICT and n > 0:
        _iso_predict_grid(x, n_x, y, n_y, n, ip, fp, res)
        return
    if algo == ALGO_GLM and n > 0:
        # lane w749a: solver='lbfgs' (the request's sixth int word; one compare a fit call) runs the device L-BFGS
        # over the GLM objective's kernels (x_linear/glm_lbfgs_grid.mojo); a request without the word, or with
        # GLM_SOLVER_NEWTON, runs the Newton-Cholesky grid exactly as before
        if len(ip) > GLM_IP_SOLVER and Int(ip[GLM_IP_SOLVER]) == GLM_SOLVER_LBFGS:
            glm_lbfgs_fit_grid(linear_ctx(), x, n_x, y, n_y, n, d, ip, fp, n_out, res)
            return
        _glm_fit_grid(x, n_x, y, n_y, n, d, ip, fp, n_out, res)
        return
    if algo == ALGO_RIDGE_KFOLD:
        _ridge_kfold_grid(x, n_x, y, n_y, n, d, ip, fp, res)
        return
    if algo == ALGO_QUANTILE and n > 0:
        # cgr-linear: QuantileRegressor's ADMM with every row pass on the grid
        # (x_linear/quantile_grid.mojo), no longer the one-block fit kernel
        quantile_fit_grid(linear_ctx(), x, n_x, y, n_y, n, d, ip, fp, n_out, res)
        return
    if algo == ALGO_QUANTILE_LP and n > 0:
        # lane w747a: QuantileRegressor by its linear program, built and solved on the device
        # (x_linear/quantile_lp_device.mojo; the solver words that name methods of scipy's linprog)
        quantile_lp_device(linear_ctx(), x, n_x, y, n_y, n, d, ip, fp, n_out, res)
        return
    if algo == ALGO_SGD and len(ip) > 12 and sgd_mb_on(sgd_batch(Int(ip[12]), Int(ip[0]), n), Int(ip[0]), Int(ip[3])):
        _sgd_mb_grid(x, n_x, y, n_y, n, d, ip, fp, n_out, res)
        return
    if algo == ALGO_SGD:
        _sgd_ps_grid(x, n_x, y, n_y, n, d, ip, fp, n_out, res)
        return
    if algo == ALGO_LARS and len(ip) > 5 and (Int(ip[5]) & LARS_GRAM) != 0:
        # lane w550-a3: lars_path_gram, the path from a given Gram (one compare per fit call)
        _lars_gram_device(linear_ctx(), x, n_x, y, n_y, d, ip, fp, n_out, n_fw, n_iw, res)
        return
    var ctx = linear_ctx()
    comptime if (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_ENETCV_GRID:  # lane fast-2-classical: NV/AMD fast too (core/classical_fast_nvamd.mojo)
        # LassoCV / ElasticNetCV with every row pass on the grid
        # (x_linear/enetcv_fast.mojo, lane/apple-fast-classical)
        # (the weighted fit, ip[7] = 1, takes the grid's weighted arm)
        # TOMBSTONE: MOJOLEARN_X_LINEAR_ENETCV_FAST (unmeasured run-time off-switch of the FAST Apple ElasticNetCV grid route; the route stays the only form) deleted 2026-12-02 by lane/owed-deletions; code recoverable at e148ad19ff.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_X_LINEAR_ENETCV_FAST.patch
        from x_linear.enetcv_fast import enetcv_fast
        # lane w550-a3: enet_path / lasso_path (ECV_IP_PATH) take the grid route below, which records the path
        if (algo == ALGO_ENETCV and n > 0
                and not (len(ip) > 7 and Int(ip[7]) != 0)
                and not (len(ip) > ECV_IP_PATH and Int(ip[ECV_IP_PATH]) != 0)
                # lane w742: a fit given a Gram matrix too, which records what decides about it
                and not (len(ip) > ECV_IP_GRAM and Int(ip[ECV_IP_GRAM]) != 0)):
            if enetcv_fast(ctx, x, n_x, y, n_y, n, d, ip, fp, n_out, res):
                return
    if algo == ALGO_LOGCV and n > 0:
        logcv_fit_grid(ctx, algo, x, n_x, y, n_y, n, d, ip, fp, n_out, n_fw, n_iw, res)
        return
    # HuberRegressor with the line search batched on the device
    # (x_linear/huber_fast.mojo, lane/apple-fast-robust recovered):
    # FAST + Apple only
    comptime if HUBER_DEVICE_LBFGS:
        from x_linear.huber_fast import huber_fit_fast
        if algo == ALGO_HUBER and n > 0:
            huber_fit_fast(ctx, x, n_x, y, n_y, n, d, ip, fp, n_out, res)
            return
    if algo == ALGO_HUBER and n > 0:
        huber_fit_grid(ctx, x, n_x, y, n_y, n, d, ip, fp, n_out, n_fw, n_iw, res)
        return
    if algo == ALGO_ENETCV and d > 0 and len(ip) >= 7:
        enetcv_fit_grid(ctx, x, n_x, y, n_y, n, d, ip, fp, n_out, res)
        return
    # cgr-linear: ARD and Ridge on their grid drivers; LARS and BayesianRidge
    # below; nothing runs on a one-block fit kernel any more
    if algo == ALGO_ARD and n > 0 and d > 0:
        ard_fit_grid(ctx, x, n_x, y, n_y, n, d, ip, fp, n_out, n_fw, n_iw, res)
        return
    if algo == ALGO_RIDGE and n > 0 and d > 0:
        _ridge_device(ctx, x, n_x, y, n_y, n, d, ip, fp, n_out, res)
        return
    if not ((algo == ALGO_LARS or algo == ALGO_BAYES) and n > 0 and d > 0):
        # no grid uploads X on this path: the binding's walk, so the
        # NaN refusal still comes first
        comptime if XLIN_IDN_DEV_FINITE:
            if Int(x) >= 0:  # a fold X word (core/fold_x_device.mojo) names a device slot: no host walk
                xlin_finite_host(x, n_x, "X")
            if Int(y) >= 0:  # (lane w1090f: y's slot was tested where it was lent)
                xlin_finite_host(y, n_y, "y")
        raise Error("x_linear: no device route for fit " + String(algo) + " at this shape")
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
    # BayesianRidge's compute_score flag word (x_linear/bayes_words.mojo BAYES_FP_WORDS, lane w520-s1a): a shorter
    # request (the checks' callers) is padded with 0 so the step kernels' fp[7] read stays in the buffer; once per fit
    var hfp = fp.copy()
    if algo == ALGO_BAYES:
        while len(hfp) < BAYES_FP_WORDS:  # small-loop(at most the one flag word)
            hfp.append(Float32(0))
    var dfp = ctx.enqueue_create_buffer[DType.float32](max(len(hfp), 1))
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n_out, 1))
    var dfw = ctx.enqueue_create_buffer[DType.float32](max(n_fw, 1))
    var diw = ctx.enqueue_create_buffer[DType.int32](max(n_iw, 1))
    var hip = ip.copy()
    comptime assert MOMENTS_GRID, "the moments grid's page must fit every GPU column"
    var grid_gram = algo == ALGO_LARS
    # lane/neural-pass87 (2026-10-01): BayesianRidge (unweighted) and ARD read
    # the same layout (xm at 0, G at d, ip[1] fit_intercept) and the same
    # centered Gram chains, which the team ran on ONE block (24,310 chains
    # of every row at 220 features over 256 threads).
    var bayes_like = algo == ALGO_BAYES and len(ip) > 2 and ip[2] == 0
    if bayes_like:
        grid_gram = True
    # LARS: the moments of [X | y] (means, Gram, X'y, y's mean) on the grid,
    # then the path on one block team (`lars_path_kernel`, which reads the
    # row count from ip[6])
    var lars_pre = algo == ALGO_LARS
    if algo == ALGO_LARS:
        while len(hip) < 7:
            hip.append(Int32(0))
        hip[6] = Int32(n)
    var fast_gram = False
    comptime if (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_XLINEAR_GRAM_ROUTES:  # lane fast-2-classical: NV/AMD fast too (core/classical_fast_nvamd.mojo)
        # x_linear/bayes.mojo `X_LINEAR_GRAM_SSE`: ip[5], the sse from the
        # normal equations (lane/apple-fast-classical)
        # TOMBSTONE: MOJOLEARN_X_LINEAR_GRAM_SSE (unmeasured run-time off-switch of the FAST Apple Gram SSE route; the route stays the only form) deleted 2026-12-02 by lane/owed-deletions; code recoverable at e148ad19ff.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_X_LINEAR_GRAM_SSE.patch
        if bayes_like:
            while len(hip) < 6:
                hip.append(Int32(0))
            hip[5] = Int32(1)
        # lane/apple-fast-gram: the shared grid Gram (x_linear/fast_gram.mojo,
        # row chunks across the grid) fills the words main's moments grid
        # fills on one block per tile pair (taxi's 16 features: ONE block);
        # `lars_path_kernel` reads the same words, so lars_pre is off.
        # (Ridge's switch lives in x_linear/ridge_grid.mojo `ridge_fit_grid`.)
        if algo == ALGO_LARS and d > 0 and n > 0:
            fast_gram = _lars_fast_gram()
            if fast_gram:
                grid_gram = False
                lars_pre = False
    # lane/apple-fast-kernel (2026-10-02), FAST on Apple only: the means, the
    # centered Gram, X'y from x_linear/fast_gram.mojo (the gram lane's shared
    # grid Gram, chunked tiles on the grid) instead of `xg_means_kernel` +
    # `xg_gram_kernel` (one serial million-row chain per cell) and the team's
    # own X'y / mean / variance passes on one block (after the 2026-10-02
    # merge: in place of main's moments grid, one block per 16-column tile
    # pair with one serial chain per cell, and main's `bayes_xty_kernel`; the
    # y partials stay main's). Taken under BAYES_CLS1_STATS (the KEPT
    # lane/apple-fast-gap-cls1 default); its own opt-in define
    # MOJOLEARN_KERNEL_FAST_BAYES_STATS and the Jacobi threshold arm
    # MOJOLEARN_KERNEL_FAST_BAYES_JACOBI were dropped (lane/apple-fast-kernel
    # @ 9e851777c).
    var kstats = False
    comptime if (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_C1_FAST_APPLE:  # lane fast-2-classical: NV/AMD fast too (core/classical_fast_nvamd.mojo)
        if bayes_like:
            # STATS: BayesianRidge (unweighted) on main's grid driver only;
            # ARD keeps main's moments grid (its X'y pass is the team's)
            # lane/apple-fast-gap-cls1: BAYES_CLS1_STATS (FAST + Apple default) turns the same path on
            if algo == ALGO_BAYES and n > 0 and d > 0 and BAYES_CLS1_STATS:
                kstats = True
                grid_gram = True
                hip[4] = Int32(1)
    var dip = ctx.enqueue_create_buffer[DType.int32](max(len(hip), 1))
    var dtw = ctx.enqueue_create_buffer[DType.float32](team_work(0, 3, 0))
    if n_x > 0:
        fold_x_fill(ctx, dx, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    if n_y > 0:
        # lane w550-a3a: y too may be a fold X word (a cross-validated form's split rows taken on the device); host
        # words are the one upload as before (`fold_x_fill`'s host branch is that copy)
        fold_x_fill(ctx, dy, Int(y), n_y)
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(ctx, dx, n_x, y, n_y)
    if algo == ALGO_LARS and len(fp) > LARS_FP_JITTER and fp[LARS_FP_JITTER] > 0:  # (0: a request with eps only)
        # lane w706: the noise on the uploaded targets, one launch per fit that asks for jitter, before the moments
        # read them (outside the witnessed unit: a rerun of the unit must not add it twice)
        ctx.enqueue_function[lars_jitter_kernel](
            dy.unsafe_ptr(), Int32(n), fp[LARS_FP_JITTER], ip[LARS_IP_SEED].cast[DType.uint32](),
            grid_dim=(n + LINEAR_TPB - 1) // LINEAR_TPB, block_dim=LINEAR_TPB,
        )
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at e7b27dab14.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
    if algo == ALGO_LOGCV and n > 0:
        # the StratifiedKFold ids from the device labels (x_linear/logcv_grid.mojo),
        # unless an explicit cv's fold ids came in y (ip[6] = 1)
        if not lcv_caller_folds(len(ip), Int(ip[6]) if len(ip) > 6 else 0):
            lcv_fold_ids_device(ctx.copy(), FP(unsafe_from_address=Int(dy.unsafe_ptr())), n, max(Int(ip[2]), 2), Int(ip[4]))
    if len(hip) > 0:
        ctx.enqueue_copy(dst_buf=dip, src_ptr=hip.unsafe_ptr())
    if len(hfp) > 0:
        ctx.enqueue_copy(dst_buf=dfp, src_ptr=hfp.unsafe_ptr())
    # lane/neural-pass131 (2026-10-02): the setup (zeroed scratch, the grid
    # Gram, then the prep or the whole one-block fit) runs under the Metal
    # completion witness (x_linear/witness.mojo) as ONE unit: the fit and the
    # prep work in place, so a cut launch reruns the unit from its zeros.
    var cells = d * (d + 1) // 2
    var rows_slice = n
    comptime if TARGET_HAS_APPLE_GPU:
        rows_slice = max(64, min(n, (XL_APPLE_SLICE_MACS // max(cells, 1)) // 64 * 64))
    var nslices = (n + rows_slice - 1) // rows_slice if n > 0 else 1
    var bayes_grid = False
    # unweighted, with the grid Gram: every row pass on grid kernels
    bayes_grid = algo == ALGO_BAYES and n > 0 and d > 0 and grid_gram
    # cgr-linear: a weighted BayesianRidge on the grid too (its statistics in
    # the blocked order, then the same eigen prep and iterations)
    var bayes_w = False
    bayes_w = algo == ALGO_BAYES and n > 0 and d > 0 and len(ip) > 2 and ip[2] != 0
    if bayes_w:
        bayes_grid = True
    # the row slices' ping-pong Gram, then (BayesianRidge on the grid) the eigh op's operands and scratch, which its
    # queued launches read until the status word's wait: G's copy, w, V, scratch (lane w697d: were buffers of the
    # setup loop's body, released with the solve still queued)
    var eig_at = max(d + d * d, 1) if grid_gram and nslices > 1 else 1
    eig_at = (eig_at + 63) // 64 * 64
    var eig_nn = (d * d + 63) // 64 * 64
    var eig_n = (d + 63) // 64 * 64
    var dgs = ctx.enqueue_create_buffer[DType.float32](
        eig_at + 2 * eig_nn + eig_n + eigh_op_dense_words(1, d) if bayes_grid else eig_at
    )
    # lane/apple-fast-kernel BAYES_STATS: unweighted BayesianRidge on the grid only
    kstats = kstats and bayes_grid and not bayes_w
    var ynb = fold_blocks(n)
    var prep_blocks = 2 * _xg_blocks(ynb) + _xg_blocks(d) + 1
    comptime if BAYES_CLS1_PARTS:
        prep_blocks = 2 * ynb + _xg_blocks(d) + 1
    if bayes_w:
        prep_blocks = 2 * _xg_blocks(ynb) + _xg_blocks(d * ynb) + _xg_blocks(d) + _xg_blocks((cells + d) * ynb) + _xg_blocks(cells + d) + 1
    var dwparts = ctx.enqueue_create_buffer[DType.float32](max(ynb, 1) if bayes_w else 1)
    var dmparts = ctx.enqueue_create_buffer[DType.float32](max(d * ynb, 1) if bayes_w else 1)
    var dgparts = ctx.enqueue_create_buffer[DType.float32](max((cells + d) * ynb, 1) if bayes_w else 1)
    var wit = Witness(ctx, max(max(_xg_blocks(max(cells, d)), 1) + 1, prep_blocks))
    var dstate = ctx.enqueue_create_buffer[DType.float32](C1_BAYES_STATE)
    var dyparts = ctx.enqueue_create_buffer[DType.float32](max(ynb, 1) if bayes_grid else 1)
    var dvparts = ctx.enqueue_create_buffer[DType.float32](max(ynb, 1) if bayes_grid else 1)
    # the eigh op's status word (BayesianRidge on the grid): read once after
    # the setup, so an unconverged solve is refused on every vendor; word 1
    # is the op's gate, always open (zeroed with the status)
    var deig = ctx.enqueue_create_buffer[DType.int32](2)
    var setup_tries = 0
    while True:
        dout.enqueue_fill(Float32(0))
        dfw.enqueue_fill(Float32(0))
        diw.enqueue_fill(Int32(0))
        dtw.enqueue_fill(Float32(0))
        deig.enqueue_fill(Int32(0))
        var good = True
        comptime if (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_XLINEAR_GRAM_ROUTES:  # lane fast-2-classical: NV/AMD fast too (core/classical_fast_nvamd.mojo)
            if fast_gram:
                # lane/apple-fast-gram: the shared grid Gram (row chunks x 32 x
                # 32 tiles, x_linear/fast_gram.mojo) fills the words the moments
                # grid would (lars_pre is off); it waits for its
                # own launches (unwitnessed), the witnessed fit follows
                var pfw = FP(unsafe_from_address=Int(dfw.unsafe_ptr()))
                var px = FP(unsafe_from_address=Int(dx.unsafe_ptr()))
                var py = FP(unsafe_from_address=Int(dy.unsafe_ptr()))
                # lars_fit's fw: xm 0 | G d | xty d + d*d | prev = 2d + d*d
                # holds the y mean (lars_fit zeroes it)
                var xty_o = d + d * d
                fast_gram_into(ctx, px, py, 0, n, d, 1, hip[1] != 0, pfw, pfw.unsafe_offset(xty_o + d), pfw.unsafe_offset(d), pfw.unsafe_offset(xty_o))
            elif kstats:
                # BayesianRidge on main's grid driver: xm at 0, G at d, X'y at
                # d + d*d; the y mean parked at the `old` offset (3d + 2d^2),
                # scratch until the first step (the driver's own y partials
                # give it ym). Waits for its own launches (unwitnessed); the
                # witnessed eig unit follows
                var pfw = FP(unsafe_from_address=Int(dfw.unsafe_ptr()))
                var px = FP(unsafe_from_address=Int(dx.unsafe_ptr()))
                var py = FP(unsafe_from_address=Int(dy.unsafe_ptr()))
                fast_gram_into(ctx, px, py, 0, n, d, 1, hip[1] != 0, pfw, pfw.unsafe_offset(3 * d + 2 * d * d), pfw.unsafe_offset(d), pfw.unsafe_offset(d + d * d))
        if lars_pre:
            # the blocked moments (lane/lars-grid-gram): the fw words (xm 0, G d, X'y
            # d + d*d, y's mean parked in prev = 2d + d*d) by the blocked
            # moments; fw is zero from the fill above, so without an intercept
            # the means (and y's mean) stay +0.0 and the Gram is uncentered
            var pfw = FP(unsafe_from_address=Int(dfw.unsafe_ptr()))
            var px = FP(unsafe_from_address=Int(dx.unsafe_ptr()))
            var py = FP(unsafe_from_address=Int(dy.unsafe_ptr()))
            var ym_o = 2 * d + d * d
            if hip[1] != 0:
                bm_column_mean(ctx, pfw, px, n, d)
                bm_column_mean(ctx, pfw.unsafe_offset(ym_o), py, n, 1)
            var leaf = contract_leaf_size(n)
            bm_centered_gram_panels(ctx, pfw.unsafe_offset(d), px, pfw, n, d, leaf)
            bm_centered_cross_panels(ctx, pfw.unsafe_offset(d + d * d), px, pfw, py, pfw.unsafe_offset(ym_o), n, d, leaf)
        elif kstats:
            pass
        elif grid_gram and bayes_like:
            # lane/neural-pass130: BayesianRidge / ARD's means and centered Gram
            # from the staged moments kernels (no Y columns), into the layout
            # `xg_gram_kernel` fills (xm at 0, G at d): the same chains, staged
            var tlb = mg_tiles(d, 0)
            ctx.enqueue_function[mg_means_kernel](
                dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(0), Int32(hip[1]), dfw.unsafe_ptr(),
                Int32(0), Int32(0), grid_dim=tlb, block_dim=MG_NT,
            )
            ctx.enqueue_function[mg_cross_kernel](
                dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(0), dfw.unsafe_ptr(),
                Int32(0), Int32(0), Int32(d), Int32(0), grid_dim=tlb * (tlb + 1) // 2, block_dim=MG_NT,
            )
        elif grid_gram:
            # The means then the centered Gram into fw[0, d + d*d), the layout
            # `lars_fit` reads (xm at 0, G at d); the team recomputes the means
            # itself (the same statements, the same values) and skips the Gram.
            var nonce = wit.begin()
            ctx.enqueue_function[xg_means_kernel](
                dx.unsafe_ptr(), Int32(n), Int32(d), Int32(hip[1]), dfw.unsafe_ptr(), wit.p(), Int32(0), nonce,
                grid_dim=_xg_blocks(d), block_dim=XG_TPB,
            )
            good = wit.ok(ctx, _xg_blocks(d), "means")
            # row slices ping-pong between fw and dgs so a rerun slice reads
            # what its predecessor wrote; the last one writes fw
            var si = 0
            var lo = 0
            while good and lo < n:
                var cnt = min(rows_slice, n - lo)
                var to_fw = (nslices - 1 - si) % 2 == 0
                var dst = dfw.unsafe_ptr() if to_fw else dgs.unsafe_ptr()
                var src = dgs.unsafe_ptr() if to_fw else dfw.unsafe_ptr()
                var t = 0
                while True:
                    var nc = wit.begin()
                    ctx.enqueue_function[xg_gram_kernel](
                        dx.unsafe_ptr(), Int32(n), Int32(d), dfw.unsafe_ptr(), Int32(lo), Int32(cnt),
                        FP(unsafe_from_address=Int(src)), FP(unsafe_from_address=Int(dst)), wit.p(), Int32(0), nc,
                        grid_dim=_xg_blocks(cells), block_dim=XG_TPB,
                    )
                    if wit.ok(ctx, _xg_blocks(cells), "Gram slice"):
                        break
                    t += 1
                    if t >= WITNESS_TRIES:
                        wit.fail()
                lo += cnt
                si += 1
        if good:
            var nonce = wit.begin()
            var units = 1
            if bayes_grid:
                # the prep's row passes on the grid (the target's blocked sum
                # and variance partials, X'y one column a thread), then its
                # d x d half on one block team
                var wo = 0
                if bayes_w:
                    ctx.enqueue_function[bayes_wparts_kernel](
                        dy.unsafe_ptr(), Int32(n), dyparts.unsafe_ptr(), dwparts.unsafe_ptr(),
                        wit.p(), Int32(wo), nonce, grid_dim=_xg_blocks(ynb), block_dim=XG_TPB,
                    )
                    wo += _xg_blocks(ynb)
                    ctx.enqueue_function[bayes_wvar_parts_kernel](
                        dy.unsafe_ptr(), Int32(n), dyparts.unsafe_ptr(), dwparts.unsafe_ptr(), dvparts.unsafe_ptr(),
                        dstate.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=_xg_blocks(ynb), block_dim=XG_TPB,
                    )
                    wo += _xg_blocks(ynb)
                    ctx.enqueue_function[bayes_wx_parts_kernel](
                        dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), dmparts.unsafe_ptr(),
                        wit.p(), Int32(wo), nonce, grid_dim=max(_xg_blocks(d * ynb), 1), block_dim=XG_TPB,
                    )
                    wo += max(_xg_blocks(d * ynb), 1)
                    ctx.enqueue_function[bayes_wmeans_kernel](
                        Int32(n), Int32(d), Int32(hip[1]), dmparts.unsafe_ptr(), dwparts.unsafe_ptr(), dfw.unsafe_ptr(),
                        wit.p(), Int32(wo), nonce, grid_dim=_xg_blocks(d), block_dim=XG_TPB,
                    )
                    wo += _xg_blocks(d)
                    ctx.enqueue_function[bayes_wgram_parts_kernel](
                        dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(hip[1]), dfw.unsafe_ptr(),
                        dyparts.unsafe_ptr(), dwparts.unsafe_ptr(), dgparts.unsafe_ptr(),
                        wit.p(), Int32(wo), nonce, grid_dim=max(_xg_blocks((cells + d) * ynb), 1), block_dim=XG_TPB,
                    )
                    wo += max(_xg_blocks((cells + d) * ynb), 1)
                    ctx.enqueue_function[bayes_wgram_fin_kernel](
                        Int32(n), Int32(d), dgparts.unsafe_ptr(), dfw.unsafe_ptr(),
                        wit.p(), Int32(wo), nonce, grid_dim=_xg_blocks(cells + d), block_dim=XG_TPB,
                    )
                    wo += _xg_blocks(cells + d)
                else:
                    var c1p = False
                    comptime if BAYES_CLS1_PARTS:
                        # lane/apple-fast-gap-cls1: a block per row block
                        c1p = True
                        ctx.enqueue_function[c1_sum_parts_kernel](
                            dy.unsafe_ptr(), Int32(n), dyparts.unsafe_ptr(), dstate.unsafe_ptr(), Int32(3),
                            wit.p(), Int32(wo), nonce, grid_dim=ynb, block_dim=C1_TPB,
                        )
                        wo += ynb
                        ctx.enqueue_function[c1_dev_parts_kernel](
                            dy.unsafe_ptr(), Int32(n), dyparts.unsafe_ptr(), dvparts.unsafe_ptr(),
                            wit.p(), Int32(wo), nonce, grid_dim=ynb, block_dim=C1_TPB,
                        )
                        wo += ynb
                    if not c1p:
                        ctx.enqueue_function[bayes_yparts_kernel](
                            dy.unsafe_ptr(), Int32(n), dyparts.unsafe_ptr(), dstate.unsafe_ptr(),
                            wit.p(), Int32(wo), nonce, grid_dim=_xg_blocks(ynb), block_dim=XG_TPB,
                        )
                        wo += _xg_blocks(ynb)
                        ctx.enqueue_function[bayes_yvar_parts_kernel](
                            dy.unsafe_ptr(), Int32(n), dyparts.unsafe_ptr(), dvparts.unsafe_ptr(),
                            wit.p(), Int32(wo), nonce, grid_dim=_xg_blocks(ynb), block_dim=XG_TPB,
                        )
                        wo += _xg_blocks(ynb)
                    if not kstats:
                        # BAYES_STATS: X'y came from the fast grid Gram
                        ctx.enqueue_function[bayes_xty_kernel](
                            dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(hip[1]), dfw.unsafe_ptr(),
                            dyparts.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=_xg_blocks(d), block_dim=XG_TPB,
                        )
                        wo += _xg_blocks(d)
                # lane n9b-device-svd-qr: G's eigendecomposition is the
                # executor op (`eigh_op_dense`, the round-robin Jacobi on a
                # copy of G; host column `eigh_op_dense_host`), then the
                # team's d x d half
                var dg = dgs.create_sub_buffer[DType.float32](eig_at, d * d)
                ctx.enqueue_copy(dst_buf=dg, src_buf=dfw.create_sub_buffer[DType.float32](d, d * d))
                var dew = dgs.create_sub_buffer[DType.float32](eig_at + eig_nn, d)
                var dev_v = dgs.create_sub_buffer[DType.float32](eig_at + eig_nn + eig_n, d * d)
                var estatus = deig.create_sub_buffer[DType.int32](0, 1)
                var egate = deig.create_sub_buffer[DType.int32](1, 1)
                eigh_op_dense(
                    ctx, egate, dg, dew, dev_v, estatus, 1, d,
                    FP(unsafe_from_address=Int(dgs.unsafe_ptr()) + 4 * (eig_at + 2 * eig_nn + eig_n)),
                )
                ctx.enqueue_function[bayes_eig_kernel](
                    dfw.unsafe_ptr(), dfp.unsafe_ptr(), dout.unsafe_ptr(), dip.unsafe_ptr(), Int32(d), Int32(ynb),
                    dyparts.unsafe_ptr(), dvparts.unsafe_ptr(), dtw.unsafe_ptr(), dstate.unsafe_ptr(),
                    dew.unsafe_ptr(), dev_v.unsafe_ptr(), deig.unsafe_ptr(),
                    wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=LINEAR_TPB,
                )
                units = wo + 1
            elif len(ip) > 5 and Int(ip[5]) >= LARS_FLOOR:
                # the flags a plain fit does not set: a given Gram matrix and X'y (lane w850) over the rows' own in the
                # path's work words, the host's `lars_fit`; then the form the least pivot asks for
                var given = n
                if (Int(ip[5]) & LARS_GIVEN_GRAM) != 0:
                    ctx.enqueue_copy(dst_buf=dfw.create_sub_buffer[DType.float32](d, d * d),
                                     src_buf=dy.create_sub_buffer[DType.float32](given, d * d))
                    given += d * d
                if (Int(ip[5]) & LARS_GIVEN_XTY) != 0:
                    ctx.enqueue_copy(dst_buf=dfw.create_sub_buffer[DType.float32](d + d * d, d),
                                     src_buf=dy.create_sub_buffer[DType.float32](given, d))
                if (Int(ip[5]) & LARS_FLOOR) != 0:
                    _lars_launch[True](ctx, dx, dy, d, dip, dfp, dout, dfw, diw, dtw, wit.p(), nonce)
                else:
                    _lars_launch[False](ctx, dx, dy, d, dip, dfp, dout, dfw, diw, dtw, wit.p(), nonce)
            else:
                _lars_launch[False](ctx, dx, dy, d, dip, dfp, dout, dfw, diw, dtw, wit.p(), nonce)
            good = wit.ok(ctx, units, "fit")
        if good:
            break
        setup_tries += 1
        if setup_tries >= WITNESS_TRIES:
            # Apple: an unconverged eigh withholds the witness on every try;
            # refuse it with the text every column raises, not the abort
            if bayes_grid and _bayes_eig_refused(ctx, deig):
                raise Error(BAYES_EIGH_REFUSAL)
            wit.fail()
    # lane m3-linalg-and-housekeeping (2026-11-09): NVIDIA and AMD (no
    # witness) went on with an unconverged eigendecomposition; one word read
    if bayes_grid and _bayes_eig_refused(ctx, deig):
        raise Error(BAYES_EIGH_REFUSAL)
    _ = deig^
    if bayes_grid:
        # releases the eigh op's words, drained by the status word's wait above, before the iterations make theirs
        # (lane w697f: held to the end of the fit they raised its peak)
        dgs = dyparts
        var drows = ctx.enqueue_create_buffer[DType.float32](n)
        var dparts = ctx.enqueue_create_buffer[DType.float32](max(fold_blocks(n), 1))
        var hst = List[Float32](length=C1_BAYES_STATE, fill=Float32(0))
        # lane/apple-fast-gap-cls1 BAYES_CLS1_PARTS: the iteration's partials
        # a block per row block (unweighted fits)
        var c1parts = False
        comptime if BAYES_CLS1_PARTS:
            c1parts = Int(hip[2]) == 0 if len(hip) > 2 else True
        var pblocks = fold_blocks(n) if c1parts else _xg_blocks(fold_blocks(n))
        var wit2 = Witness(ctx, max(_xg_blocks(n) + pblocks, _xg_blocks(d)) + 1)
        var max_iter = Int(hip[0])
        var sw = Int(hip[2]) if len(hip) > 2 else 0
        var gram_sse = False
        comptime if (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_XLINEAR_GRAM_ROUTES:  # lane fast-2-classical: NV/AMD fast too (core/classical_fast_nvamd.mojo)
            gram_sse = sw == 0 and len(hip) > 5 and Int(hip[5]) != 0
        # FAST on Apple, the default (lane/apple-fast-bayes; `_GUARD_OFF` turns it off):
        # the Gram sse guarded by a reference row pass (`bayes_step_guard_kernel`)
        # takes over gram_sse (no yy pass, no `bayes_step_gram_kernel`); n >= d
        # for z0 in the sse scratch
        var guard = False
        comptime if BAYES_GRID_GUARD:
            guard = gram_sse and n >= d
            if guard:
                gram_sse = False
        if gram_sse:
            # FAST on Apple: yy once on the grid (`bayes_step_gram_kernel`)
            var tr = 0
            while True:
                var nonce = wit2.begin()
                ctx.enqueue_function[bayes_yy_parts_kernel](
                    dy.unsafe_ptr(), Int32(n), dstate.unsafe_ptr(), dparts.unsafe_ptr(),
                    wit2.p(), Int32(0), nonce, grid_dim=_xg_blocks(fold_blocks(n)), block_dim=XG_TPB,
                )
                if wit2.ok(ctx, _xg_blocks(fold_blocks(n)), "Bayes yy"):
                    break
                tr += 1
                if tr >= WITNESS_TRIES:
                    wit2.fail()
        var iters = 0
        var dev_iters = False
        comptime if BAYES_CLS1_BATCH:
            if guard:
                # lane/apple-fast-gap-cls1: C1_BATCH guarded iterations per
                # witness check; the row pass, the step and the count gate on
                # the device's state words; one synchronize per batch (the
                # state read rides on the witness wait). A cut launch raises
                # (the step updates in place), as a cut step does on main.
                var g_r = _xg_blocks(n)
                var g_p = fold_blocks(n)
                var per = g_r + g_p + 1
                var wit3 = Witness(ctx, C1_BATCH * per + 1)
                ctx.enqueue_function[c1_bayes_state_init_kernel](dstate.unsafe_ptr(), grid_dim=1, block_dim=1)
                var done_it = 0
                while done_it < max_iter:
                    var nbt = min(C1_BATCH, max_iter - done_it)
                    var nc = wit3.begin()
                    var wo = 0
                    for _b in range(nbt):
                        ctx.enqueue_function[c1_bayes_resid_kernel](
                            dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), dfw.unsafe_ptr(), dout.unsafe_ptr(),
                            dstate.unsafe_ptr(), drows.unsafe_ptr(), wit3.p(), Int32(wo), nc,
                            grid_dim=g_r, block_dim=XG_TPB,
                        )
                        wo += g_r
                        ctx.enqueue_function[c1_sq_parts_kernel](
                            drows.unsafe_ptr(), Int32(n), dstate.unsafe_ptr(), Int32(5), Int32(6), Int32(0),
                            dparts.unsafe_ptr(), wit3.p(), Int32(wo), nc, grid_dim=g_p, block_dim=C1_TPB,
                        )
                        wo += g_p
                        ctx.enqueue_function[c1_bayes_step_kernel](
                            dfw.unsafe_ptr(), dout.unsafe_ptr(), dfp.unsafe_ptr(), Int32(d), Int32(ynb), dparts.unsafe_ptr(),
                            dstate.unsafe_ptr(), wit3.p(), Int32(wo), nc, grid_dim=1, block_dim=1,
                        )
                        wo += 1
                    ctx.enqueue_copy(dst_ptr=hst.unsafe_ptr(), src_buf=dstate.create_sub_buffer[DType.float32](0, 8))
                    if not wit3.ok(ctx, wo, "Bayes batch"):
                        wit3.fail()
                    done_it += nbt
                    if hst[5] != Float32(0):
                        break
                _ = wit3^
                dev_iters = True
                max_iter = 0  # the loops below ran here
        comptime if BAYES_GRID_GUARD:
            if guard and not dev_iters:
                # the first iteration makes the row pass (no reference yet);
                # after each step the stop word's read also brings the verdict
                # on the next iteration's Gram sse (state[6])
                var fresh = True
                for it in range(max_iter):
                    iters = it + 1
                    if fresh:
                        var tr = 0
                        while True:
                            var nonce = wit2.begin()
                            ctx.enqueue_function[bayes_resid_kernel](
                                dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), dfw.unsafe_ptr(), dout.unsafe_ptr(),
                                dstate.unsafe_ptr(), drows.unsafe_ptr(), wit2.p(), Int32(0), nonce,
                                grid_dim=_xg_blocks(n), block_dim=XG_TPB,
                            )
                            if c1parts:
                                ctx.enqueue_function[c1_sq_parts_kernel](
                                    drows.unsafe_ptr(), Int32(n), dstate.unsafe_ptr(), Int32(-1), Int32(0), Int32(0),
                                    dparts.unsafe_ptr(), wit2.p(), Int32(_xg_blocks(n)), nonce,
                                    grid_dim=fold_blocks(n), block_dim=C1_TPB,
                                )
                            else:
                                ctx.enqueue_function[bayes_part_kernel](
                                    drows.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(sw), dparts.unsafe_ptr(),
                                    dstate.unsafe_ptr(), wit2.p(), Int32(_xg_blocks(n)), nonce,
                                    grid_dim=_xg_blocks(fold_blocks(n)), block_dim=XG_TPB,
                                )
                            if wit2.ok(ctx, _xg_blocks(n) + pblocks, "Bayes residuals"):
                                break
                            tr += 1
                            if tr >= WITNESS_TRIES:
                                wit2.fail()
                    var ng = wit2.begin()
                    ctx.enqueue_function[bayes_step_guard_kernel](
                        dfw.unsafe_ptr(), dout.unsafe_ptr(), dfp.unsafe_ptr(), Int32(d), Int32(ynb), dparts.unsafe_ptr(),
                        dstate.unsafe_ptr(), Int32(it), Int32(1 if fresh else 0), wit2.p(), Int32(0), ng,
                        grid_dim=1, block_dim=1,
                    )
                    if not wit2.ok(ctx, 1, "Bayes step"):
                        wit2.fail()
                    ctx.enqueue_copy(dst_ptr=hst.unsafe_ptr(), src_buf=dstate)
                    ctx.synchronize()
                    if hst[5] != Float32(0):
                        break
                    fresh = hst[6] == Float32(0)
                max_iter = 0  # the loop below ran here
        var bayes_read = BAYES_IDN_READ
        comptime if TARGET_HAS_APPLE_GPU:
            bayes_read = 1
        for it in range(max_iter):
            iters = it + 1
            if gram_sse:
                var ng = wit2.begin()
                ctx.enqueue_function[bayes_step_gram_kernel](
                    dfw.unsafe_ptr(), dout.unsafe_ptr(), dfp.unsafe_ptr(), Int32(d), Int32(ynb), dparts.unsafe_ptr(),
                    dstate.unsafe_ptr(), Int32(it), wit2.p(), Int32(0), ng, grid_dim=1, block_dim=1,
                )
                if not wit2.ok(ctx, 1, "Bayes step"):
                    wit2.fail()
                ctx.enqueue_copy(dst_ptr=hst.unsafe_ptr(), src_buf=dstate)
                ctx.synchronize()
                if hst[5] != Float32(0):
                    break
                continue
            # the residuals and partials rebuild from the coefficients: rerun
            # on a cut; the step updates in place: a cut raises
            var tr = 0
            while True:
                var nonce = wit2.begin()
                ctx.enqueue_function[bayes_resid_kernel](
                    dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), dfw.unsafe_ptr(), dout.unsafe_ptr(),
                    dstate.unsafe_ptr(), drows.unsafe_ptr(), wit2.p(), Int32(0), nonce,
                    grid_dim=_xg_blocks(n), block_dim=XG_TPB,
                )
                if c1parts:
                    ctx.enqueue_function[c1_sq_parts_kernel](
                        drows.unsafe_ptr(), Int32(n), dstate.unsafe_ptr(), Int32(-1), Int32(0), Int32(0),
                        dparts.unsafe_ptr(), wit2.p(), Int32(_xg_blocks(n)), nonce,
                        grid_dim=fold_blocks(n), block_dim=C1_TPB,
                    )
                else:
                    ctx.enqueue_function[bayes_part_kernel](
                        drows.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(sw), dparts.unsafe_ptr(),
                        dstate.unsafe_ptr(), wit2.p(), Int32(_xg_blocks(n)), nonce,
                        grid_dim=_xg_blocks(fold_blocks(n)), block_dim=XG_TPB,
                    )
                if wit2.ok(ctx, _xg_blocks(n) + pblocks, "Bayes residuals"):
                    break
                tr += 1
                if tr >= WITNESS_TRIES:
                    wit2.fail()
            var ns = wit2.begin()
            ctx.enqueue_function[bayes_step_kernel](
                dfw.unsafe_ptr(), dout.unsafe_ptr(), dfp.unsafe_ptr(), Int32(d), Int32(ynb), dparts.unsafe_ptr(),
                dstate.unsafe_ptr(), Int32(it), wit2.p(), Int32(0), ns, grid_dim=1, block_dim=1,
            )
            ctx.enqueue_function[bayes_coef_kernel](
                dfw.unsafe_ptr(), dout.unsafe_ptr(), Int32(d), dstate.unsafe_ptr(), wit2.p(), Int32(1), ns,
                grid_dim=_xg_blocks(d), block_dim=XG_TPB,
            )
            if not wit2.ok(ctx, 1 + _xg_blocks(d), "Bayes step"):
                wit2.fail()
            # lane n2-cd-qn-glm-loops: the stop word and the count come home
            # once per `bayes_read` iterations; the kernels of an iteration
            # queued after the stop write nothing (state[5] gates them), so
            # the fit ends at the same step with the same words. Apple reads
            # every iteration (its witness reruns a cut iteration).
            if (it + 1) % bayes_read == 0 or it + 1 == max_iter:
                ctx.enqueue_copy(dst_ptr=hst.unsafe_ptr(), src_buf=dstate)
                ctx.synchronize()
                if hst[5] != Float32(0):
                    iters = Int(hst[8])
                    break
        if len(hfp) > BAYES_FP_WORDS - 1 and hfp[BAYES_FP_WORDS - 1] != Float32(0):
            # compute_score's final entry (lane w520-s1a; the host's `bayes_ridge_fit` tail): the stop word reopened,
            # one residual pass of the final coefficients, then the score on one thread; only when asked
            ctx.enqueue_function[bayes_score_open_kernel](dstate.unsafe_ptr(), grid_dim=1, block_dim=1)
            var tr = 0
            while True:
                var nonce = wit2.begin()
                ctx.enqueue_function[bayes_resid_kernel](
                    dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), dfw.unsafe_ptr(), dout.unsafe_ptr(),
                    dstate.unsafe_ptr(), drows.unsafe_ptr(), wit2.p(), Int32(0), nonce,
                    grid_dim=_xg_blocks(n), block_dim=XG_TPB,
                )
                if c1parts:
                    ctx.enqueue_function[c1_sq_parts_kernel](
                        drows.unsafe_ptr(), Int32(n), dstate.unsafe_ptr(), Int32(-1), Int32(0), Int32(0),
                        dparts.unsafe_ptr(), wit2.p(), Int32(_xg_blocks(n)), nonce,
                        grid_dim=fold_blocks(n), block_dim=C1_TPB,
                    )
                else:
                    ctx.enqueue_function[bayes_part_kernel](
                        drows.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(sw), dparts.unsafe_ptr(),
                        dstate.unsafe_ptr(), wit2.p(), Int32(_xg_blocks(n)), nonce,
                        grid_dim=_xg_blocks(fold_blocks(n)), block_dim=XG_TPB,
                    )
                if wit2.ok(ctx, _xg_blocks(n) + pblocks, "Bayes final residuals"):
                    break
                tr += 1
                if tr >= WITNESS_TRIES:
                    wit2.fail()
            var nsc = wit2.begin()
            ctx.enqueue_function[bayes_score_final_kernel](
                dfw.unsafe_ptr(), dout.unsafe_ptr(), dfp.unsafe_ptr(), Int32(d), Int32(ynb), dparts.unsafe_ptr(),
                dstate.unsafe_ptr(), Int32(-1 if dev_iters else iters), wit2.p(), Int32(0), nsc,
                grid_dim=1, block_dim=1,
            )
            if not wit2.ok(ctx, 1, "Bayes final score"):
                wit2.fail()
        var nf = wit2.begin()
        if dev_iters:
            ctx.enqueue_function[c1_bayes_finish_kernel](
                dfw.unsafe_ptr(), dout.unsafe_ptr(), Int32(d), Int32(hip[1]), dstate.unsafe_ptr(),
                wit2.p(), Int32(0), nf, grid_dim=1, block_dim=1,
            )
        else:
            ctx.enqueue_function[bayes_finish_kernel](
                dfw.unsafe_ptr(), dout.unsafe_ptr(), Int32(d), Int32(hip[1]), dstate.unsafe_ptr(), Int32(iters),
                wit2.p(), Int32(0), nf, grid_dim=1, block_dim=1,
            )
        var nfin = 1
        if n_out >= bayes_out_words(d):
            # lane mf-iterimp2: the posterior factor (V, ev) and X_offset_, an
            # O(d^2) copy of the words the fit holds, one block's threads
            ctx.enqueue_function[bayes_posterior_kernel](
                dfw.unsafe_ptr(), dout.unsafe_ptr(), Int32(d), Int32(hip[1]), wit2.p(), Int32(1), nf,
                grid_dim=1, block_dim=LINEAR_TPB,
            )
            nfin = 2
        if not wit2.ok(ctx, nfin, "Bayes finish"):
            wit2.fail()
        ctx.synchronize()
        _ = wit2^
        _ = drows^
        _ = dparts^
        _ = hst^
    if n_out > 0:
        ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
    ctx.synchronize()
    _ = hip^
    _ = hfp^
    _ = dx^
    _ = dy^
    _ = dip^
    _ = dfp^
    _ = dout^
    _ = dfw^
    _ = diw^
    _ = dtw^
    _ = dgs^
    _ = dstate^
    _ = dyparts^
    _ = dvparts^
    _ = dwparts^
    _ = dmparts^
    _ = dgparts^
    _ = wit^
    _ = ctx^


def decision_codes_kernel(s: FP, n: Int32, k: Int32, strict: Int32, below: Int32, above: Int32, codes: IP):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        codes.unsafe_store(i, decision_code_row(s, i, Int(k), Int(strict), Int(below), Int(above)))


# TOMBSTONE: MOJOLEARN_XLINEAR_FAST_WB_RESIDENT (its constant, the resident slot and struct, and the resident branch of
# _decision_wb: the fitted weight block of the last decision call kept on the device with a host copy of its words, a
# call with the same bits taking it after one compare; NOISE, A/B round 2 NVIDIA L40S, wheel 0c68d6cd27, job
# nvc-ab-20261119T154232Z-0642a5, digests and quality equal on 28 cells: of the 18 pairs whose two cells ran on one
# NUMA node, fits 0.98-1.01 and predicts 0.94-1.20 with three slower, huber istella 5.68 -> 6.79 ms, sgd-clf taxi
# 1.09 -> 1.24, bayesian-ridge taxi 0.755 -> 0.788, medians of 20) deleted 2026-11-19 by lane/fx-verdicts4; code
# recoverable at 8f3f639b13.
# Restore: git apply experiments/removed/MOJOLEARN_XLINEAR_FAST_WB_RESIDENT.patch; record in docs/TOMBSTONES.md.
def _decision_wb(ctx: DeviceContext, wb: FP, count: Int) raises -> DeviceBuffer[DType.float32]:
    """The weight block `wb[0:count]` on the device for one decision entry:
    a new buffer and one queued copy that reads `wb` until the entry's wait.
    Call site: once per decision entry, no loop reaches it."""
    var dwb = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_copy(dst_buf=dwb, src_ptr=wb)
    resident_upload_note(RUC_X_LINEAR, count)  # check-only count (compiles to nothing by default)
    return dwb^


def _decision_status(ctx: DeviceContext, dx: DeviceBuffer[DType.float32], count: Int, status: Int) raises -> DeviceBuffer[DType.int32]:
    """The deferred finite test of a decision entry's X (lane
    a1b-doors-opt-in-trees-linear; core/admitted_finite_status.mojo): over
    the words the entry just uploaded, one grid-stride kernel into the
    device word returned here. `status` is the host address of one int32
    word, 0 when the door tested X itself; `_decision_status_home` copies
    the word there, AFTER the entry's result copy (the status rides home
    with the result, one drain per predict)."""
    var dstat = ctx.enqueue_create_buffer[DType.int32](1)
    if status != 0:
        enqueue_finite_word(ctx, dx.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), count, dstat, 0)
    return dstat^


def _decision_status_home(ctx: DeviceContext, mut dstat: DeviceBuffer[DType.int32], status: Int) raises:
    """Copy the finite status word to the door's host word, enqueued last.
    Lane fable-perf-classical-0855 (2026-11-13): this copy was enqueued
    BEFORE the decision kernel. `status` is a pageable host word (the
    door's int32 array), and a device-to-host copy into pageable memory
    returns only once it has completed (CUDA's cuMemcpyDtoHAsync rule), so
    every predict drained the stream twice: once here, once for the
    result. The owed measurement of candidate 4c2340386abc on an L40S
    (~/mojolearn-evidence/measure-candidate/nv-results-4c2340386abc,
    OWED-SUMMARY-nvidia.txt) had algos/ard/taxi infer Xq 1.20 -> 1.43 ms
    against 0.8.66, which tested nothing; 0.8.66 is the only prior for the
    row. Same words: the word is read after the entry's synchronisation."""
    if status != 0:
        ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=status), src_buf=dstat)


def decision_codes_device(
    x: FP, wb: FP, n: Int, d: Int, k: Int, link: Int, strict: Int, below: Int, above: Int, codes: IP,
    status: Int = 0,
) raises:
    """`decision_device`'s block, then each row's class code on the device
    (`decision_code_row`); only the n int32 codes come down."""
    var ctx = linear_ctx()
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n * k, 1))
    var dc = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var dwb = _decision_wb(ctx, wb, k * (d + 1))
    var dstat = _decision_status(ctx, dx, n * d, status)
    if n > 0:
        ctx.enqueue_function[decision_kernel](
            dx.unsafe_ptr(), dwb.unsafe_ptr(), Int32(n), Int32(d), Int32(k), Int32(link), dout.unsafe_ptr(),
            grid_dim=(n * k + 127) // 128, block_dim=128,
        )
        ctx.enqueue_function[decision_codes_kernel](
            dout.unsafe_ptr(), Int32(n), Int32(k), Int32(strict), Int32(below), Int32(above), dc.unsafe_ptr(),
            grid_dim=(n + 127) // 128, block_dim=128,
        )
        if Int(codes) < 0:  # (lane w708c) the codes stay in the slot the word names (THE FOLD X WORD)
            fold_x_store_into(ctx, Int(codes), dc.create_sub_buffer[DType.float32](0, n), n)
        else:
            ctx.enqueue_copy(dst_ptr=codes, src_buf=dc.create_sub_buffer[DType.int32](0, n))
    _decision_status_home(ctx, dstat, status)
    ctx.synchronize()
    _ = dstat^
    _ = dx^
    _ = dwb^
    _ = dout^
    _ = dc^
    _ = ctx^


def block_codes_device(s: FP, n: Int, k: Int, strict: Int, below: Int, above: Int, codes: IP) raises:
    """XL_OP_BLOCK_CODES (lane w708c): `decision_codes_device`'s second half over a decision block s (n x k) the caller
    holds: s (host words, or a fold X word) up, each row's code (`decision_code_row`), the n int32 codes home, or into
    the slot a negative `codes` word names."""
    if n < 1:
        return
    var ctx = linear_ctx()
    var ds = ctx.enqueue_create_buffer[DType.float32](n * k)
    var dc = ctx.enqueue_create_buffer[DType.int32](n)
    fold_x_fill(ctx, ds, Int(s), n * k)
    ctx.enqueue_function[decision_codes_kernel](
        ds.unsafe_ptr(), Int32(n), Int32(k), Int32(strict), Int32(below), Int32(above), dc.unsafe_ptr(),
        grid_dim=(n + 127) // 128, block_dim=128,
    )
    if Int(codes) < 0:
        fold_x_store_into(ctx, Int(codes), dc.create_sub_buffer[DType.float32](0, n), n)
    else:
        ctx.enqueue_copy(dst_ptr=codes, src_buf=dc)
    ctx.synchronize()
    _ = ds^
    _ = dc^
    _ = ctx^


def decision_rows_device(x: FP, wb: FP, n: Int, d: Int, k: Int, link: Int, rows_mode: Int, res: FP,
                         status: Int = 0) raises:
    """`decision_device`'s block, then `py2mojo_rows` mode `rows_mode`
    (ROWS_SGD_PROBA or ROWS_LRCV_PROBA, float32 in and out) on the scores
    while they are on the device; only the n x max(k, 2) float32
    probabilities come down. The same two kernels on the same words as
    `x_linear_decision` followed by `py2mojo_rows`."""
    # ne2-g-linear (N362): SGDClassifier / LogisticRegressionCV predict_proba
    # was two crossings with the (n, k) scores downloaded and uploaded again.
    if rows_mode != ROWS_SGD_PROBA and rows_mode != ROWS_LRCV_PROBA:
        raise Error("x_linear_decision_rows: rows mode must be SGD_PROBA or LRCV_PROBA")
    var ctx = linear_ctx()
    var n_res = n * (2 if k == 1 else k)
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n * k, 1))
    var dres = ctx.enqueue_create_buffer[DType.float32](max(n_res, 1))
    var d_s64 = ctx.enqueue_create_buffer[DType.uint64](1)
    var d_d64 = ctx.enqueue_create_buffer[DType.uint64](1)
    var d_s2 = ctx.enqueue_create_buffer[DType.float32](1)
    var d_d8 = ctx.enqueue_create_buffer[DType.uint8](1)
    var dwb = _decision_wb(ctx, wb, k * (d + 1))
    var dstat = _decision_status(ctx, dx, n * d, status)
    if n > 0:
        ctx.enqueue_function[decision_kernel](
            dx.unsafe_ptr(), dwb.unsafe_ptr(), Int32(n), Int32(d), Int32(k), Int32(link), dout.unsafe_ptr(),
            grid_dim=(n * k + 127) // 128, block_dim=128,
        )
        var blocks = max(1, min(ROWS_MAX_BLOCKS, (n + ROWS_TPB - 1) // ROWS_TPB))
        ctx.enqueue_function[rows_kernel](
            Int32(rows_mode), dout.unsafe_ptr(), d_s64.unsafe_ptr(), Int32(k), Int64(n),
            dres.unsafe_ptr(), d_d64.unsafe_ptr(), d_s2.unsafe_ptr(), UInt64(0), d_d8.unsafe_ptr(),
            grid_dim=blocks, block_dim=ROWS_TPB,
        )
        if Int(res) < 0:  # (lane w1041) the probabilities stay in the slot the word names, as `decision_device`'s block
            fold_x_store_into(ctx, Int(res), dres, n_res)
        else:
            ctx.enqueue_copy(dst_ptr=res, src_buf=dres.create_sub_buffer[DType.float32](0, n_res))
    _decision_status_home(ctx, dstat, status)
    ctx.synchronize()
    _ = dstat^
    _ = dx^
    _ = dwb^
    _ = dout^
    _ = dres^
    _ = d_s64^
    _ = d_d64^
    _ = d_s2^
    _ = d_d8^
    _ = ctx^


def decision_huber_out_device(
    x: FP, wb: FP, n: Int, d: Int, link: Int, y: FP, thr: Float64, flags: MutPointer[UInt8, MutAnyOrigin],
) raises:
    """HuberRegressor.outliers_ in one device session: `decision_device`'s
    one-target block on the training rows, then `py2mojo_rows`
    ROWS_HUBER_OUT (|y - pred| > thr in binary64) on the prediction while it
    is on the device; only the n uint8 flags come down."""
    # ne2-g-linear (N302): was x_linear_decision (pred downloaded) then
    # py2mojo_rows (y and pred uploaded again); the same two kernels' words.
    var ctx = linear_ctx()
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dpred = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var dflags = ctx.enqueue_create_buffer[DType.uint8](max(n, 1))
    var d_s64 = ctx.enqueue_create_buffer[DType.uint64](1)
    var d_d32 = ctx.enqueue_create_buffer[DType.float32](1)
    var d_d64 = ctx.enqueue_create_buffer[DType.uint64](1)
    var dwb = _decision_wb(ctx, wb, d + 1)
    if n > 0:
        fold_x_fill(ctx, dy, Int(y), n)  # (lane w1090f) host words as before, or the fit's targets in a slot
        ctx.enqueue_function[decision_kernel](
            dx.unsafe_ptr(), dwb.unsafe_ptr(), Int32(n), Int32(d), Int32(1), Int32(link), dpred.unsafe_ptr(),
            grid_dim=(n + 127) // 128, block_dim=128,
        )
        var blocks = max(1, min(ROWS_MAX_BLOCKS, (n + ROWS_TPB - 1) // ROWS_TPB))
        ctx.enqueue_function[rows_kernel](
            Int32(ROWS_HUBER_OUT), dy.unsafe_ptr(), d_s64.unsafe_ptr(), Int32(1), Int64(n),
            d_d32.unsafe_ptr(), d_d64.unsafe_ptr(), dpred.unsafe_ptr(), bitcast[DType.uint64](thr), dflags.unsafe_ptr(),
            grid_dim=blocks, block_dim=ROWS_TPB,
        )
        ctx.enqueue_copy(dst_ptr=flags, src_buf=dflags.create_sub_buffer[DType.uint8](0, n))
    ctx.synchronize()
    _ = dx^
    _ = dwb^
    _ = dpred^
    _ = dy^
    _ = dflags^
    _ = d_s64^
    _ = d_d32^
    _ = d_d64^
    _ = ctx^


def bayes_std_kernel(x: FP, sm: FP, ev: FP, offset: FP, cols: IP, n: Int32, d: Int32, dk: Int32, has_cols: Int32,
                     form: Int32, alpha: Float32, lam: Float32, res: FP):
    """Thread i: row i's predictive standard deviation (x_linear/bayes.mojo
    `bayes_factor_std_row` for BayesianRidge's factor, `ard_std_row` for
    ARDRegression's sigma_: the host column's bodies and words)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        if form != 0:
            res.unsafe_store(i, bayes_factor_std_row(x, i, Int(d), sm, ev, offset, alpha, lam))
        else:
            res.unsafe_store(i, ard_std_row(x, i, Int(d), sm, Int(dk), offset, cols, has_cols != 0, alpha))


def bayes_std_device(x: FP, sm: FP, ev: FP, offset: FP, cols_addr: Int, n: Int, d: Int, dk: Int, form: Int,
                     alpha: Float32, lam: Float32, res: FP) raises:
    """XL_OP_BAYES_STD on the device (lane mf-iterimp2): X, the factor (V,
    ev) or sigma_, X_offset_ and the kept columns up, one thread a row, the
    n words home."""
    var ctx = linear_ctx()
    var dx = xl_words_there(ctx, Int(x), n * d)
    var ds = ctx.enqueue_create_buffer[DType.float32](max(dk * dk, 1))
    var dev = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    var doff = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    var dc = ctx.enqueue_create_buffer[DType.int32](max(dk, 1))
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    if dk > 0:
        ctx.enqueue_copy(dst_buf=ds, src_ptr=sm)
    if form != 0 and d > 0:
        ctx.enqueue_copy(dst_buf=dev, src_ptr=ev)
    if d > 0:
        ctx.enqueue_copy(dst_buf=doff, src_ptr=offset)
    var has_cols = 1 if cols_addr != 0 else 0
    if has_cols != 0 and dk > 0:
        ctx.enqueue_copy(dst_buf=dc, src_ptr=IP(unsafe_from_address=cols_addr))
    if n > 0:
        ctx.enqueue_function[bayes_std_kernel](
            dx.unsafe_ptr(), ds.unsafe_ptr(), dev.unsafe_ptr(), doff.unsafe_ptr(), dc.unsafe_ptr(), Int32(n),
            Int32(d), Int32(dk), Int32(has_cols), Int32(form), alpha, lam, dout.unsafe_ptr(),
            grid_dim=(n + 127) // 128, block_dim=128,
        )
        ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
    ctx.synchronize()
    _ = dx^
    _ = ds^
    _ = dev^
    _ = doff^
    _ = dc^
    _ = dout^
    _ = ctx^


def decision_device(x: FP, wb: FP, n: Int, d: Int, k: Int, link: Int, res: FP, status: Int = 0) raises:
    var ctx = linear_ctx()
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n * k, 1))
    var dwb = _decision_wb(ctx, wb, k * (d + 1))
    var dstat = _decision_status(ctx, dx, n * d, status)
    var total = n * k
    if total > 0:
        ctx.enqueue_function[decision_kernel](
            dx.unsafe_ptr(), dwb.unsafe_ptr(), Int32(n), Int32(d), Int32(k), Int32(link), dout.unsafe_ptr(),
            grid_dim=(total + 127) // 128, block_dim=128,
        )
        if Int(res) < 0:  # (lane w708c) the block stays in the slot the word names (THE FOLD X WORD)
            fold_x_store_into(ctx, Int(res), dout, total)
        else:
            ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
    _decision_status_home(ctx, dstat, status)
    ctx.synchronize()
    _ = dstat^
    _ = dx^
    _ = dwb^
    _ = dout^
    _ = ctx^


# ------------------------------------------------ the row sums of the cross-validated forms (lane w550-a3a)
# XL_OP_RESIDUE, XL_OP_HITS, XL_OP_CODED_XTY on the device: the bodies of x_linear/path_sums.mojo as kernels, the host
# column (x_linear/x_linear_host_impl.mojo) loops the same bodies; only the sums (2k words, one count, cols x d words)
# come home. X, y and the truth codes are host words or fold X words (`fold_x_fill`: a GPU column's resident rows).

comptime PS_TPB = 128


@always_inline
def _ps_gid() -> Int:
    return Int(block_idx.x) * PS_TPB + Int(thread_idx.x)


@always_inline
def _ps_blocks(count: Int) -> Int:
    return max((count + PS_TPB - 1) // PS_TPB, 1)


def residue_rows_kernel(x: FP, wb: FP, y: FP, n: Int32, d: Int32, k: Int32, r: FP):
    """Thread t: residue table word t (row t // k, step t % k; `residue_cell`)."""
    var t = _ps_gid()
    var kk = Int(k)
    if t < Int(n) * kk:
        r.unsafe_store(t, residue_cell(x, wb, y, t // kk, Int(d), t % kk))


def residue_part_kernel(r: FP, n: Int32, k: Int32, nb: Int32, parts: FP):
    """Thread u: block u % nb of residue sum u // nb (`residue_sum_part`)."""
    var u = _ps_gid()
    var nbb = Int(nb)
    if u < 2 * Int(k) * nbb:
        parts.unsafe_store(u, residue_sum_part(r, Int(n), Int(k), u % nbb, u // nbb))


def path_fold_kernel(parts: FP, nb: Int32, cells: Int32, res: FP):
    """Thread c: sum c's partials folded ascending (`fold_parts`, the host column's fold)."""
    var c = _ps_gid()
    if c < Int(cells):
        res.unsafe_store(c, fold_parts(parts, c * Int(nb), Int(nb)))


def hits_part_kernel(s: FP, truth: IP, n: Int32, k: Int32, strict: Int32, below: Int32, above: Int32, nb: Int32,
                     counts: IP):
    """Thread b: block b's count of rows whose code equals the truth code (`hits_part`)."""
    var b = _ps_gid()
    if b < Int(nb):
        counts.unsafe_store(b, Int32(hits_part(s, truth, Int(n), Int(k), Int(strict), Int(below), Int(above), b)))


def hits_sum_kernel(counts: IP, nb: Int32, total: IP):
    """One thread: the blocks' integer counts added (no order moves an integer sum)."""
    if _ps_gid() == 0:
        var acc = 0
        for b in range(Int(nb)):
            acc += Int(counts.unsafe_load(b))
        total.unsafe_store(0, Int32(acc))


def hits_match_kernel(s: FP, truth: FP, n: Int32, k: Int32, strict: Int32, below: Int32, above: Int32, matches: FP):
    """Thread i: row i's match word (`hits_match`)."""
    var i = _ps_gid()
    if i < Int(n):
        sti_word(matches, i, hits_match(s, truth, i, Int(k), Int(strict), Int(below), Int(above)))


def hits_weight_leaf_kernel(matches: FP, truth: FP, n: Int32, codes: Int32, nb: Int32, slots: FP):
    """Thread b: leaf b's [matched weight, total weight] (`wsum_leaf_at`); the n row weights follow the n truth codes
    in `truth`."""
    var b = _ps_gid()
    if b < Int(nb):
        wsum_leaf_at(b, matches, 0, truth, Int(n), slots, 0, Int(n), Int(codes))


def hits_weight_fold_kernel(slots: FP, stride: Int32, nb: Int32):
    """Thread t: unit t of the level `stride` of the leaves' tree fold (`wsum_fold_at`; past the last leaf nothing)."""
    wsum_fold_at(_ps_gid(), slots, 0, Int(stride), Int(nb))


def coded_xty_part_kernel(x: FP, codes: IP, n: Int32, d: Int32, shift: Int32, nb: Int32, cells: Int32, parts: FP):
    """Thread u: block u % nb of coded X'y cell u // nb (`coded_xty_part`)."""
    var u = _ps_gid()
    var nbb = Int(nb)
    if u < Int(cells) * nbb:
        parts.unsafe_store(u, coded_xty_part(x, codes, Int(n), Int(d), Int(shift), u // nbb, u % nbb))


def residue_device(x: FP, wb: FP, y: FP, n: Int, d: Int, k: Int, res: FP) raises:
    """XL_OP_RESIDUE: X (host or a fold slot), the k x (d + 1) block and y (host or a fold slot) up, the residue table,
    the 2k sums' partials and their folds on the device; the 2k sums home."""
    var ctx = linear_ctx()
    var cells = 2 * k
    var nb = path_sum_blocks(n)
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dy = xl_words_there(ctx, Int(y), n)  # the targets: host words, or a fold slot of the split's rows
    var dr = ctx.enqueue_create_buffer[DType.float32](max(n * k, 1))
    var dparts = ctx.enqueue_create_buffer[DType.float32](cells * nb)
    var dout = ctx.enqueue_create_buffer[DType.float32](cells)
    var dwb = _decision_wb(ctx, wb, k * (d + 1))
    dr.enqueue_fill(Float32(0))
    if n > 0:
        ctx.enqueue_function[residue_rows_kernel](
            dx.unsafe_ptr(), dwb.unsafe_ptr(), dy.unsafe_ptr(), Int32(n), Int32(d), Int32(k), dr.unsafe_ptr(),
            grid_dim=_ps_blocks(n * k), block_dim=PS_TPB,
        )
    ctx.enqueue_function[residue_part_kernel](
        dr.unsafe_ptr(), Int32(n), Int32(k), Int32(nb), dparts.unsafe_ptr(),
        grid_dim=_ps_blocks(cells * nb), block_dim=PS_TPB,
    )
    ctx.enqueue_function[path_fold_kernel](
        dparts.unsafe_ptr(), Int32(nb), Int32(cells), dout.unsafe_ptr(), grid_dim=_ps_blocks(cells), block_dim=PS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = dr^
    _ = dparts^
    _ = dout^
    _ = dwb^
    _ = ctx^


def hits_device(x: FP, wb: FP, truth: Int, n: Int, d: Int, k: Int, strict: Int, below: Int, above: Int,
                status: Int) raises -> Int:
    """XL_OP_HITS: X and the truth codes (host or fold slots) up, the decision block (`decision_kernel`, identity
    link), each block's count of matching codes, their sum; one count home (and X's deferred finite word when
    `status` names one, as `decision_codes_device`)."""
    if n == 0:
        return 0
    var ctx = linear_ctx()
    var nb = hits_blocks(n)
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dtruth = xl_words_there(ctx, truth, n)  # the int32 codes' words (host, or a fold slot of the split's rows)
    var ds = ctx.enqueue_create_buffer[DType.float32](n * k)
    var dcounts = ctx.enqueue_create_buffer[DType.int32](nb)
    var dtotal = ctx.enqueue_create_buffer[DType.int32](1)
    var dwb = _decision_wb(ctx, wb, k * (d + 1))
    var dstat = _decision_status(ctx, dx, n * d, status)
    ctx.enqueue_function[decision_kernel](
        dx.unsafe_ptr(), dwb.unsafe_ptr(), Int32(n), Int32(d), Int32(k), Int32(LINK_IDENTITY), ds.unsafe_ptr(),
        grid_dim=(n * k + 127) // 128, block_dim=128,
    )
    ctx.enqueue_function[hits_part_kernel](
        ds.unsafe_ptr(), dtruth.unsafe_ptr().unsafe_bitcast[Int32](), Int32(n), Int32(k), Int32(strict), Int32(below),
        Int32(above), Int32(nb), dcounts.unsafe_ptr(), grid_dim=_ps_blocks(nb), block_dim=PS_TPB,
    )
    ctx.enqueue_function[hits_sum_kernel](dcounts.unsafe_ptr(), Int32(nb), dtotal.unsafe_ptr(), grid_dim=1,
                                          block_dim=PS_TPB)
    var total = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=total.unsafe_ptr(), src_buf=dtotal)
    _decision_status_home(ctx, dstat, status)
    ctx.synchronize()
    var count = Int(total[0])
    _ = dstat^
    _ = dx^
    _ = dtruth^
    _ = ds^
    _ = dcounts^
    _ = dtotal^
    _ = dwb^
    _ = total^
    _ = ctx^
    return count


def hits_weighted_device(x: FP, wb: FP, truth: Int, n: Int, d: Int, k: Int, strict: Int, below: Int, above: Int,
                         status: Int, sums: FP) raises -> Int:
    """XL_OP_HITS with row weights (lane w708b): `truth` is 2n words, the int32 codes then the float32 weights (host,
    or one fold slot of the split's rows). The decision block, each row's match word, the leaves' two soft binary64
    sums and their tree fold (x_metrics/wsum.mojo, accuracy_score's body and order), one launch a level; the matched
    rows' weight and the total weight home (four words, two binary64), no per-row word. n >= 1. Returns n."""
    var ctx = linear_ctx()
    var nb = wsum_blocks(n)
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dtruth = xl_words_there(ctx, truth, 2 * n)
    var ds = ctx.enqueue_create_buffer[DType.float32](n * k)
    var dmatch = ctx.enqueue_create_buffer[DType.float32](n)
    var dslots = ctx.enqueue_create_buffer[DType.float32](4 * nb)
    var dwb = _decision_wb(ctx, wb, k * (d + 1))
    var dstat = _decision_status(ctx, dx, n * d, status)
    ctx.enqueue_function[decision_kernel](
        dx.unsafe_ptr(), dwb.unsafe_ptr(), Int32(n), Int32(d), Int32(k), Int32(LINK_IDENTITY), ds.unsafe_ptr(),
        grid_dim=(n * k + 127) // 128, block_dim=128,
    )
    ctx.enqueue_function[hits_match_kernel](
        ds.unsafe_ptr(), dtruth.unsafe_ptr(), Int32(n), Int32(k), Int32(strict), Int32(below), Int32(above),
        dmatch.unsafe_ptr(), grid_dim=_ps_blocks(n), block_dim=PS_TPB,
    )
    # every code is a label in [0, max(below, above, k - 1)]: the leaf's label bound only drops the -1 of a miss
    ctx.enqueue_function[hits_weight_leaf_kernel](
        dmatch.unsafe_ptr(), dtruth.unsafe_ptr(), Int32(n), Int32(max(k, max(below, above) + 1)), Int32(nb),
        dslots.unsafe_ptr(), grid_dim=_ps_blocks(nb), block_dim=PS_TPB,
    )
    var stride = 1
    while stride < nb:  # driver-loop: over the levels of the leaves' tree fold (one launch each, no wait)
        ctx.enqueue_function[hits_weight_fold_kernel](
            dslots.unsafe_ptr(), Int32(stride), Int32(nb), grid_dim=_ps_blocks(wsum_fold_units(nb, stride)),
            block_dim=PS_TPB,
        )
        stride *= 2
    ctx.enqueue_copy(dst_ptr=sums, src_buf=dslots.create_sub_buffer[DType.float32](0, 4))
    _decision_status_home(ctx, dstat, status)
    ctx.synchronize()
    _ = dstat^
    _ = dx^
    _ = dtruth^
    _ = ds^
    _ = dmatch^
    _ = dslots^
    _ = dwb^
    _ = ctx^
    return n


def coded_xty_device(x: FP, codes: Int, n: Int, d: Int, cols: Int, shift: Int, res: FP) raises:
    """XL_OP_CODED_XTY: X and the int32 codes up, each (cell, block) partial, each cell's fold; cols x d words home."""
    var cells = cols * d
    if cells == 0:
        return
    var ctx = linear_ctx()
    var nb = path_sum_blocks(n)
    var dx = xl_words_there(ctx, Int(x), n * d)
    var dcodes = xl_words_there(ctx, codes, n)
    var dparts = ctx.enqueue_create_buffer[DType.float32](cells * nb)
    var dout = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_function[coded_xty_part_kernel](
        dx.unsafe_ptr(), dcodes.unsafe_ptr().unsafe_bitcast[Int32](), Int32(n), Int32(d), Int32(shift), Int32(nb),
        Int32(cells), dparts.unsafe_ptr(), grid_dim=_ps_blocks(cells * nb), block_dim=PS_TPB,
    )
    ctx.enqueue_function[path_fold_kernel](
        dparts.unsafe_ptr(), Int32(nb), Int32(cells), dout.unsafe_ptr(), grid_dim=_ps_blocks(cells), block_dim=PS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
    ctx.synchronize()
    _ = dx^
    _ = dcodes^
    _ = dparts^
    _ = dout^
    _ = ctx^
