# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DevExec: the decomp lane's cells on the GPU. One thread per output, the
cell of `x_decomp/cells.mojo` verbatim; the serial routines run on ONE
device thread. Host in, host dst: upload, launch, download."""
from core.classical_fast_nvamd import CF_IDN_XD_SWEEP, CF_IDN_QR_R_DIRECT
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.memory import unsafe_memcpy
from checks.kernel_matrix import COLUMN_AMD, COLUMN_APPLE, TARGET_COLUMN, lib_smem_page_fits_for

from checks.vendor import COMPILED_VENDOR
from x_decomp.householder_qr import qr_factor, qr_slice_count
from core.fold_x_device import fold_x_fill
from x_decomp.fast_gates import DECOMP_FAST_GEMM_MMA
from x_decomp.cells import DFG_BLOCK_TARGET, DFG_MIN_SPLIT_STEPS
# lane w530-t7: the one shortest-path body (Isomap and sparse.csgraph, every column)
from x_decomp.graph_cells import sp_row, arc_count_row, arc_fill_row
# TOMBSTONE: MOJOLEARN_SCOPED_GEMM_AUDIT (never measured, deleted) deleted 2026-11-09 by 0a1dfdf971; code recoverable at
# f59d913b0b. Same commit: the whole scoped G1/G2 adapter family (MOJOLEARN_SCOPED_GEMM_G1_TALL, _G1_DENSE, _G1_GRAM,
# _G2_NARROW, _SPLIT, _PCA, MOJOLEARN_LEGACY_NARROW_SCOPED_GEMM; gemm/scoped_dispatch.mojo) and the
# try_scoped_gemm arms here. Restore: git apply experiments/removed/MOJOLEARN_SCOPED_GEMM_AUDIT.patch
from x_decomp.linalg_public_device import device_qr_r
from x_decomp.linalg_types import _validate_shape
from x_decomp.classical_device import contrast_kernel
from core.blocked_moments import bm_centered_gram_panels
from core.blocked_moments_ops import C23_MCD_LEAF_ROWS
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, _nd_nan, ftz, identical_div, identical_mul, identical_mul_add
from core.pinned_scalar import pk_nonfinite as _nonfinite
from core.width_words import uabs, ueq, uflush, ufma, ugt, uisnan, ult, uneg, unum
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.session_queue import XDECOMP_CTX_SLOT
from x_decomp.lu_fast import LU_FAST_STEP1, lfs_blocks, lu_fast_panel
# TOMBSTONE: MOJOLEARN_IDN_LU_NB128 (DELETE-slower: grid g50ebe26a5 lu-solve synthetic NV L40S 352.1 -> 541.4 ms, AMD MI325X
# 331.3 -> 697.0 ms, avg 1.80x) deleted 2026-10-11 by lane/grid-act-16; code recoverable at 885c23dc7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_NB128.patch; record in docs/TOMBSTONES.md.
from x_decomp.lu_fast import LU_FAST_MMA
# (`lu_fast_mma_factor`, x_decomp/lu_fast_mma.mojo, is fast-only: `_lu_fast_mma_factor` below imports it inside its
# `comptime if LU_FAST_MMA`)
# TOMBSTONE: MOJOLEARN_IDN_LU_DELAYED_UPDATE (loser: noise, lu-factor NV 1.02x / AMD 1.01x, bits changed) deleted 2026-10-11 by aaf94d8a9; code recoverable at aaf94d8a9^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_DELAYED_UPDATE.patch
from x_decomp.lasso_grp import DECOMP_FAST_LASSO_GRP, LG_MAXK, LG_TPB, lasso_grp_kernel
# TOMBSTONE: MOJOLEARN_CHOL_FAST_BLOCKED (DROPPED-slower+quality) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: blocked right-looking Cholesky (x_decomp/fast_chol.mojo, 3 n / 32 launches); cholesky synthetic 259.4 -> 330.7 ms, relative_residual 1.66e-7 -> 1.98e-6.
# Restore: git apply experiments/removed/MOJOLEARN_CHOL_FAST_BLOCKED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_QR_FAST_DEV (DROPPED-slower: rab3-qrdev istella 1628.1 -> 7319.9 ms, taxi 47.6 -> 91.7) deleted 2026-10-09
# on lane/owed-deletions-D1 (x_decomp/fast_qr.mojo grid-fold geqrf / orgqr, with its sub-arm MOJOLEARN_AFCL_L09); code
# recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_QR_FAST_DEV.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_DECOMP_FAST_GEMM_TILED (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: threadgroup-tiled decomp gemm (x_decomp/fast_gemm.mojo, with its AFCL_L08 slab-depth knob); randomized-svd istella 483.56 -> 640.22 ms (+32.4%), reconstruction error equal.
# Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_GEMM_TILED.patch; record in docs/TOMBSTONES.md.
from x_decomp.cells import (
    lu_perm_src,
    lu_aux_clamp,
    lu_aux_join,
    lu_aux_val,
    trs_block_col,
    trs_coef,
    trs_divides,
    trs_feed_cell,
    trs_gather,
    knn_select_row,
    div0,
    sqrt0,
    sub,
    F32Ptr,
    absmax_fold_cell,
    absmax_part_cell,
    absmax_sign_cell,
    FOLD_BLOCK,
    colsum_part_cell,
    rowsum_part_cell,
    fold_cell,
    gemm_part_cell,
    X_DECOMP_SVD_SWEEPS,
    X_DECOMP_SVD_TOL,
    X_DECOMP_SVD_TOL_64,
    I32Ptr,
    bidx,
    cd_row,
    chol_diag,
    colsum_cell,
    ew_cell,
    ew_word,
    QrWords,
    gemm_cell,
    add,
    mul,
    barycenter_row,
    gamma_cell,
    lasso_row,
    lda_doc_row,
    digamma,
    exp_c,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_EXP,
    OP_LOGS,
    OP_MAX,
    lu_diag,
    lu_l_elem,
    lu_swap_elem,
    lu_take,
    lu_update_elem,
    lu_result_word,
    omp_row,
    lars_row,
    LARS_ROW_EXTRA,
    orth_diag_cell,
    orth_rank_guard,
    trsm_row,
    rand_cell,
    rowsum_cell,
    xd_distance_cell,
    XD_DIST_SQEUCLIDEAN, XD_DIST_MANHATTAN, XD_DIST_CHEBYSHEV, XD_DIST_MINKOWSKI, XD_DIST_COSINE,
)
from x_decomp.als_cells import ALS_RATED, ALS_STORED, als_aim, als_aimed, als_cg_row, als_extra
from x_decomp.exec_trait import Exec
from x_decomp.pivot_order import (
    PV_LOOK, pv_choose_kernel, pv_load_kernel, pv_project_kernel, pv_scale_kernel, pv_top_count_kernel, pv_top_kernel,
)
# TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch
from core.block_barrier import team_barrier as dev_barrier
from x_decomp.qr_bounded import QRB_CELLS, qr_factor_bounded
from x_decomp.rr import RR_EIGH_SWEEPS, RR_OFF_TPB, rr_converged, rr_fro_kept
# TOMBSTONE: MOJOLEARN_IDN_EIGH_BLOCK_ON (quarantined: observed convergence failure) device arm deleted 2026-11-09 by
# lane n9-decomp-eigh-families (`DevExec._eigh_block_on`, x_decomp/rr_block_device.mojo); the op refuses the define.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_EIGH_SMALL.patch
from x_decomp.rr_svd import RS_TPB
from x_decomp.rr_svd_device import rs_norm_kernel, rs_round_kernel
from x_decomp.svd_ops import so_desc_commit_kernel, so_desc_rank_kernel
from x_decomp.lle_local import hessian_ncy
from x_decomp.lle_device import (
    lle_apply_kernel,
    hessian_comp_kernel,
    hessian_kernel,
    hessian_q_kernel,
    lle_gram_kernel,
    lle_mean_kernel,
    ltsa_kernel,
    mlle_key_kernel,
    mlle_rows_kernel,
    mlle_unkey_kernel,
    mlle_weights_kernel,
)
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len

comptime U32Ptr = MutPointer[UInt32, MutAnyOrigin]
from x_decomp.qr_sliced_device import qs_geqrf_device, qs_geqrf_words, qs_orgqr_device, qs_orgqr_words
from x_decomp.tsqr_device import (
    TS_SMEM_OK, ts_apply_device, ts_apply_device_owned, ts_factor_device, ts_dev_owner, ts_dev_owner_new, ts_dev_release, ts_pack_center_device, ts_pack_device,
)
from x_decomp.tsqr_core import RSVD_IDN_TSQR_ORTHO, orth_tsqr_shape_ok
from x_decomp.tsqr_multi_gpu import ts_factor_dispatch, tsqr_plan_current
from x_decomp.center_device import col_means_buf, col_sums_buf, col_sums_pair_buf
from x_decomp.jacobi_par import (
    PJ_TPB,
    eigh_par_cs_kernel,
    eigh_par_off_fold_kernel,
    eigh_par_off_part_kernel,
    eigh_par_update_kernel,
    pj_identity_kernel,
    pj_transpose_kernel,
    sym_from_triangle_kernel,
)
from core.step_phase import step_count_d2h, step_count_sync
from core.admitted_finite_status import ADMIT_FAST_FINITE_VERDICT, enqueue_finite_status, enqueue_finite_word
from core.device_zero import enqueue_fill
from x_decomp.eigh_ops import eigh_op_dense, eigh_op_dense_words
from x_decomp.jacobi_eigh_device import JACOBI_TOL
from x_decomp.spectrum_order_device import enqueue_eigh_ascending
from x_decomp.pca import SIGNFLIP_TPB, sign_flip_kernel
from x_decomp.eigh_tridiag import EIGH_TRIDIAG_ROUTE, EighTdScratch, eigh_td_enqueue, td_copy_kernel
from core.step_gate import step_gate_open_word
from x_decomp.eigh_tridiag_cells import TD_MIN_N
from x_decomp.eigh_scale import (
    enqueue_es_scale, enqueue_es_scale_rect, enqueue_es_scale_rect_into, enqueue_es_unscale, es_rect_words,
)
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock, shared_slot_wait_lock
from core.device_plan import DevicePlan
from core.neural_context import process_ctx
# lane w530-t13: linalg.norm's reduction (XD_NORM), the cells and the GEMM profile's leaf
from core.gemm_contract_leaf import contract_leaf_size
from x_decomp.norm_cell import (
    NORM_SUMSQ, NORM_SUMABS, NORM_MAXABS, NORM_MINABS, NORM_NONZERO, NORM_POWP,
    norm_scaled, norm_scale_exp, norm_pow2, norm_leaf, norm_tree, norm_finish,
)


#: rounds enqueued between two synchronize() calls
comptime PJ_SYNC_ROUNDS = 512

# lane idn-dense-linalg (2026-10-04), IDENTICAL speed on NVIDIA and AMD. No
# bit moves (waits and a readback only):
# - the Jacobi rounds of eigh and svd wait every PJ_SYNC_ROUNDS rounds on the
#   Apple column only (macOS cuts a long command buffer; NVIDIA and AMD
#   queues take a whole sweep);
# - svd's per-sweep convergence test reads ONE word, the lowest set flag
#   (`xd_flag_first_kernel`, an atomic min on the device), not the h flags
#   and a host loop over them;
# - `tsqr_factor` with a right-hand side does not wait between the pack and
#   the factorization off Apple.
# IDENTICAL builds only: a FAST build keeps its waits and readbacks.
# TOMBSTONE: MOJOLEARN_IDN_XD_SWEEP_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 0ddee7ae4b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XD_SWEEP_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_XD_SWEEP` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_XD_SWEEP = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_XD_SWEEP
comptime IDN_XD_NO_WAIT = IDN_XD_SWEEP and TARGET_COLUMN != COLUMN_APPLE
comptime XD_NO_FLAG = Int32(2147483647)
# lane gap-tsqr (2026-10-08, plan gaps-2026-10-08 (git history) section 7, item 4),
# IDENTICAL: svd's round-robin Jacobi enqueues XD_SVD_GROUP sweeps between
# two convergence readbacks (each sweep its own flag slice and its own
# lowest-flag word), not one sweep per wait: at n = 220 a sweep is 219
# launches of ~1 ms of device work behind one wait, so the wait and readback
# were a fixed cost per sweep. No bit moves: a sweep that rotates nothing
# leaves R^T and V^T as they were, so the sweeps enqueued after the
# converging one are identities, and the convergence test (the first sweep
# without a rotation, the same X_DECOMP_SVD_SWEEPS bound) reads the same
# flags. 4 sweeps a group: the Jacobi of a well-conditioned R converges in
# ~8-12 sweeps, so the waits fall 3-4x while at most 3 identity sweeps are
# spent after convergence; a size, not a shape, rule.
# TOMBSTONE: MOJOLEARN_IDN_XD_SVD_GROUP_OFF (old path, EXP:2145 DEFAULT bit-neutral grouping) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 02aeadc9f6.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XD_SVD_GROUP_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_XD_SVD_GROUP = IDN_XD_SWEEP
comptime XD_SVD_GROUP = 4 if IDN_XD_SVD_GROUP else 1

#: `DevExec._svd_on` and the kit's `DKit.svd` take the round launches.
# TOMBSTONE: MOJOLEARN_XD_FAST_SVD_ONE_BLOCK (unmeasured opt-in arm, EXP:2366 PENDING) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 0564fdef0e.
# Restore: git apply experiments/removed/MOJOLEARN_XD_FAST_SVD_ONE_BLOCK.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime XD_FAST_SVD_ONE_BLOCK removed with its reader in x_decomp/kit_device.mojo.)
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_XD_FAST_SVD_ONE_BLOCK (NOISE: NV L40S 8 cells, median 1.00, 0.97..1.05) deleted 2026-11-24 by lane/o3-decomp (ab-outcome-3); code recoverable at c23cb55fda.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XD_FAST_SVD_ONE_BLOCK.ab-outcome-3.patch
# TOMBSTONE: MOJOLEARN_IDN_SVD_TALL_LEAN (noise) deleted 2026-10-11 by f4b8fa942; code recoverable at f4b8fa942^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SVD_TALL_LEAN.patch

# TOMBSTONE: MOJOLEARN_IDN_EIGH_SMALL_OFF, MOJOLEARN_IDN_EIGH_SMALL_N64, MOJOLEARN_IDN_EIGH_SMALL_N128 (superseded) deleted
# 2026-11-09 by lane n9-decomp-eigh-families: the one-launch batched Jacobi (x_decomp/rr_batch.mojo, the same words as the
# per-round launches) was made THE dense eigh below TD_MIN_N (x_decomp/eigh_ops.mojo `eigh_op_sym`), so the cut it
# switched on and the per-round route it rolled back to are gone; code recoverable at the deletion commit's parent.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_EIGH_SMALL.patch
#
# Lane perf-decomp-eigh (2026-11-13): the one-block cut is back at its 0.8.55 / 0.8.66 value. Up to
# XD_EIGH_ONE_BLOCK_N the batched kernel's one block of RR_OFF_TPB threads covers a round's h h + n h cells
# in a few steps, so one launch beats 2 (m - 1) launches a sweep; above it one block is short of threads
# (n = 220: 36,300 cells a round on 256 threads, every round behind a block barrier) and the per-round
# multi-block launches (`DevExec._eigh_par_dev`) win. Measured: n9's one block at every n gave
# min-cov-det/istella fit 8.91x on NVIDIA (see `_eigh_par_test`). Every mode, every vendor (the same words).
comptime XD_EIGH_ONE_BLOCK_N = 32

# Lane sp-mcd-wide (2026-11-20): when MANY n x n Jacobi solves are due at once (MinCovDet's lockstep C-steps,
# x_decomp/kit_device.mojo `DMcd._ls_eigh`), the choice is between ONE launch of the batched kernel (a block a
# problem, every problem running at the same time, each short of threads above the cut) and the per-round
# multi-block launches one problem after another. Cost of a round, from the two solvers' shapes: the one block
# walks ceil((h h + n h) / RR_OFF_TPB) barrier steps whatever the batch; the serial route pays one launch pair a
# problem. So the batch pays when batch x (steps a launch pair is worth) >= the steps of one round.
# The one measurement of that exchange rate on record is perf-decomp-eigh's (a batch of ONE at n = 220, 142 steps
# a round, whole fit 8.91x slower): a launch pair is worth at most 142 / 8.91 = 16 steps, "at most" because the
# fit also held work that did not slow down. Half of it is taken, so the batch is chosen only where the model
# says it wins by 2x at that bound. At n = 32 (3 steps) this is true at a batch of one, which is the cut above;
# the rule is a cost of n and of the batch, not of any input. UNMEASURED as a rule: owed row mcd-wide-lockstep.
comptime XD_EIGH_LAUNCH_PAIR_STEPS = 8


def eigh_batch_one_block_pays(batch: Int, n: Int) -> Bool:
    """Whether `batch` n x n Jacobi solves due together run as one launch of
    the batched one-block kernel (True) or one after another on the
    per-round multi-block route (False). The same words either way
    (x_decomp/rr_batch.mojo's module note); see XD_EIGH_LAUNCH_PAIR_STEPS."""
    if n <= XD_EIGH_ONE_BLOCK_N:
        return True
    var m = n + (n % 2)
    var h = m // 2
    var steps = (h * h + n * h + RR_OFF_TPB - 1) // RR_OFF_TPB
    return batch * XD_EIGH_LAUNCH_PAIR_STEPS >= steps

# lane fam-decomp (2026-10-04), IDENTICAL: `DevExec.qr_r` uploads the caller's
# matrix straight from its address and takes R straight into the caller's
# array (`_qr_r_on`: `device_qr_r`'s buffers and its one `qr_factor`), instead
# of appending every one of its m n values to a List on ONE host thread
# (220 M appends at the board's 1 M x 220 FactorAnalysis), copying that List
# into a staging buffer, and copying R through a second List. Copies only:
# the same launches on the same values, the same words.
# TOMBSTONE: MOJOLEARN_IDN_QR_R_DIRECT_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 0c86559205.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_QR_R_DIRECT_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_QR_R_DIRECT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_QR_R_DIRECT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_QR_R_DIRECT


@always_inline
def _round_sync(ctx: DeviceContext, rd: Int) raises:
    """The wait after round `rd` of a Jacobi sweep (see IDN_XD_SWEEP)."""
    comptime if not IDN_XD_NO_WAIT:
        if rd % PJ_SYNC_ROUNDS == PJ_SYNC_ROUNDS - 1:
            ctx.synchronize()


def xd_flag_first_kernel(flags: F32Ptr, count: Int32, first: I32Ptr):
    """first[0] = the lowest t < count with flags[t] != 0 (left at XD_NO_FLAG
    when there is none)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        if flags.unsafe_load(t) != Float32(0.0):
            _ = Atomic.min(first, Int32(t))


def xd_first_where_kernel[W: DType](v: QrWords[W], count: Int32, stride: Int32, mode: Int32, first: I32Ptr):
    """first[0] = the lowest t < count whose word v[t * stride] meets the
    mode's test (mode 0: < 0; mode 1: == 0; mode 2: NaN), left at
    XD_NO_FLAG when none does (lane cpu3-core: the host walks over the
    convergence marks and singular values became this)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        var x = v.unsafe_load(t * Int(stride))
        var hit: Bool
        if mode == Int32(0):
            hit = ult(x, unum[W, 0.0]())
        elif mode == Int32(1):
            hit = ueq(x, unum[W, 0.0]())
        else:
            hit = uisnan(x)
        if hit:
            _ = Atomic.min(first, Int32(t))


def xd_first_where[W: DType](ctx: DeviceContext, buf: DeviceBuffer[W], count: Int, stride: Int, mode: Int) raises -> Int:
    """`xd_first_where_kernel` on the device; one word home (-1 for none)."""
    if count <= 0:
        return -1
    var dfirst = ctx.enqueue_create_buffer[DType.int32](1)
    var hfirst = ctx.enqueue_create_host_buffer[DType.int32](1)
    enqueue_fill(ctx, dfirst, XD_NO_FLAG)
    ctx.enqueue_function[xd_first_where_kernel[W]](
        _p(buf), Int32(count), Int32(stride), Int32(mode), dfirst.unsafe_ptr(),
        grid_dim=_blocks(count), block_dim=TPB,
    )
    ctx.enqueue_copy(dst_buf=hfirst, src_buf=dfirst)
    ctx.synchronize()
    var f = hfirst.unsafe_ptr().unsafe_load(0)
    _ = hfirst^
    _ = dfirst^
    return -1 if f == XD_NO_FLAG else Int(f)


#: the family's context slot (`xd_ctx`): the session's queue (core/session_queue.mojo XDECOMP_CTX_SLOT, the name it had),
#: so a matrix a Session lent is read where it lies by every operation of the kit, with nothing lent for the call
comptime XD_CTX_SLOT = XDECOMP_CTX_SLOT


def xd_ctx() raises -> DeviceContext:
    """One image-independent context with synchronized first publication.

    This family has always used the default root, even inside a bound device
    plan. Keep that root explicitly; the native owner only changes publication.
    V4 names the shared native context layout instead of the former Optional.
    """
    var plan = DevicePlan("", 1, 0, List[Int](), False)
    return process_ctx[XD_CTX_SLOT](plan)

comptime TPB = 128
#: rows of shortest paths per launch (the heap scratch is DIJKSTRA_ROWS x n ints)
comptime DIJKSTRA_ROWS = 4096


# The kernels of the product, the sums, the elementwise operations and the sign are over the word W of their cells (lane S10e,
# 2027-01-02): a launch of float32 words names DType.float32, x_decomp/wide_device.mojo DType.uint64.
def gemm_kernel[W: DType](a: QrWords[W], b: QrWords[W], c: QrWords[W], m: Int32, k: Int32, n: Int32, ta: Int32, tb: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(m) * Int(n):
        var i = t // Int(n)
        var j = t % Int(n)
        c.unsafe_store(t, gemm_cell(a, b, i, j, Int(m), Int(k), Int(n), ta != 0, tb != 0))


# ---- the random projection's transform (lane gap-nb-maxabs-grp, 2026-10-02)
#: C = A B^T for a tall A (m x k) and a short B (n x k), a block of PJ_THREADS
#: threads per PJ_TM x PJ_TN tile of C: the A and B tiles PJ_KT terms at a time
#: through shared memory (each row of A read once per column tile, coalesced
#: along k, where gemm_kernel's thread per output read its row k words apart),
#: each thread PJ_TM / (PJ_THREADS / PJ_TN) rows of one column.
comptime PJ_TM = 64
comptime PJ_TN = 16
comptime PJ_KT = 32
comptime PJ_LD = PJ_KT + 1
comptime PJ_THREADS = 256
comptime PJ_ROWS = PJ_TM // (PJ_THREADS // PJ_TN)
comptime PJ_BYTES = (PJ_TM + PJ_TN) * PJ_LD * 4
#: the tile's shared page fits the target column (it does on every column at
#: 10,560 bytes; a column where it did not would keep launch_gemm)
comptime PROJECT_TILED = lib_smem_page_fits_for[TARGET_COLUMN, PJ_BYTES]()


def project_kernel(a: F32Ptr, b: F32Ptr, c: F32Ptr, flag: F32Ptr, m: Int32, k: Int32, n: Int32):
    """launch_gemm(ta=False, tb=True)'s WORDS by tiles: each output's chain
    is gemm_part_cell's (p ascending from zero, `ftz(identical_mul_add(ftz(x),
    ftz(y), acc))`), restarted every FOLD_BLOCK terms, and past one block the
    partials folded ascending from zero by `add` (fold_cell); PJ_KT divides
    FOLD_BLOCK, so the restarts fall on tile edges. Any entry of A that is
    not finite (every entry is staged once) sets flag[0] to one: the
    caller's finiteness refusal, on the device."""
    var As = stack_allocation[PJ_TM * PJ_LD, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var Bs = stack_allocation[PJ_TN * PJ_LD, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var M = Int(m)
    var K = Int(k)
    var N = Int(n)
    var ncb = (N + PJ_TN - 1) // PJ_TN
    var row0 = (Int(block_idx.x) // ncb) * PJ_TM
    var col0 = (Int(block_idx.x) % ncb) * PJ_TN
    var tid = Int(thread_idx.x)
    var tx = tid % PJ_TN
    var ty = tid // PJ_TN
    var nb = (K + FOLD_BLOCK - 1) // FOLD_BLOCK
    var acc = SIMD[DType.float32, PJ_ROWS](0)
    var tot = SIMD[DType.float32, PJ_ROWS](0)
    var bad = False
    var k0 = 0
    while k0 < K:
        var kn = min(PJ_KT, K - k0)
        comptime for s in range(PJ_TM * PJ_KT // PJ_THREADS):
            var e = tid + s * PJ_THREADS
            var r = e // PJ_KT
            var kk = e % PJ_KT
            var v = Float32(0)
            if row0 + r < M and kk < kn:
                v = a.unsafe_load((row0 + r) * K + k0 + kk)
                if _nonfinite(v):
                    bad = True
            As[unsafe_offset=r * PJ_LD + kk] = v
        comptime for s in range(PJ_TN * PJ_KT // PJ_THREADS):
            var e = tid + s * PJ_THREADS
            var r = e // PJ_KT
            var kk = e % PJ_KT
            var v = Float32(0)
            if col0 + r < N and kk < kn:
                v = b.unsafe_load((col0 + r) * K + k0 + kk)
            Bs[unsafe_offset=r * PJ_LD + kk] = v
        barrier()
        for kk in range(kn):
            var y = ftz(Bs[unsafe_offset=tx * PJ_LD + kk])
            comptime for r in range(PJ_ROWS):
                acc[r] = ftz(identical_mul_add(ftz(As[unsafe_offset=(ty + r * (PJ_THREADS // PJ_TN)) * PJ_LD + kk]), y, acc[r]))
        barrier()
        k0 += kn
        if nb > 1 and (k0 % FOLD_BLOCK == 0 or k0 == K):
            comptime for r in range(PJ_ROWS):
                tot[r] = add(tot[r], acc[r])
                acc[r] = Float32(0)
    if bad:
        flag.unsafe_store(0, Float32(1))
    var col = col0 + tx
    if col < N:
        comptime for r in range(PJ_ROWS):
            var row = row0 + ty + r * (PJ_THREADS // PJ_TN)
            if row < M:
                c.unsafe_store(row * N + col, tot[r] if nb > 1 else acc[r])


def launch_project(ctx: DeviceContext, a: F32Ptr, b: F32Ptr, c: F32Ptr, flag: F32Ptr, m: Int, k: Int, n: Int) raises:
    """project_kernel over every tile of C, enqueued (no sync); flag[0] must
    be zero before it runs."""
    comptime if PROJECT_TILED:
        var tiles = ((m + PJ_TM - 1) // PJ_TM) * ((n + PJ_TN - 1) // PJ_TN)
        ctx.enqueue_function[project_kernel](
            a, b, c, flag, Int32(m), Int32(k), Int32(n), grid_dim=tiles, block_dim=PJ_THREADS,
        )
    else:
        raise Error("x_decomp: the projection tile does not fit this column's shared memory")


def gemm_part_kernel[W: DType](
    a: QrWords[W], b: QrWords[W], p: QrWords[W], m: Int32, k: Int32, n: Int32, ta: Int32, tb: Int32, nb: Int32
):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var mn = Int(m) * Int(n)
    if t < mn * Int(nb):
        var bl = t // mn
        var c = t % mn
        p.unsafe_store(t, gemm_part_cell(
            a, b, c // Int(n), c % Int(n), Int(m), Int(k), Int(n), ta != 0, tb != 0,
            bl * FOLD_BLOCK, min(Int(k), (bl + 1) * FOLD_BLOCK)))


def fold_kernel[W: DType](p: QrWords[W], dst: QrWords[W], count: Int32, nb: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst.unsafe_store(t, fold_cell(p, t, Int(nb), Int(count)))


def colsum_part_kernel[W: DType](a: QrWords[W], p: QrWords[W], n: Int32, d: Int32, nb: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(d) * Int(nb):
        var bl = t // Int(d)
        var j = t % Int(d)
        p.unsafe_store(t, colsum_part_cell(a, j, Int(n), Int(d), bl * FOLD_BLOCK, min(Int(n), (bl + 1) * FOLD_BLOCK)))


def rowsum_part_kernel[W: DType](a: QrWords[W], p: QrWords[W], n: Int32, d: Int32, nb: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n) * Int(nb):
        var bl = t // Int(n)
        var i = t % Int(n)
        p.unsafe_store(t, rowsum_part_cell(a, i, Int(d), bl * FOLD_BLOCK, min(Int(d), (bl + 1) * FOLD_BLOCK)))


def absmax_part_kernel[W: DType](a: QrWords[W], p: QrWords[W], n: Int32, d: Int32, by_col: Int32, nb: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var cnt = Int(d) if by_col != 0 else Int(n)
    var length = Int(n) if by_col != 0 else Int(d)
    if t < cnt * Int(nb):
        var bl = t // cnt
        var v = t % cnt
        var r = absmax_part_cell(
            a, v, Int(n), Int(d), by_col != 0, bl * FOLD_BLOCK, min(length, (bl + 1) * FOLD_BLOCK)
        )
        p.unsafe_store(2 * t, r[0])
        p.unsafe_store(2 * t + 1, r[1])


def absmax_fold_kernel[W: DType](p: QrWords[W], dst: QrWords[W], cnt: Int32, nb: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(cnt):
        dst.unsafe_store(t, absmax_fold_cell(p, t, Int(nb), Int(cnt)))


def absmax_kernel[W: DType](a: QrWords[W], dst: QrWords[W], n: Int32, d: Int32, by_col: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var cnt = Int(d) if by_col != 0 else Int(n)
    if t < cnt:
        dst.unsafe_store(t, absmax_sign_cell(a, t, Int(n), Int(d), by_col != 0))


# TOMBSTONE: MOJOLEARN_AFCL_L10 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 6837570bd9.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_L10.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_L10: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch


def ew_kernel[W: DType](
    op: Int32, a: QrWords[W], b: QrWords[W], bm: Int32, c: QrWords[W], cm: Int32, dst: QrWords[W],
    count: Int32, d: Int32, s: Scalar[W],
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        dst.unsafe_store(
            i,
            ew_word(
                Int(op), a.unsafe_load(i), b.unsafe_load(bidx(Int(bm), i, Int(d))),
                c.unsafe_load(bidx(Int(cm), i, Int(d))), s,
            ),
        )


def colsum_kernel[W: DType](a: QrWords[W], dst: QrWords[W], n: Int32, d: Int32):
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(d):
        dst.unsafe_store(j, colsum_cell(a, j, Int(n), Int(d)))


def rowsum_kernel[W: DType](a: QrWords[W], dst: QrWords[W], n: Int32, d: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst.unsafe_store(i, rowsum_cell(a, i, Int(d)))




def sqdist_kernel[KIND: Int](a: F32Ptr, b: F32Ptr, dst: F32Ptr, na: Int32, nb: Int32, d: Int32, pw: Float32):
    """dst[i * nb + j] = distance KIND of a_i and b_j (cells.mojo `xd_distance_cell`: distance_cells.mojo's one body),
    one thread per cell; KIND compile-time (one kernel per metric, AGENTS.md part 6)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(na) * Int(nb):
        dst.unsafe_store(t, xd_distance_cell[KIND](a, b, t // Int(nb), t % Int(nb), Int(d), pw))


def rand_kernel(dst: F32Ptr, count: Int32, seed: UInt32, stream: UInt32, kind: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        dst.unsafe_store(i, rand_cell(i, seed, stream, Int(kind)))


def lu_info_init_kernel(info: F32Ptr):
    if block_idx.x == 0 and thread_idx.x == 0:
        info.unsafe_store(0, Float32(0))


comptime LU_PIVOT_TPB = 256
#: most blocks of the pivot search, and rows a thread scans before another
#: block is added
comptime LU_PIV_MAXB = 64
comptime LU_PIV_ROWS = 8
#: floats of the LU step scratch `scal`: [d, acts] then the pivot search's
#: partial values and rows (as floats: exact below 2^24 rows)
comptime LU_SCAL_LEN = 2 + 2 * LU_PIV_MAXB


def lu_pivot_blocks(k: Int, n: Int) -> Int:
    """Blocks of step k's pivot search: one per LU_PIVOT_TPB * LU_PIV_ROWS
    rows below the diagonal, at least one, at most LU_PIV_MAXB."""
    var rows = n - k - 1
    var g = (rows + LU_PIVOT_TPB * LU_PIV_ROWS - 1) // (LU_PIVOT_TPB * LU_PIV_ROWS)
    return max(1, min(g, LU_PIV_MAXB))


def lu_pivot_part_kernel[W: DType](a: QrWords[W], scal: QrWords[W], k: Int32, n: Int32, g: Int32):
    """`lu_pivot` over every block (cpu-gpu-cleanup c-decomp, 2026-10-02;
    was ONE block): the largest |a[i, k]| for i >= k, ties to the LOWEST
    row. Comparisons only, so the result is the serial scan's by
    construction: every thread starts from (|a[k, k]|, k) and takes a later
    row only on a STRICT greater value, exactly as the serial scan does, and
    every combine (here and in `lu_pivot_fin_kernel`) prefers the greater
    value and, on equal values, the lower row. A NaN never wins a strict
    compare, so it is skipped as the serial scan skips it; a NaN at row k
    makes every compare false and keeps row k, as the serial scan does.
    Block b's best goes to scal[2 + b] (value) and scal[2 + LU_PIV_MAXB + b]
    (row, as the word W's own whole number: of binary64 words the integer in the 64 bits)."""
    var kk = Int(k)
    var nn = Int(n)
    var gg = Int(g)
    var rv = stack_allocation[
        LU_PIVOT_TPB, Scalar[W], address_space = AddressSpace.SHARED
    ]()
    var ri = stack_allocation[
        LU_PIVOT_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED
    ]()
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var best = uabs(uflush(a.unsafe_load(kk * nn + kk)))
    var p = kk
    var i = kk + 1 + b * LU_PIVOT_TPB + tid
    while i < nn:
        var v = uabs(uflush(a.unsafe_load(i * nn + kk)))
        if ugt(v, best):
            best = v
            p = i
        i += gg * LU_PIVOT_TPB
    rv.unsafe_store(tid, best)
    ri.unsafe_store(tid, Int32(p))
    barrier()
    var active = LU_PIVOT_TPB // 2
    while active > 0:
        if tid < active:
            var ov = rv.unsafe_load(tid + active)
            var oi = ri.unsafe_load(tid + active)
            var cv = rv.unsafe_load(tid)
            var ci = ri.unsafe_load(tid)
            if ugt(ov, cv) or (ueq(ov, cv) and oi < ci):
                rv.unsafe_store(tid, ov)
                ri.unsafe_store(tid, oi)
        barrier()
        active = active // 2
    if tid == 0:
        scal.unsafe_store(2 + b, rv.unsafe_load(0))
        scal.unsafe_store(2 + LU_PIV_MAXB + b, Scalar[W](Int(ri.unsafe_load(0))))


def lu_pivot_fin_kernel[W: DType](scal: QrWords[W], piv: I32Ptr, k: Int32, g: Int32):
    """The g block partials of `lu_pivot_part_kernel` combined by the same
    rule (greater value, then lower row) into piv[k]."""
    var rv = stack_allocation[
        LU_PIVOT_TPB, Scalar[W], address_space = AddressSpace.SHARED
    ]()
    var ri = stack_allocation[
        LU_PIVOT_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED
    ]()
    var tid = Int(thread_idx.x)
    var gg = Int(g)
    var cv = unum[W, 0.0]()
    var ci = Int32(-1)
    var b = tid
    while b < gg:
        var ov = scal.unsafe_load(2 + b)
        var oi = Int32(Int(scal.unsafe_load(2 + LU_PIV_MAXB + b)))
        if ci < 0 or ugt(ov, cv) or (ueq(ov, cv) and oi < ci):
            cv = ov
            ci = oi
        b += LU_PIVOT_TPB
    rv.unsafe_store(tid, cv)
    ri.unsafe_store(tid, ci)
    barrier()
    var active = LU_PIVOT_TPB // 2
    while active > 0:
        if tid < active:
            var ov = rv.unsafe_load(tid + active)
            var oi = ri.unsafe_load(tid + active)
            var c2 = rv.unsafe_load(tid)
            var i2 = ri.unsafe_load(tid)
            if oi >= 0 and (i2 < 0 or ugt(ov, c2) or (ueq(ov, c2) and oi < i2)):
                rv.unsafe_store(tid, ov)
                ri.unsafe_store(tid, oi)
        barrier()
        active = active // 2
    if tid == 0:
        piv.unsafe_store(Int(k), ri.unsafe_load(0))


def enqueue_lu_pivot[W: DType](ctx: DeviceContext, a: QrWords[W], piv: I32Ptr, scal: QrWords[W], k: Int, n: Int) raises:
    """Step k's pivot row into piv[k]: the block partials, then their combine."""
    var g = lu_pivot_blocks(k, n)
    ctx.enqueue_function[lu_pivot_part_kernel[W]](
        a, scal, Int32(k), Int32(n), Int32(g), grid_dim=g, block_dim=LU_PIVOT_TPB
    )
    ctx.enqueue_function[lu_pivot_fin_kernel[W]](scal, piv, Int32(k), Int32(g), grid_dim=1, block_dim=LU_PIVOT_TPB)


def lu_swap_kernel[W: DType](a: QrWords[W], piv: I32Ptr, info: F32Ptr, scal: QrWords[W], act: QrWords[W], k: Int32, n: Int32):
    """`lu_swap_elem` for every column; column k's thread then runs step
    k's `lu_diag` (and act[k] = scal[1]) on the swapped pivot: the cell no
    other thread of the launch touches (cpu-gpu-cleanup c-decomp: was its
    own one-thread launch)."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(n):
        lu_swap_elem(a, piv, Int(k), j, Int(n))
        if j == Int(k):
            lu_diag(a, info, scal, Int(k), Int(n))
            act.unsafe_store(Int(k), scal.unsafe_load(1))


def lu_l_kernel[W: DType](a: QrWords[W], scal: QrWords[W], k: Int32, n: Int32):
    var i = Int(k) + 1 + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        lu_l_elem(a, scal, Int(k), i, Int(n))


def lu_update_kernel[W: DType](a: QrWords[W], scal: QrWords[W], k: Int32, n: Int32):
    var w = Int(n) - Int(k) - 1
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if w > 0 and t < w * w:
        lu_update_elem(a, scal, Int(k), Int(k) + 1 + t // w, Int(k) + 1 + t % w, Int(n))


# ---- the blocked LU (lane neural-pass32, 2026-10-01) ------------------------------------
#: The panel width (MOJOLEARN_XD_LU_PANEL, default LU_PANEL_NB; 0 keeps the
#: per-step route) and the trailing tile: LU_TILE x LU_TILE cells a block,
#: one thread per cell, the L slab (LU_TILE rows x NB) and the U slab (NB x
#: LU_TILE columns) in threadgroup memory.
comptime LU_PANEL_NB = 32
comptime LU_TILE = 16
comptime LU_TILE_TPB = LU_TILE * LU_TILE


def lu_panel_width() -> Int:
    """The blocked LU's panel width, LU_PANEL_NB (cgr-decomp: the
    MOJOLEARN_XD_LU_PANEL A/B switch is deleted)."""
    return LU_PANEL_NB


def lu_swap_cols_kernel[W: DType](
    a: QrWords[W], piv: I32Ptr, info: F32Ptr, scal: QrWords[W], act: QrWords[W], k: Int32, n: Int32, col_lo: Int32, col_hi: Int32
):
    """`lu_swap_elem` over the columns [col_lo, col_hi) of rows k and
    piv[k]: the panel's steps swap the panel's and the left columns at once,
    the trailing columns later, in the same order (`lu_apply_swaps_kernel`).
    Column k's thread then runs step k's `lu_diag` and act[k] = scal[1]
    (cpu-gpu-cleanup c-decomp: were two one-thread launches)."""
    var j = Int(col_lo) + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(col_hi):
        lu_swap_elem(a, piv, Int(k), j, Int(n))
        if j == Int(k):
            lu_diag(a, info, scal, Int(k), Int(n))
            act.unsafe_store(Int(k), scal.unsafe_load(1))


def lu_update_panel_kernel[W: DType](a: QrWords[W], scal: QrWords[W], k: Int32, n: Int32, col_hi: Int32):
    """`lu_update_elem` for the cells (i, j), k < i < n, k < j < col_hi: step
    k's update restricted to the panel's columns."""
    var kk = Int(k)
    var w = Int(col_hi) - kk - 1
    var h = Int(n) - kk - 1
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if w > 0 and h > 0 and t < h * w:
        lu_update_elem(a, scal, kk, kk + 1 + t // w, kk + 1 + t % w, Int(n))


def lu_apply_swaps_kernel[W: DType](a: QrWords[W], piv: I32Ptr, k0: Int32, k1: Int32, n: Int32):
    """One thread per trailing column j >= k1: the panel's swaps k0 .. k1 - 1
    applied to that column in order (`lu_swap_elem`, which the serial loop
    applied to every column at each step; a column's swaps are its own)."""
    var j = Int(k1) + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(n):
        for k in range(Int(k0), Int(k1)):
            lu_swap_elem(a, piv, k, j, Int(n))


def lu_trsm_kernel[W: DType](a: QrWords[W], act: QrWords[W], k0: Int32, k1: Int32, n: Int32):
    """One thread per trailing column j >= k1: the panel's U rows brought up
    to date. Row k (k0 < k < k1) receives the panel's earlier steps k' = k0
    .. k - 1 in order, each `lu_update_elem`'s statement with l = a[k, k']
    (the panel's multiplier) and a[k', j] already final (row k' done
    first), a step with act[k'] = 0 skipped: the serial loop's chain for
    that cell."""
    var nn = Int(n)
    var j = Int(k1) + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < nn:
        for k in range(Int(k0) + 1, Int(k1)):
            var acc = uflush(a.unsafe_load(k * nn + j))
            for kp in range(Int(k0), k):
                if not ueq(act.unsafe_load(kp), unum[W, 0.0]()):
                    var l = a.unsafe_load(k * nn + kp)
                    # the substitution cell's step (lane w530-t6), `lu_update_elem`'s words
                    acc = lu_take(l, uflush(a.unsafe_load(kp * nn + j)), uflush(acc))
            a.unsafe_store(k * nn + j, acc)


def lu_trail_tiled_kernel[W: DType](a: QrWords[W], act: QrWords[W], k0: Int32, k1: Int32, n: Int32, nb: Int32):
    """The trailing cells (i, j), i >= k1, j >= k1: the panel's steps k' =
    k0 .. k1 - 1 applied in order, each `lu_update_elem`'s statement with
    l = a[i, k'] and u = a[k', j] (both final), a step with act[k'] = 0
    skipped: the serial loop's chain for that cell, the operands staged
    through threadgroup memory a tile at a time instead of read from device
    memory once per step."""
    var nn = Int(n)
    var kk0 = Int(k0)
    var kk1 = Int(k1)
    var width = Int(nb)
    var tid = Int(thread_idx.x)
    var r = tid // LU_TILE
    var c = tid - r * LU_TILE
    var i0 = kk1 + Int(block_idx.y) * LU_TILE
    var j0 = kk1 + Int(block_idx.x) * LU_TILE
    var ls = stack_allocation[LU_TILE * LU_PANEL_NB, Scalar[W], address_space = AddressSpace.SHARED]()
    var us = stack_allocation[LU_PANEL_NB * LU_TILE, Scalar[W], address_space = AddressSpace.SHARED]()
    var acts = stack_allocation[LU_PANEL_NB, Scalar[W], address_space = AddressSpace.SHARED]()
    # the L slab: LU_TILE rows x width (unflushed, as the item reads l)
    var q = tid
    while q < LU_TILE * width:
        var rr = q // width
        var cc = q - rr * width
        var v = unum[W, 0.0]()
        if i0 + rr < nn:
            v = a.unsafe_load((i0 + rr) * nn + kk0 + cc)
        ls[unsafe_offset=q] = v
        q += LU_TILE_TPB
    # the U slab: width rows x LU_TILE columns (flushed, as the item reads u)
    q = tid
    while q < width * LU_TILE:
        var rr = q // LU_TILE
        var cc = q - rr * LU_TILE
        var v = unum[W, 0.0]()
        if j0 + cc < nn:
            v = uflush(a.unsafe_load((kk0 + rr) * nn + j0 + cc))
        us[unsafe_offset=q] = v
        q += LU_TILE_TPB
    if tid < width:
        acts[unsafe_offset=tid] = act.unsafe_load(kk0 + tid)
    barrier()
    var i = i0 + r
    var j = j0 + c
    if i < nn and j < nn:
        var acc = uflush(a.unsafe_load(i * nn + j))
        for kp in range(width):
            if not ueq(acts[unsafe_offset=kp], unum[W, 0.0]()):
                acc = lu_take(ls[unsafe_offset=r * width + kp], us[unsafe_offset=kp * LU_TILE + c], uflush(acc))
        a.unsafe_store(i * nn + j, acc)


# lane/neural-pass114 (2026-10-02): the trailing update with 4 x 4 cells a
# thread. `lu_trail_tiled_kernel` gives each thread ONE cell of a 16 x 16
# tile, so every staged operand feeds one multiply-add per thread (M4,
# lu_factor at 8192: 7.0 s, ~50 GFLOP/s). Here a block owns 64 x 64 cells
# and each thread 4 x 4 of them (rows r + 16a, columns c + 16b): every
# cell's chain is unchanged (the panel's steps in order, the same
# statement, a step with act = 0 skipped), so every word is the same.
# A 16 KB page (fits gate; the one-cell kernel otherwise);
# `MOJOLEARN_XD_LU_TRAIL_R4=0` restores it.
comptime LUR_R = 4
comptime LUR_T = LU_TILE * LUR_R
comptime LUR_BYTES = (2 * LUR_T * LU_PANEL_NB + LU_PANEL_NB) * 4
comptime LU_TRAIL_R4 = lib_smem_page_fits_for[TARGET_COLUMN, LUR_BYTES]()


def lu_trail_r4_kernel(a: F32Ptr, act: F32Ptr, k0: Int32, k1: Int32, n: Int32, nb: Int32):
    var nn = Int(n)
    var kk0 = Int(k0)
    var kk1 = Int(k1)
    var width = Int(nb)
    var tid = Int(thread_idx.x)
    var r = tid // LU_TILE
    var c = tid - r * LU_TILE
    var i0 = kk1 + Int(block_idx.y) * LUR_T
    var j0 = kk1 + Int(block_idx.x) * LUR_T
    var ls = stack_allocation[LUR_T * LU_PANEL_NB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var us = stack_allocation[LU_PANEL_NB * LUR_T, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var acts = stack_allocation[LU_PANEL_NB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    # the L slab: LUR_T rows x width (unflushed, as the item reads l)
    var q = tid
    while q < LUR_T * width:
        var rr = q // width
        var cc = q - rr * width
        var v = Float32(0)
        if i0 + rr < nn:
            v = a.unsafe_load((i0 + rr) * nn + kk0 + cc)
        ls[unsafe_offset=q] = v
        q += LU_TILE_TPB
    # the U slab: width rows x LUR_T columns (flushed, as the item reads u)
    q = tid
    while q < width * LUR_T:
        var rr = q // LUR_T
        var cc = q - rr * LUR_T
        var v = Float32(0)
        if j0 + cc < nn:
            v = ftz(a.unsafe_load((kk0 + rr) * nn + j0 + cc))
        us[unsafe_offset=q] = v
        q += LU_TILE_TPB
    if tid < width:
        acts[unsafe_offset=tid] = act.unsafe_load(kk0 + tid)
    barrier()
    var acc = SIMD[DType.float32, LUR_R * LUR_R](0)
    comptime for qa in range(LUR_R):
        comptime for qb in range(LUR_R):
            var i = i0 + r + qa * LU_TILE
            var j = j0 + c + qb * LU_TILE
            if i < nn and j < nn:
                acc[qa * LUR_R + qb] = ftz(a.unsafe_load(i * nn + j))
    for kp in range(width):
        if acts[unsafe_offset=kp] != Float32(0):
            var lv = SIMD[DType.float32, LUR_R]()
            var uv = SIMD[DType.float32, LUR_R]()
            comptime for qa in range(LUR_R):
                lv[qa] = ls[unsafe_offset=(r + qa * LU_TILE) * width + kp]
            comptime for qb in range(LUR_R):
                uv[qb] = us[unsafe_offset=kp * LUR_T + c + qb * LU_TILE]
            comptime for qa in range(LUR_R):
                comptime for qb in range(LUR_R):
                    acc[qa * LUR_R + qb] = ftz(identical_mul_add(-lv[qa], uv[qb], ftz(acc[qa * LUR_R + qb])))
    comptime for qa in range(LUR_R):
        comptime for qb in range(LUR_R):
            var i = i0 + r + qa * LU_TILE
            var j = j0 + c + qb * LU_TILE
            if i < nn and j < nn:
                a.unsafe_store(i * nn + j, acc[qa * LUR_R + qb])


# ---- the panel LU trailing kernels (lane neural-pass135, 2026-10-02) -----------------------------
#: The register-blocked trailing kernel: LU_RB x LU_RB cells a thread at
#: stride LU_TILE, so a block of LU_TILE x LU_TILE threads owns an
#: LU_RB_TILE x LU_RB_TILE tile; the L slab (LU_RB_TILE rows x NB, stored
#: k-major) and the U slab (NB x LU_RB_TILE columns) in threadgroup memory.
comptime LU_RB = 4
comptime LU_RB_TILE = LU_TILE * LU_RB
comptime LU_RB_SMEM_BYTES = (2 * LU_RB_TILE * LU_PANEL_NB + LU_PANEL_NB) * 4
comptime LU_RB_FITS = lib_smem_page_fits_for[TARGET_COLUMN, LU_RB_SMEM_BYTES]()


def lu_swaps_trsm_on() -> Bool:
    """Whether the trailing columns' swaps and U rows run as ONE
    `lu_swaps_trsm_kernel` launch (lane neural-pass135): MOJOLEARN_XD_LU_PANEL1=0
    restored `lu_apply_swaps_kernel` + `lu_trsm_kernel` (the A/B arm,
    deleted by cgr-decomp). (np135's one-block `lu_panel1_kernel` is not on
    main: a new one-block launch, refused by tools/hooks/no_host_routes.py.)"""
    return True


def lu_trail_rb_on() -> Bool:
    """Whether the trailing update runs `lu_trail_rb_kernel` (MOJOLEARN_XD_LU_
    TRAIL_RB=0, or MOJOLEARN_XD_LU_PANEL1=0, keeps `lu_trail_tiled_kernel`;
    a column whose shared limit cannot hold its page keeps it too)."""
    comptime if not LU_RB_FITS:
        return False
    return True


def lu_swaps_trsm_kernel[W: DType](a: QrWords[W], piv: I32Ptr, act: QrWords[W], k0: Int32, k1: Int32, n: Int32):
    """One thread per trailing column j >= k1: `lu_apply_swaps_kernel`'s
    swaps, then `lu_trsm_kernel`'s U rows, in one launch. Both touch column
    j only (the multipliers a[k, k'] they read are the panel's, final), so
    a column's statements and their order are the two kernels' exactly."""
    var nn = Int(n)
    var j = Int(k1) + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < nn:
        for k in range(Int(k0), Int(k1)):
            lu_swap_elem(a, piv, k, j, nn)
        for k in range(Int(k0) + 1, Int(k1)):
            var acc = uflush(a.unsafe_load(k * nn + j))
            for kp in range(Int(k0), k):
                if not ueq(act.unsafe_load(kp), unum[W, 0.0]()):
                    var l = a.unsafe_load(k * nn + kp)
                    # the substitution cell's step (lane w530-t6), `lu_update_elem`'s words
                    acc = lu_take(l, uflush(a.unsafe_load(kp * nn + j)), uflush(acc))
            a.unsafe_store(k * nn + j, acc)


def lu_trail_rb_kernel(a: F32Ptr, act: F32Ptr, k0: Int32, k1: Int32, n: Int32, nb: Int32):
    """`lu_trail_tiled_kernel` register-blocked: each thread owns LU_RB x
    LU_RB cells (rows i0 + ty + LU_TILE r, columns j0 + tx + LU_TILE c),
    every cell the panel's steps k' = k0 .. k1 - 1 in order, each
    `lu_update_elem`'s statement with l = a[i, k'] (unflushed) and
    u = ftz(a[k', j]), a step with act[k'] = 0 skipped: the same chain per
    cell as the tiled kernel and the serial loop, with LU_RB^2 fused
    multiply-adds per 2 LU_RB threadgroup loads instead of 1 per 2."""
    var nn = Int(n)
    var kk0 = Int(k0)
    var kk1 = Int(k1)
    var width = Int(nb)
    var tid = Int(thread_idx.x)
    var ty = tid // LU_TILE
    var tx = tid - ty * LU_TILE
    var i0 = kk1 + Int(block_idx.y) * LU_RB_TILE
    var j0 = kk1 + Int(block_idx.x) * LU_RB_TILE
    var ls = stack_allocation[LU_PANEL_NB * LU_RB_TILE, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var us = stack_allocation[LU_PANEL_NB * LU_RB_TILE, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var acts = stack_allocation[LU_PANEL_NB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    # the L slab, k-major: ls[k' * LU_RB_TILE + row] (unflushed, as the item reads l)
    var q = tid
    while q < LU_RB_TILE * width:
        var rr = q // width
        var cc = q - rr * width
        var v = Float32(0)
        if i0 + rr < nn:
            v = a.unsafe_load((i0 + rr) * nn + kk0 + cc)
        ls[unsafe_offset=cc * LU_RB_TILE + rr] = v
        q += LU_TILE_TPB
    # the U slab: us[k' * LU_RB_TILE + col] (flushed, as the item reads u)
    q = tid
    while q < width * LU_RB_TILE:
        var rr = q // LU_RB_TILE
        var cc = q - rr * LU_RB_TILE
        var v = Float32(0)
        if j0 + cc < nn:
            v = ftz(a.unsafe_load((kk0 + rr) * nn + j0 + cc))
        us[unsafe_offset=q] = v
        q += LU_TILE_TPB
    if tid < width:
        acts[unsafe_offset=tid] = act.unsafe_load(kk0 + tid)
    barrier()
    var acc = Array[Float32, LU_RB * LU_RB](fill=Float32(0))
    comptime for r in range(LU_RB):
        comptime for c in range(LU_RB):
            var i = i0 + ty + LU_TILE * r
            var j = j0 + tx + LU_TILE * c
            if i < nn and j < nn:
                acc[r * LU_RB + c] = ftz(a.unsafe_load(i * nn + j))
    for kp in range(width):
        if acts[unsafe_offset=kp] != Float32(0):
            var lv = Array[Float32, LU_RB](fill=Float32(0))
            var uv = Array[Float32, LU_RB](fill=Float32(0))
            comptime for r in range(LU_RB):
                lv[r] = ls[unsafe_offset=kp * LU_RB_TILE + ty + LU_TILE * r]
            comptime for c in range(LU_RB):
                uv[c] = us[unsafe_offset=kp * LU_RB_TILE + tx + LU_TILE * c]
            comptime for r in range(LU_RB):
                comptime for c in range(LU_RB):
                    acc[r * LU_RB + c] = ftz(identical_mul_add(-lv[r], uv[c], ftz(acc[r * LU_RB + c])))
    comptime for r in range(LU_RB):
        comptime for c in range(LU_RB):
            var i = i0 + ty + LU_TILE * r
            var j = j0 + tx + LU_TILE * c
            if i < nn and j < nn:
                a.unsafe_store(i * nn + j, acc[r * LU_RB + c])


def chol_diag_copy_kernel(a: F32Ptr, adiag: F32Ptr, n: Int32):
    """adiag[k] = a[k, k], one thread per k: the input diagonal's untouched
    copy that `chol_step_kernel`'s rows below the pivot start their chain from."""
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nn = Int(n)
    if k < nn:
        adiag.unsafe_store(k, a.unsafe_load(k * nn + k))


def chol_step_kernel(a: F32Ptr, adiag: F32Ptr, info: F32Ptr, j: Int32, n: Int32):
    """Column step j of `chol_serial`, one thread per row i >= j. Row j's
    thread is `chol_diag` (the info store, a[j, j] = sqrt(acc)); every row
    i > j forms the same pivot chain itself (the same fma chain, so the same
    d that `chol_diag` stores) and runs `chol_col_elem`'s statements with
    it. Reads only columns 0..j-1, final since their own steps.
    The chain starts from adiag[j], the input diagonal's untouched copy
    (`chol_diag_copy_kernel`), never from a[j, j]: row j's thread overwrites
    a[j, j] with sqrt(acc) in this same launch, so a row thread that read
    a[j, j] after that store started its chain from the root instead of the
    input and the device factor differed from the host's `chol_serial`
    (test_x_decomp_repeat chol GPU != host; the same race glm/impl/gram_solve.mojo
    `gs_chol_step_kernel` removed with its adiag copy on 2026-10-07)."""
    var jj = Int(j)
    var nn = Int(n)
    var i = jj + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= nn:
        return
    if i == jj:
        chol_diag(a, info, jj, nn)
        return
    var acc = ftz(adiag.unsafe_load(jj))
    for p in range(jj):
        var l = ftz(a.unsafe_load(jj * nn + p))
        acc = ftz(identical_mul_add(-l, l, acc))
    if not (acc > Float32(0)):
        acc = Float32(1)
    var d = sqrt0(acc)
    var s = ftz(a.unsafe_load(i * nn + jj))
    for p in range(jj):
        s = ftz(identical_mul_add(-ftz(a.unsafe_load(i * nn + p)), ftz(a.unsafe_load(jj * nn + p)), s))
    a.unsafe_store(i * nn + jj, div0(s, d))
    a.unsafe_store(jj * nn + i, Float32(0))


def cd_rows_kernel(w: F32Ptr, hht: F32Ptr, xht: F32Ptr, perm: I32Ptr, viol: F32Ptr, n: Int32, k: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        viol.unsafe_store(i, cd_row(w, hht, xht, perm, i, Int(k)))


# lane/apple-fast-rec-decomp (2026-10-04): the FAST + Apple guard of the
# recovered `-D MOJOLEARN_...` candidates in this file (FA_FAST_QRR deleted 2026-11-15;
# SVD_FAST_CHOLQR deleted 2026-10-09). IDENTICAL and every other vendor compile main's code.
comptime XD_FAST_APPLE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU

# TOMBSTONE: MOJOLEARN_SVD_FAST_CHOLQR (DROPPED-slower: rab3-svdcholqr istella 1782.1 -> 15378.0 ms, +762.9%) deleted 2026-10-09
# on lane/owed-deletions-D1 (CholeskyQR2 passes for linalg.svd's U, `cholqr_guard_kernel`); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_SVD_FAST_CHOLQR.patch; record in docs/TOMBSTONES.md.
#: Recovered candidate (lane/apple-fast-rec-decomp, 2026-10-04), default ON
#: since 2026-10-04 (OUTCOME below), FAST + Apple only. Source lane/apple-fast-decomp-linalg@74d52352b
#: (50d12a950). What it does: `DevExec.qr_r` uploads the caller's floats
#: straight to the device and runs `qr_factor` there, R downloaded once,
#: instead of copying all m x n values into a host List one `append` at a
#: time (FactorAnalysis's `k.qr_r(Xc)` at 1,000,000 x 220: 220 million host
#: appends) for `device_qr_r` to upload. Same kernels and slice count, so the
#: same R bits; only the host copy goes. Known: queued once as
#: dlin-fa-qrr-istella (lane/apple-fast-batch prebuilt arms); no recorded
#: result or failure. The factor-analysis lane's bigger levers are the
#: lane/apple-fast-fa candidates (lane apple-fast-rec-fa-robust), which may
#: drop the qr_r call; this keeps only the decomp-linalg part.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-04, lane/
#: apple-fast-rec-ab3 @ 0ca521cc5): factor-analysis istella 10391.5 -> 10254.8
#: ms; output digest identical. KEEP: the FAST + Apple default since then,
#: and since the 2026-10-05 merge the upload of `DevExec.qr_r` in every mode
#: (the host List staging is gone), so FA_FAST_QRR read by nothing went with
#: its rollback.
# TOMBSTONE: MOJOLEARN_FA_FAST_QRR_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at e0d53def90.
# Restore: git apply experiments/removed/MOJOLEARN_FA_FAST_QRR_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SVD_FAST_CHOLQR (DROPPED-slower: rab3-svdcholqr istella 1782.1 -> 15378.0 ms, +762.9%) deleted 2026-10-09
# on lane/owed-deletions-D1 (CholeskyQR2 passes for linalg.svd's U, `cholqr_guard_kernel`); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_SVD_FAST_CHOLQR.patch; record in docs/TOMBSTONES.md.


def orth_guard_kernel(r: F32Ptr, l: Int32):
    if block_idx.x == 0 and thread_idx.x == 0:
        orth_rank_guard(r, Int(l))


def trsm_kernel(a: F32Ptr, r: F32Ptr, q: F32Ptr, m: Int32, l: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(m):
        trsm_row(a, r, q, i, Int(l))


def orth_diag_kernel(r: F32Ptr, diag: F32Ptr, l: Int32):
    """diag[j] *= R[j, j] (after the rank guard, so a dependent column leaves
    0): one thread per column, the cell `orth_diag_cell`."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(l):
        orth_diag_cell(r, diag, j, Int(l))


def lasso_rows_kernel(
    g: F32Ptr, q: F32Ptr, w: F32Ptr, h: F32Ptr, its: F32Ptr, n: Int32, k: Int32, alpha: Float32,
    max_iter: Int32, tol: Float32, positive: Int32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        its.unsafe_store(i, lasso_row(g, q, w, h, i, Int(k), alpha, Int(max_iter), tol, positive != 0))


def lars_rows_kernel(g: F32Ptr, q: F32Ptr, w: F32Ptr, s: F32Ptr, na: F32Ptr, n: Int32, k: Int32, m: Int32, nnz: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        na.unsafe_store(i, lars_row(g, q, w, s, i, Int(k), Int(m), Int(nnz)))


def omp_rows_kernel(g: F32Ptr, q: F32Ptr, w: F32Ptr, s: F32Ptr, na: F32Ptr, n: Int32, k: Int32, nnz: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        na.unsafe_store(i, omp_row(g, q, w, s, i, Int(k), Int(nnz)))


def gamma_kernel(dst: F32Ptr, count: Int32, seed: UInt32, stream: UInt32, shape: Float32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        dst.unsafe_store(i, gamma_cell(i, seed, stream, shape))


def lda_rows_kernel(
    x: F32Ptr, ew: F32Ptr, d: F32Ptr, e: F32Ptr, s: F32Ptr, its: F32Ptr, n: Int32, k: Int32, v: Int32,
    prior: Float32, max_iter: Int32, tol: Float32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        its.unsafe_store(i, lda_doc_row(x, ew, d, e, s, i, Int(k), Int(v), prior, Int(max_iter), tol))


def dijkstra_kernel(
    rp: I32Ptr, adj: I32Ptr, wt: F32Ptr, dist: F32Ptr, heap: I32Ptr, pos: I32Ptr, reached: F32Ptr,
    n: Int32, row0: Int32, rows: Int32,
):
    """Isomap's geodesic rows row0 .. row0 + rows - 1 (unreached -1) through the one shortest-path body
    (x_decomp/graph_cells.mojo `sp_row`, lane w530-t7); dist is the full n x n, heap and pos are `rows` x n scratch
    (slot t = i - row0)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(rows):
        var i = Int(row0) + t
        var nn = Int(n)
        reached.unsafe_store(i, Float32(sp_row[False, False](
            rp, adj, wt, dist, heap, heap, heap, pos, heap, i, 0, i * nn, t * nn, t * nn, nn, Float32(-1),
            Float32(0))))


def barycenter_kernel(
    x: F32Ptr, y: F32Ptr, nbr: F32Ptr, wt: F32Ptr, s: F32Ptr, flags: F32Ptr, n: Int32, d: Int32, k: Int32, reg: Float32
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        flags.unsafe_store(i, barycenter_row(x, y, nbr, wt, s, i, Int(d), Int(k), reg))


def als_cg_kernel(
    c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, s: F32Ptr, steps: F32Ptr, n: Int32, m: Int32, f: Int32, reg: Float32,
    cg: Int32,
):
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u < Int(n):
        var none = c.unsafe_bitcast[Int32]()  # (a dense row reads no list; a pointer made from a number reads zeros on Apple)
        steps.unsafe_store(
            u, als_cg_row[ALS_STORED](c, y, yty, x, s, none, none, u, u, Int(m), Int(f), reg, Float32(0), Int(cg))
        )


def als_cg_listed_kernel[W: Int](
    c: F32Ptr, offsets: I32Ptr, places: I32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, s: F32Ptr, first: Int32, n: Int32,
    f: Int32, reg: Float32, alpha: Float32, cg: Int32,
):
    """Rows first .. first + n - 1 of a listed matrix (x_decomp/als_cells.mojo), one thread a row."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n):
        _ = als_cg_row[W](c, y, yty, x, s, offsets, places, Int(first) + t, t, 0, Int(f), reg, alpha, Int(cg))


# ---- ALS and LDA, one block per row (lane gap-lda-als, 2026-10-02)
#
# The board's als (factors=64) ran `als_kernel`, ONE THREAD per user/item:
# f*f + f = 4160 cells is past the team kernel's 4096-cell cap, so every row
# fell back to the serial accumulation, and the item half-sweep (4096 text
# columns over 86,626 users) timed out on every vendor. `als_block_kernel`
# is one block per row for any f: the cells accumulate in threadgroup memory
# when they fit (ALS_SH_CELLS, f <= 64: 16,640 B), else in the row's device
# scratch, each cell's sequence exactly `als_row`'s; the Cholesky runs column
# by column with the rows below the diagonal in parallel (each element's sum
# exactly `als_row_solve`'s, p ascending), the two triangular solves on one
# thread. C is read through strides (su, si), so the item half-sweep reads
# the user x item matrix in place (no transpose). Same bits as `als_row`.
comptime ALS_BLK_TPB = 256
#: Largest f*f + f kept in threadgroup memory (f <= 64): 16,640 B, the fits
#: gate of the threadgroup page (Apple allows 32 KB).
comptime ALS_SH_CELLS = 4160

comptime ShF32 = Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED]


@always_inline
def _ald[SH: Bool](sh: ShF32, g: F32Ptr, o: Int, q: Int) -> Float32:
    comptime if SH:
        return sh[unsafe_offset=q]
    else:
        return g.unsafe_load(o + q)


@always_inline
def _ast[SH: Bool](sh: ShF32, g: F32Ptr, o: Int, q: Int, v: Float32):
    comptime if SH:
        sh[unsafe_offset=q] = v
    else:
        g.unsafe_store(o + q, v)


@always_inline
def als_block_body[SH: Bool, W: Int](
    c: F32Ptr, offsets: I32Ptr, places: I32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, s: F32Ptr, flags: F32Ptr, sh: ShF32,
    bad: ShF32, u: Int, slot: Int, m: Int32, f: Int32, su: Int32, si: Int32, reg: Float32, alpha: Float32,
):
    """Row u of x_decomp/als_cells.mojo `als_row` by a block of ALS_BLK_TPB threads; SH: the f*f + f cells in threadgroup
    memory (`sh`), else at s[slot * (f*f + f)]. A dense C (ALS_STORED) has element (u, i) at c[u * su + i * si]; the
    listed forms read `offsets`, `places` and `alpha`, and neither m, su, si nor `flags`."""
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d1bf9a2e59.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
    var tid = Int(thread_idx.x)
    var ff = Int(f)
    var first = 0
    var last = Int(m)
    comptime if W != ALS_STORED:
        first = Int(offsets.unsafe_load(u))
        last = Int(offsets.unsafe_load(u + 1))
        if first == last:  # (nothing is listed: the right side is 0; every thread of the block leaves here)
            if tid == 0:
                for q in range(ff):
                    x.unsafe_store(u * ff + q, Float32(0))
            return
    var cells = ff * ff + ff
    var o = slot * cells
    var cc = tid
    while cc < cells:
        if cc < ff * ff:
            var v = Float32(0)
            comptime if W != ALS_RATED:
                v = yty.unsafe_load(cc)
            if cc // ff == cc % ff:
                v = add(v, reg)
            _ast[SH](sh, s, o, cc, v)
        else:
            _ast[SH](sh, s, o, cc, Float32(0))
        cc += ALS_BLK_TPB
    var cb = u * Int(su)
    var cs = Int(si)
    for e in range(first, last):
        var i = e
        var at = e
        comptime if W == ALS_STORED:
            at = cb + e * cs
        else:
            i = Int(places.unsafe_load(e))
        var conf = ftz(c.unsafe_load(at))
        comptime if W == ALS_STORED:
            if conf == Float32(0):
                continue
        var pos = als_aimed[W](conf)
        var cm1 = als_extra[W](conf, alpha)
        comptime if W != ALS_STORED:
            conf = als_aim[W](conf, cm1)
        cc = tid
        while cc < cells:
            if cc < ff * ff:
                var j = cc // ff
                var l = cc - j * ff
                var t = mul(cm1, y.unsafe_load(i * ff + j))
                _ast[SH](sh, s, o, cc, ftz(identical_mul_add(t, ftz(y.unsafe_load(i * ff + l)), ftz(_ald[SH](sh, s, o, cc)))))
            elif pos:
                var j = cc - ff * ff
                _ast[SH](sh, s, o, cc, ftz(identical_mul_add(conf, ftz(y.unsafe_load(i * ff + j)), ftz(_ald[SH](sh, s, o, cc)))))
            cc += ALS_BLK_TPB
    if tid == 0:
        bad[unsafe_offset=0] = Float32(0)
    dev_barrier()
    # Cholesky (lower, left-looking): the diagonal on thread 0, then the rows
    # below it in parallel; every element's sum p ascending, as als_row_solve
    for j in range(ff):
        if tid == 0:
            var acc = ftz(_ald[SH](sh, s, o, j * ff + j))
            for p in range(j):
                var l = ftz(_ald[SH](sh, s, o, j * ff + p))
                acc = ftz(identical_mul_add(-l, l, acc))
            if not (acc > Float32(0)):
                bad[unsafe_offset=0] = Float32(1)
            else:
                _ast[SH](sh, s, o, j * ff + j, sqrt0(acc))
        dev_barrier()
        if bad[unsafe_offset=0] != Float32(0):
            break
        var dj = _ald[SH](sh, s, o, j * ff + j)
        var r = j + 1 + tid
        while r < ff:
            var acc2 = ftz(_ald[SH](sh, s, o, r * ff + j))
            for p in range(j):
                acc2 = ftz(identical_mul_add(-ftz(_ald[SH](sh, s, o, r * ff + p)), ftz(_ald[SH](sh, s, o, j * ff + p)), acc2))
            _ast[SH](sh, s, o, r * ff + j, div0(acc2, dj))
            r += ALS_BLK_TPB
        dev_barrier()
    if tid != 0:
        return
    if bad[unsafe_offset=0] != Float32(0):
        for q in range(ff):
            comptime if W == ALS_STORED:
                x.unsafe_store(u * ff + q, Float32(0))
            else:
                x.unsafe_store(u * ff + q, _nd_nan())
        comptime if W == ALS_STORED:
            flags.unsafe_store(u, Float32(1))
        return
    var bb = ff * ff
    for a in range(ff):
        var acc = ftz(_ald[SH](sh, s, o, bb + a))
        for p in range(a):
            acc = ftz(identical_mul_add(-ftz(_ald[SH](sh, s, o, a * ff + p)), ftz(_ald[SH](sh, s, o, bb + p)), acc))
        _ast[SH](sh, s, o, bb + a, div0(acc, _ald[SH](sh, s, o, a * ff + a)))
    for aa in range(ff):
        var a = ff - 1 - aa
        var acc = ftz(_ald[SH](sh, s, o, bb + a))
        for p in range(a + 1, ff):
            acc = ftz(identical_mul_add(-ftz(_ald[SH](sh, s, o, p * ff + a)), ftz(_ald[SH](sh, s, o, bb + p)), acc))
        _ast[SH](sh, s, o, bb + a, div0(acc, _ald[SH](sh, s, o, a * ff + a)))
    for q in range(ff):
        x.unsafe_store(u * ff + q, _ald[SH](sh, s, o, bb + q))
    comptime if W == ALS_STORED:
        flags.unsafe_store(u, Float32(0))


def als_block_kernel[SH: Bool](
    c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, s: F32Ptr, flags: F32Ptr, n: Int32, m: Int32, f: Int32,
    su: Int32, si: Int32, reg: Float32,
):
    """`als_block_body` for row u = block_idx.x of a dense C."""
    var sh = stack_allocation[ALS_SH_CELLS if SH else 1, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var bad = stack_allocation[1, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var u = Int(block_idx.x)
    var none = c.unsafe_bitcast[Int32]()  # (a dense row reads no list: as in `als_cg_kernel`)
    als_block_body[SH, ALS_STORED](c, none, none, y, yty, x, s, flags, sh, bad, u, u, m, f, su, si, reg, Float32(0))


def als_listed_kernel[SH: Bool, W: Int](
    c: F32Ptr, offsets: I32Ptr, places: I32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, s: F32Ptr, first: Int32, f: Int32,
    reg: Float32, alpha: Float32,
):
    """`als_block_body` for row first + block_idx.x of a listed matrix."""
    var sh = stack_allocation[ALS_SH_CELLS if SH else 1, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var bad = stack_allocation[1, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var slot = Int(block_idx.x)
    als_block_body[SH, W](
        c, offsets, places, y, yty, x, s, s, sh, bad, Int(first) + slot, slot, Int32(0), f, Int32(0), Int32(0), reg, alpha
    )


def als_scratch(n: Int, f: Int) -> Int:
    """Device scratch floats `launch_als_rows` needs: none when the cells fit
    threadgroup memory, else f*f + f per row."""
    var cells = f * f + f
    return 0 if cells <= ALS_SH_CELLS else n * cells


# TOMBSTONE: MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d1bf9a2e59.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.


def launch_als_rows(
    ctx: DeviceContext, c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, s: F32Ptr, flags: F32Ptr, n: Int, m: Int,
    f: Int, su: Int, si: Int, reg: Float32,
) raises:
    """Every row's `als_row`, one block per row (`als_block_kernel`).
    (cgr-decomp: the MOJOLEARN_XD_ALS_BLOCK=0 A/B arm is deleted.)"""
    if n <= 0:
        return
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d1bf9a2e59.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
    if f * f + f <= ALS_SH_CELLS:
        comptime k_sh = als_block_kernel[True]
        ctx.enqueue_function[k_sh](
            c, y, yty, x, s, flags, Int32(n), Int32(m), Int32(f), Int32(su), Int32(si), reg,
            grid_dim=n, block_dim=ALS_BLK_TPB,
        )
    else:
        comptime k_g = als_block_kernel[False]
        ctx.enqueue_function[k_g](
            c, y, yty, x, s, flags, Int32(n), Int32(m), Int32(f), Int32(su), Int32(si), reg,
            grid_dim=n, block_dim=ALS_BLK_TPB,
        )


def launch_als_listed[W: Int](
    ctx: DeviceContext, c: F32Ptr, offsets: I32Ptr, places: I32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, s: F32Ptr, n: Int,
    most: Int, f: Int, reg: Float32, alpha: Float32, cg: Int,
) raises:
    """Every row of a listed matrix (XD_ALS_ROWS; x_decomp/als_cells.mojo W), queued: the exact solve (`cg` 0), a block a
    row as `launch_als_rows`, or `cg` steps of conjugate gradients from the rows x holds, as `als_cg_kernel`. `s`: the
    scratch of `most` rows (`als_listed_words` each), which the exact solve in shared memory does not use."""
    var room = n if cg < 1 and f * f + f <= ALS_SH_CELLS else max(most, 1)
    var first = 0
    while first < n:  # driver-loop: over the ranges of rows that share the scratch (one unless the rows are many)
        var count = min(room, n - first)
        if cg > 0:
            comptime k_cg = als_cg_listed_kernel[W]
            ctx.enqueue_function[k_cg](
                c, offsets, places, y, yty, x, s, Int32(first), Int32(count), Int32(f), reg, alpha, Int32(cg),
                grid_dim=_blocks(count), block_dim=TPB,
            )
        elif f * f + f <= ALS_SH_CELLS:
            comptime k_sh = als_listed_kernel[True, W]
            ctx.enqueue_function[k_sh](
                c, offsets, places, y, yty, x, s, Int32(first), Int32(f), reg, alpha, grid_dim=count,
                block_dim=ALS_BLK_TPB,
            )
        else:
            comptime k_g = als_listed_kernel[False, W]
            ctx.enqueue_function[k_g](
                c, offsets, places, y, yty, x, s, Int32(first), Int32(f), reg, alpha, grid_dim=count,
                block_dim=ALS_BLK_TPB,
            )
        first += count


# The board's lda/text (86,626 documents x 4,096 bins) ran `lda_rows_kernel`,
# ONE THREAD per document scanning all v words twice per inner iteration
# (550 s on MI325X, the race ceiling on Apple). `lda_block_kernel` is one
# block per document: the document's nonzero words (ftz(x) != 0, ascending)
# compacted once into threadgroup memory, norm_phi per word in parallel (its
# topic fold ascending, as `lda_doc_row`), each topic's word fold on its own
# thread over the compacted words ascending (the cell's skip of zero counts,
# so the same sequence), the total, digamma and change on thread 0 in topic
# order. Same bits as `lda_doc_row`. A document past LDA_NNZ_CAP nonzeros
# keeps the per-word scan through its device scratch row (same sequence).
comptime LDA_BLK_TPB = 128
#: Nonzero words kept in threadgroup memory (index + norm_phi ratio: 16 KB).
comptime LDA_NNZ_CAP = 2048
#: Largest n_components the block kernel carries (3 x 1 KB of topic state).
comptime LDA_K_CAP = 256


def lda_block_kernel(
    x: F32Ptr, ew: F32Ptr, d: F32Ptr, e: F32Ptr, s: F32Ptr, its: F32Ptr, n: Int32, k: Int32, v: Int32,
    prior: Float32, max_iter: Int32, tol: Float32,
):
    var i = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var kk = Int(k)
    var vv = Int(v)
    var base = i * kk
    var sb = i * (vv + kk)
    var xb = i * vv
    var eps = Float32(2.220446049250313e-16)
    var idx = stack_allocation[LDA_NNZ_CAP, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var sw = stack_allocation[LDA_NNZ_CAP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var ds = stack_allocation[LDA_K_CAP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var es = stack_allocation[LDA_K_CAP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var dif = stack_allocation[LDA_K_CAP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var cnt = stack_allocation[LDA_BLK_TPB + 1, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var misc = stack_allocation[2, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var t0 = tid
    while t0 < kk:
        ds[unsafe_offset=t0] = d.unsafe_load(base + t0)
        es[unsafe_offset=t0] = e.unsafe_load(base + t0)
        t0 += LDA_BLK_TPB
    # the nonzero words, ascending: contiguous segments, counts, offsets
    var seg = (vv + LDA_BLK_TPB - 1) // LDA_BLK_TPB
    var lo = tid * seg
    var hi = lo + seg
    if hi > vv:
        hi = vv
    var mine = 0
    for w in range(lo, hi):
        if ftz(x.unsafe_load(xb + w)) != Float32(0):
            mine += 1
    cnt[unsafe_offset=tid] = Int32(mine)
    barrier()
    if tid == 0:
        var run = 0
        for t in range(LDA_BLK_TPB):
            var cn = Int(cnt[unsafe_offset=t])
            cnt[unsafe_offset=t] = Int32(run)
            run += cn
        cnt[unsafe_offset=LDA_BLK_TPB] = Int32(run)
    barrier()
    var nnz = Int(cnt[unsafe_offset=LDA_BLK_TPB])
    var compact = nnz <= LDA_NNZ_CAP
    if compact:
        var at = Int(cnt[unsafe_offset=tid])
        for w in range(lo, hi):
            if ftz(x.unsafe_load(xb + w)) != Float32(0):
                idx[unsafe_offset=at] = Int32(w)
                at += 1
    barrier()
    var it = 0
    for _ in range(Int(max_iter)):
        it += 1
        # norm_phi per word (topics ascending), x_w / (norm_phi_w + eps)
        if compact:
            var j = tid
            while j < nnz:
                var w = Int(idx[unsafe_offset=j])
                var xw = ftz(x.unsafe_load(xb + w))
                var acc = Float32(0)
                for t in range(kk):
                    acc = ftz(identical_mul_add(ftz(es[unsafe_offset=t]), ftz(ew.unsafe_load(t * vv + w)), acc))
                sw[unsafe_offset=j] = div0(xw, add(acc, eps))
                j += LDA_BLK_TPB
        else:
            var w = tid
            while w < vv:
                var xw = ftz(x.unsafe_load(xb + w))
                if xw != Float32(0):
                    var acc = Float32(0)
                    for t in range(kk):
                        acc = ftz(identical_mul_add(ftz(es[unsafe_offset=t]), ftz(ew.unsafe_load(t * vv + w)), acc))
                    s.unsafe_store(sb + w, div0(xw, add(acc, eps)))
                w += LDA_BLK_TPB
        dev_barrier()
        # each topic's fold over the words ascending
        var t = tid
        while t < kk:
            var acc = Float32(0)
            var eb = t * vv
            if compact:
                for j in range(nnz):
                    acc = ftz(identical_mul_add(ftz(sw[unsafe_offset=j]), ftz(ew.unsafe_load(eb + Int(idx[unsafe_offset=j]))), acc))
            else:
                for w in range(vv):
                    if ftz(x.unsafe_load(xb + w)) == Float32(0):
                        continue
                    acc = ftz(identical_mul_add(ftz(s.unsafe_load(sb + w)), ftz(ew.unsafe_load(eb + w)), acc))
            var dt = add(mul(es[unsafe_offset=t], acc), prior)
            var old = ds[unsafe_offset=t]
            ds[unsafe_offset=t] = dt
            dif[unsafe_offset=t] = abs(sub(old, dt))
            t += LDA_BLK_TPB
        barrier()
        if tid == 0:
            var total = Float32(0)
            for q in range(kk):
                total = add(total, ds[unsafe_offset=q])
            misc[unsafe_offset=0] = digamma(total)
            var change = Float32(0)
            for q in range(kk):
                change = add(change, dif[unsafe_offset=q])
            misc[unsafe_offset=1] = Float32(1) if div0(change, Float32(kk)) < tol else Float32(0)
        barrier()
        var psi_total = misc[unsafe_offset=0]
        t = tid
        while t < kk:
            es[unsafe_offset=t] = exp_c(sub(digamma(ds[unsafe_offset=t]), psi_total))
            t += LDA_BLK_TPB
        var stop = misc[unsafe_offset=1] != Float32(0)
        barrier()
        if stop:
            break
    t0 = tid
    while t0 < kk:
        d.unsafe_store(base + t0, ds[unsafe_offset=t0])
        e.unsafe_store(base + t0, es[unsafe_offset=t0])
        t0 += LDA_BLK_TPB
    if tid == 0:
        its.unsafe_store(i, Float32(it))


def launch_lda_rows(
    ctx: DeviceContext, x: F32Ptr, ew: F32Ptr, d: F32Ptr, e: F32Ptr, s: F32Ptr, its: F32Ptr, n: Int, k: Int, v: Int,
    prior: Float32, max_iter: Int, tol: Float32,
) raises:
    """Every document's `lda_doc_row`: one block per document
    (`lda_block_kernel`) for k <= LDA_K_CAP, else one thread per document.
    s: n * (v + k) floats of scratch."""
    if n <= 0:
        return
    if k <= LDA_K_CAP:
        ctx.enqueue_function[lda_block_kernel](
            x, ew, d, e, s, its, Int32(n), Int32(k), Int32(v), prior, Int32(max_iter), tol,
            grid_dim=n, block_dim=LDA_BLK_TPB,
        )
    else:
        ctx.enqueue_function[lda_rows_kernel](
            x, ew, d, e, s, its, Int32(n), Int32(k), Int32(v), prior, Int32(max_iter), tol,
            grid_dim=_blocks(n), block_dim=TPB,
        )


# LatentDirichletAllocation._approx_bound's word term built 16 n x v term
# matrices plus their max, exp sums and logs (about 22 n x v buffers live:
# 31 GB at the text block, the L40S CUDA_ERROR_OUT_OF_MEMORY). This cell is
# the same chain of `ew_cell` calls per (i, w) with nothing stored but the
# product: terms_t = (0 + ddt[i, t]) + dcomp[t, w], their running max over t
# ascending, acc = sum_t exp(term_t - max) (t ascending, from 0), then
# x * (log_floor(acc, floor) + max). The caller folds it with the kit's own
# total (rowsum, then colsum), so the bound is the same bits.
def lda_bound_kernel(
    x: F32Ptr, ddt: F32Ptr, dcomp: F32Ptr, dst: F32Ptr, n: Int32, k: Int32, v: Int32, floor: Float32
):
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var vv = Int(v)
    var kk = Int(k)
    if c >= Int(n) * vv:
        return
    var i = c // vv
    var w = c - i * vv
    var z = Float32(0)
    var mx = Float32(0)
    for t in range(kk):
        var term = ew_cell(OP_ADD, ew_cell(OP_ADD, z, ddt.unsafe_load(i * kk + t), z, z), dcomp.unsafe_load(t * vv + w), z, z)
        mx = term if t == 0 else ew_cell(OP_MAX, mx, term, z, z)
    var acc = Float32(0)
    for t in range(kk):
        var term = ew_cell(OP_ADD, ew_cell(OP_ADD, z, ddt.unsafe_load(i * kk + t), z, z), dcomp.unsafe_load(t * vv + w), z, z)
        acc = ew_cell(OP_ADD, acc, ew_cell(OP_EXP, ew_cell(OP_SUB, term, mx, z, z), z, z, z), z, z)
    var lse = ew_cell(OP_ADD, ew_cell(OP_LOGS, acc, z, z, floor), mx, z, z)
    dst.unsafe_store(c, ew_cell(OP_MUL, x.unsafe_load(c), lse, z, z))


def launch_lda_bound(
    ctx: DeviceContext, x: F32Ptr, ddt: F32Ptr, dcomp: F32Ptr, dst: F32Ptr, n: Int, k: Int, v: Int, floor: Float32
) raises:
    if n * v <= 0:
        return
    ctx.enqueue_function[lda_bound_kernel](
        x, ddt, dcomp, dst, Int32(n), Int32(k), Int32(v), floor, grid_dim=_blocks(n * v), block_dim=TPB,
    )


def _blocks(count: Int) -> Int:
    return (count + TPB - 1) // TPB if count > 0 else 1


# ---- host <-> device transfers through a pinned stage (lane neural-pass27, 2026-10-01)
#
# Measured on the Apple M4 through Mojo's Metal context, per 64 MB: a raw
# host-pointer upload costs ~20 ms the first time a host region is used (every
# fresh numpy array) and 1.5 ms warm; a device-to-host-pointer download ~21 ms
# every time; a pinned host buffer DMAs both ways in 2-3 ms, the CPU writes it
# at full speed, and the CPU reads it at ~3 GB/s on one thread (it is
# write-combined) but at 10 GB/s and more on four or more threads; a raw
# upload of a fresh array, on the other hand, is 1.6-2.4 ms, faster than a
# staged one. So on the Apple column every DOWNLOAD of at least XD_STAGE_MIN
# floats goes in chunks through ONE pinned stage of XD_STAGE_FLOATS: DMA out,
# then a read over host tasks; uploads stay raw. Copies only: no bit moves.
# MOJOLEARN_XD_STAGE=0 keeps the raw download on Apple; MOJOLEARN_XD_STAGE=1
# turns the stage on elsewhere (NVIDIA and AMD copy pageable memory at tens
# of GB/s and are not measured).
comptime XD_STAGE_FLOATS = 1 << 24
comptime XD_STAGE_MIN = 1 << 18


struct _XdStage(Defaultable, Movable):
    var buf: Optional[HostBuffer[DType.float32]]
    var lock: List[Int64]

    def __init__(out self):
        # SharedSlot may construct a losing candidate: no device work here.
        self.buf = Optional[HostBuffer[DType.float32]]()
        self.lock = List[Int64](length=1, fill=Int64(0))


#: one stage a numeric mode, as the context it is made on (core/session_queue.mojo XDECOMP_CTX_SLOT)
comptime X_DECOMP_STAGE = SharedSlot[_XdStage, ("MojolearnXDecompStageIdenticalV2"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXDecompStageFastV2"), 2]


def _xd_staged(n: Int) -> Bool:
    if n < XD_STAGE_MIN:
        return False
    comptime if TARGET_COLUMN == COLUMN_APPLE:
        return True
    return False


def _xd_stage_ptr(ctx: DeviceContext) raises -> F32Ptr:
    """The pinned stage; caller holds its lease through DMA and the host copy."""
    var slot = X_DECOMP_STAGE.get_or_create_ptr()
    if not slot[].buf:
        var buf = ctx.enqueue_create_host_buffer[DType.float32](XD_STAGE_FLOATS)
        ctx.synchronize()
        slot[].buf = buf^
    return F32Ptr(unsafe_from_address=Int(slot[].buf.value().unsafe_ptr()))


def _xd_read_out(dst: F32Ptr, src: F32Ptr, n: Int):
    """`memcpy(dst, src, n)`: the one read of pinned memory (one thread;
    cpu-gpu-cleanup c-decomp removed the host-task split)."""
    unsafe_memcpy(dest=dst, src=src, count=n)


def _up_into(ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], p: F32Ptr, n: Int) raises:
    """Host floats into `buf[0, n)`: the raw host-pointer copy. Measured on
    the M4 a fresh 64 MB array uploads this way in 1.6-2.4 ms (only the
    process's first upload pays ~9-20 ms); a memcpy-plus-DMA stage took
    4.3 ms, so uploads are not staged. THE FOLD X WORD (core/fold_x_device.mojo; lane vdf-scope-cluster6): a
    negative `p` names a model-selection fold's x_prep store slot, copied device to device (the KernelPCA
    eigensolver's resident route reads its fit X through the kit's upload here)."""
    if n > 0:
        if Int(p) < 0:
            fold_x_fill(ctx, buf, Int(p), n)
            return
        ctx.enqueue_copy(dst_buf=buf.create_sub_buffer[DType.float32](0, n), src_ptr=p)


def _up(ctx: DeviceContext, p: F32Ptr, n: Int) raises -> DeviceBuffer[DType.float32]:
    var buf = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
    _up_into(ctx, buf, p, n)
    return buf^


def _up_fold_x(ctx: DeviceContext, p: F32Ptr, n: Int) raises -> DeviceBuffer[DType.float32]:
    """`_up` of an X address word: host words (the upload, unchanged) or,
    for a negative word, one device copy of the fold slot it names
    (core/fold_x_device.mojo `fold_x_fill`)."""
    if Int(p) >= 0:
        return _up(ctx, p, n)
    var buf = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
    fold_x_fill(ctx, buf, Int(p), n)
    return buf^


def _up_i(ctx: DeviceContext, p: I32Ptr, n: Int) raises -> DeviceBuffer[DType.int32]:
    var buf = ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=buf.create_sub_buffer[DType.int32](0, n), src_ptr=p)
    return buf^


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], p: F32Ptr, n: Int) raises:
    if n <= 0:
        return
    if not _xd_staged(n):
        ctx.enqueue_copy(dst_ptr=p, src_buf=buf.create_sub_buffer[DType.float32](0, n))
        return
    var slot = X_DECOMP_STAGE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_wait_lock(lock)  # lane concurrency: held across DMA waits, so a waiter yields instead of spinning
    try:
        # One lease spans first publication and every chunk's DMA, wait and
        # host read. Another caller must not overwrite the shared stage while
        # this call is still consuming it. The measured transfer path stays.
        var stage = _xd_stage_ptr(ctx)
        var off = 0
        while off < n:
            var cnt = min(XD_STAGE_FLOATS, n - off)
            ctx.enqueue_copy(dst_ptr=stage, src_buf=buf.create_sub_buffer[DType.float32](off, cnt))
            ctx.synchronize()
            _xd_read_out(p.unsafe_offset(off), stage, cnt)
            off += cnt
    finally:
        shared_slot_unlock(lock)


def _down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], p: I32Ptr, n: Int) raises:
    if n > 0:
        ctx.enqueue_copy(dst_ptr=p, src_buf=buf.create_sub_buffer[DType.int32](0, n))


def _p[W: DType](buf: DeviceBuffer[W]) -> QrWords[W]:
    """A device buffer's address as the cells' pointer type."""
    return QrWords[W](unsafe_from_address=Int(buf.unsafe_ptr()))


def _pj_blocks(count: Int) -> Int:
    return (count + PJ_TPB - 1) // PJ_TPB if count > 0 else 1


def _pj_off_blocks(n: Int) -> Int:
    return max((n + RR_OFF_TPB - 1) // RR_OFF_TPB, 1)


# TOMBSTONE: DevExec._eigh_par_on's per-sweep convergence read (`_eigh_par_test`, three scalars and a wait before
# every sweep) and the block Jacobi's `_eigh_block_test` deleted 2026-11-09 by lane n9-decomp-eigh-families: every
# dense eigh is the executor op x_decomp/eigh_ops.mojo `eigh_op_sym` (the test on the device, no wait).
# Code recoverable at the lane's parent commit (git log --grep 'n9: DevExec eigh').
#
# Lane perf-decomp-eigh (2026-11-13): `_eigh_par_test` is restored with the multi-block round-robin Jacobi
# (`DevExec._eigh_par_dev`). n9 had made the one-block batched Jacobi (`eigh_op_dense`, ONE block of RR_OFF_TPB
# threads for the whole n x n solve) the dense eigh for 33 <= n < TD_MIN_N and the fallback of every refused
# tridiagonal solve (a singular covariance: repeated zero eigenvalues), at any n. Measured on candidate
# 4c2340386abc against 0.8.66 (owed record 2026-11-13): min-cov-det/istella fit NVIDIA 303881 -> 2707673 ms
# (8.91x; AMD smoke timeout), isomap smoke timeout on NVIDIA; both run pinvh / dense eigh on 220-wide or
# n_samples-wide singular matrices. 0.8.55 / 0.8.66 ran this route.
def _eigh_par_test(
    ctx: DeviceContext,
    mut da: DeviceBuffer[DType.float32],
    mut doff: DeviceBuffer[DType.float32],
    mut dpart: DeviceBuffer[DType.float32],
    mut dfold: DeviceBuffer[DType.float32],
    mut hfold: HostBuffer[DType.float32],
    n: Int,
) raises -> SIMD[DType.float32, 4]:
    """The round-robin eigh's convergence test on the device: the block
    trees of the rows' off-diagonal squares and a_kk^2 (a_kk left in
    doff[2 n, 3 n)), then the tree past the blocks (x_decomp/rr.mojo
    `rr_off_fold`, the host column's order). Returns (off, diag, ran, 0);
    ran < 0 is a dispatch that did not run (the buffers are filled -1)."""
    var nb = _pj_off_blocks(n)
    enqueue_fill(ctx, dpart, Float32(-1.0))
    enqueue_fill(ctx, dfold, Float32(-1.0))
    ctx.enqueue_function[eigh_par_off_part_kernel](
        da.unsafe_ptr(), doff.unsafe_ptr(), dpart.unsafe_ptr(), Int32(n), grid_dim=nb, block_dim=RR_OFF_TPB
    )
    ctx.enqueue_function[eigh_par_off_fold_kernel](
        dpart.unsafe_ptr(), dfold.unsafe_ptr(), Int32(nb), grid_dim=1, block_dim=RR_OFF_TPB
    )
    ctx.enqueue_copy(dst_ptr=hfold.unsafe_ptr(), src_buf=dfold)
    ctx.synchronize()
    var p = hfold.unsafe_ptr()
    return SIMD[DType.float32, 4](p.unsafe_load(0), p.unsafe_load(1), p.unsafe_load(2), Float32(0.0))


# Lane w697d: a solve that returns with work queued hands the buffers that work reads to its caller, moved in one of
# these structs; the caller names it past its own next wait (Mojo frees a buffer at its last name, and a backend may
# free the memory while the queue still reads it).


struct EighTail(Movable):
    """What an eigh's queued tail (sign flip, ascending order, unscale) reads:
    the unordered vectors, the unordered values with the order's positions
    behind them, and the range scale's factors."""
    var vecs: DeviceBuffer[DType.float32]
    var vals: DeviceBuffer[DType.float32]
    var fac: DeviceBuffer[DType.float32]

    def __init__(
        out self, var vecs: DeviceBuffer[DType.float32], var vals: DeviceBuffer[DType.float32],
        var fac: DeviceBuffer[DType.float32],
    ):
        self.vecs = vecs^
        self.vals = vals^
        self.fac = fac^


struct EighBatch(Movable):
    """A queued batched Jacobi (`DevExec._eigh_batch_enq`): its status word
    and the buffers its launches read."""
    var status: DeviceBuffer[DType.int32]
    var gate: DeviceBuffer[DType.int32]
    var scratch: DeviceBuffer[DType.float32]

    def __init__(
        out self, var status: DeviceBuffer[DType.int32], var gate: DeviceBuffer[DType.int32],
        var scratch: DeviceBuffer[DType.float32],
    ):
        self.status = status^
        self.gate = gate^
        self.scratch = scratch^


struct SvdRounds[W: DType](Movable):
    """What the queued end of `DevExec._svd_rounds` reads."""
    var r: DeviceBuffer[Self.W]  # (one column: no sweep, so no wait, between its transpose and the return)
    var rt: DeviceBuffer[Self.W]
    var fac: DeviceBuffer[Self.W]

    def __init__(
        out self, var r: DeviceBuffer[Self.W], var rt: DeviceBuffer[Self.W],
        var fac: DeviceBuffer[Self.W],
    ):
        self.r = r^
        self.rt = rt^
        self.fac = fac^


struct SvdTail[W: DType](Movable):
    """What the queued order of `DevExec.svd_desc_into` reads."""
    var s: DeviceBuffer[Self.W]
    var vt: DeviceBuffer[Self.W]
    var gate: DeviceBuffer[DType.int32]
    var pos: DeviceBuffer[DType.int32]
    var bad: DeviceBuffer[DType.int32]

    def __init__(
        out self, var s: DeviceBuffer[Self.W], var vt: DeviceBuffer[Self.W],
        var gate: DeviceBuffer[DType.int32], var pos: DeviceBuffer[DType.int32], var bad: DeviceBuffer[DType.int32],
    ):
        self.s = s^
        self.vt = vt^
        self.gate = gate^
        self.pos = pos^
        self.bad = bad^


def gemm_scratch(m: Int, k: Int, n: Int) -> Int:
    """Floats of partial-sum scratch `launch_gemm` needs (0: none)."""
    # TOMBSTONE: MOJOLEARN_IDN_XD_KIT_GEMM (noise) deleted 2026-10-11 by 2256fff37; code recoverable at 2256fff37^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_XD_KIT_GEMM.patch
    var nb = (k + FOLD_BLOCK - 1) // FOLD_BLOCK
    return nb * m * n if nb > 1 else 0


#: lane/apple-fast-gap-linalg2-pca (2026-10-03): DECOMP_FAST_GEMM_MMA, the FAST +
#: Apple default (M3 A/B, one run per arm: randomized-svd istella 711 -> 533 ms,
#: taxi -1.3%, nmf istella 8,155 -> 6,333 ms, reconstruction errors the same;
#: tags gl2p-rsvd-gemmmma-istella, -taxi, gl2p-nmf-gemmmma-istella).
#: The kit's GEMM (`launch_gemm`: one thread per output cell and FOLD_BLOCK
#: slice, scalar loads, no tiling) on the Apple matrix unit instead
#: (`gemm/afn_apple_fast.mojo::afn_gemm_mma_kernel`, 64 x 64 tiles, any of
#: the four transposes through its strides). A grid of fewer than
#: DFG_BLOCK_TARGET blocks with a long k (randomized_svd's A^T Q, NMF's
#: W^T X: a few output tiles over a million rows) splits k into row ranges
#: summed with f32 atomics into a zeroed C. FAST + Apple only; the sum order
#: is the matrix unit's (FAST's fold order is free).
# TOMBSTONE: MOJOLEARN_DECOMP_FAST_GEMM_MMA_OFF (old path, EXP:435 DROPPED-slower; the FAST Apple MMA GEMM is the default) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at f899386021.
# Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_GEMM_MMA_OFF.patch; record in docs/TOMBSTONES.md.
# (`comptime DECOMP_FAST_GEMM_MMA = AFN_GEMM_APPLE` is in the leaf x_decomp/fast_gates.mojo, imported above and still
# found under this module's name: the MCD switch there reads it, and a switch leaf must not import this module.)
# (DFG_BLOCK_TARGET and DFG_MIN_SPLIT_STEPS are in x_decomp/cells.mojo, imported above; the launcher
# `_launch_gemm_mma` is in the fast-only x_decomp/device_fast.mojo, imported inside `launch_gemm`'s
# `comptime if DECOMP_FAST_GEMM_MMA` branch.)


def launch_gemm[W: DType](
    ctx: DeviceContext, a: QrWords[W], b: QrWords[W], c: QrWords[W], p: QrWords[W], m: Int, k: Int, n: Int, ta: Bool, tb: Bool
) raises:
    """C = op(A) op(B) on device pointers, enqueued (no sync): FOLD_BLOCK
    partial sums then the fold past one block (DEVIATIONS 5300/5301)."""
    # TOMBSTONE: MOJOLEARN_DECOMP_FAST_GEMM_TILED (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
    # Tried: the tiled kernel ahead of the MMA route in launch_gemm.
    # Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_GEMM_TILED.patch; record in docs/TOMBSTONES.md.
    comptime if DECOMP_FAST_GEMM_MMA and W == DType.float32:
        from x_decomp.device_fast import _launch_gemm_mma
        if m > 0 and n > 0 and k > 0:
            _launch_gemm_mma(ctx, rebind[F32Ptr](a), rebind[F32Ptr](b), rebind[F32Ptr](c), m, k, n, ta, tb)
            return
    # TOMBSTONE: MOJOLEARN_IDN_XD_KIT_GEMM (noise) deleted 2026-10-11 by 2256fff37; code recoverable at 2256fff37^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_XD_KIT_GEMM.patch
    launch_gemm_ordered(ctx, a, b, c, p, m, k, n, ta, tb)


def launch_gemm_ordered[W: DType](
    ctx: DeviceContext, a: QrWords[W], b: QrWords[W], c: QrWords[W], p: QrWords[W], m: Int, k: Int, n: Int, ta: Bool, tb: Bool
) raises:
    """The existing per-cell ordered fold, including in FAST precision-sensitive callers."""
    var nb = (k + FOLD_BLOCK - 1) // FOLD_BLOCK
    if nb > 1:
        ctx.enqueue_function[gemm_part_kernel[W]](
            a, b, p, Int32(m), Int32(k), Int32(n),
            Int32(1 if ta else 0), Int32(1 if tb else 0), Int32(nb), grid_dim=_blocks(nb * m * n), block_dim=TPB,
        )
        ctx.enqueue_function[fold_kernel[W]](p, c, Int32(m * n), Int32(nb), grid_dim=_blocks(m * n), block_dim=TPB)
    else:
        ctx.enqueue_function[gemm_kernel[W]](
            a, b, c, Int32(m), Int32(k), Int32(n),
            Int32(1 if ta else 0), Int32(1 if tb else 0), grid_dim=_blocks(m * n), block_dim=TPB,
        )


def launch_ew[W: DType](
    ctx: DeviceContext, op: Int, a: QrWords[W], b: QrWords[W], bm: Int, c: QrWords[W], cm: Int, dst: QrWords[W],
    count: Int, d: Int, s: Scalar[W],
) raises:
    ctx.enqueue_function[ew_kernel[W]](
        Int32(op), a, b, Int32(bm), c, Int32(cm), dst, Int32(count), Int32(d), s,
        grid_dim=_blocks(count), block_dim=TPB,
    )


def colsum_scratch(n: Int, d: Int) -> Int:
    var nb = (n + FOLD_BLOCK - 1) // FOLD_BLOCK
    return nb * d if nb > 1 else 0


#: The device triangular solve's diagonal block: its rows are finished on
#: one thread per (row, column) cell before the rows it feeds take its steps.
#: The bits do not depend on it (every cell's chain is all of its j in one
#: order, a block at a time); a wider block halves the launches (lane hr-lu,
#: 2026-10-02: 64 -> 128).
comptime TRS_BLOCK = 128
#: Columns of B per thread block of `trs_diag_kernel` and its shared page.
comptime TRS_DIAG_COLS = 2
comptime TRS_DIAG_TPB = TRS_BLOCK * TRS_DIAG_COLS
comptime TRS_DIAG_PAGE_BYTES = TRS_DIAG_TPB * 4
comptime TRS_DIAG_FITS = lib_smem_page_fits_for[TARGET_COLUMN, TRS_DIAG_PAGE_BYTES]()
comptime TRS_DIAG_FITS_64 = lib_smem_page_fits_for[TARGET_COLUMN, 2 * TRS_DIAG_PAGE_BYTES]()  # of binary64 words


def trs_gather_kernel[W: DType](src: QrWords[W], idx: F32Ptr, dst: QrWords[W], n: Int32, nrhs: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n) * Int(nrhs):
        trs_gather(src, idx, dst, Int(nrhs), t // Int(nrhs), t % Int(nrhs))


def trs_copy_kernel[W: DType](src: QrWords[W], dst: QrWords[W], count: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst.unsafe_store(t, src.unsafe_load(t))


def trs_block_kernel[W: DType](lu: QrWords[W], b: QrWords[W], n: Int32, nrhs: Int32, tri: Int32, lo: Int32, hi: Int32):
    """`trs_block_col`, one thread per column."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c < Int(nrhs):
        trs_block_col(lu, b, Int(n), Int(nrhs), Int(tri), Int(lo), Int(hi), c)


# TOMBSTONE: MOJOLEARN_CLASSICAL_C14_GROUP_RHS (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 8d5d392bf1.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C14_GROUP_RHS.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.


def trs_diag_kernel[W: DType](lu: QrWords[W], b: QrWords[W], n: Int32, nrhs: Int32, tri: Int32, lo: Int32, hi: Int32):
    """`trs_block_col` with a thread per (row, column) cell of the diagonal
    block [lo, hi) (lane hr-lu, 2026-10-02): the block's rows sit in one
    shared page, and at step j (forward ascending, backward descending)
    every row that j feeds takes `trs_step`'s fused multiply-add from the
    finished row j, then the next row to finish divides (`trs_div`), one
    barrier a step. Each cell's chain is `trs_block_col`'s, the same operands
    in the same order; the serial kernel walked h^2 / 2 dependent global
    loads and stores on ONE thread per column."""
    var s = stack_allocation[TRS_DIAG_TPB, Scalar[W], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var r = tid // TRS_DIAG_COLS
    var cl = tid % TRS_DIAG_COLS
    var c = Int(block_idx.x) * TRS_DIAG_COLS + cl
    var nn = Int(n)
    var w = Int(nrhs)
    var t = Int(tri)
    var l0 = Int(lo)
    var h = Int(hi) - l0
    var i = l0 + r
    var live = r < h and c < w
    var divs = trs_divides(t)
    var d = unum[W, 0.0]()
    if live:
        s.unsafe_store(tid, b.unsafe_load(i * w + c))
        if divs:
            d = lu.unsafe_load(i * nn + i)
    if t == 0 or t == 2:
        if live and divs and r == 0:
            s.unsafe_store(tid, div0(uflush(s.unsafe_load(tid)), d))
        barrier()
        for jr in range(h - 1):
            if live and r > jr:
                var acc = ufma(
                    uneg(uflush(trs_coef(lu, nn, t, i, l0 + jr))), uflush(s.unsafe_load(jr * TRS_DIAG_COLS + cl)),
                    uflush(s.unsafe_load(tid)))
                if divs and r == jr + 1:
                    acc = div0(uflush(acc), d)
                s.unsafe_store(tid, acc)
            barrier()
    else:
        if live and divs and r == h - 1:
            s.unsafe_store(tid, div0(uflush(s.unsafe_load(tid)), d))
        barrier()
        for q in range(h - 1):
            var jr = h - 1 - q
            if live and r < jr:
                var acc = ufma(
                    uneg(uflush(trs_coef(lu, nn, t, i, l0 + jr))), uflush(s.unsafe_load(jr * TRS_DIAG_COLS + cl)),
                    uflush(s.unsafe_load(tid)))
                if divs and r == jr - 1:
                    acc = div0(uflush(acc), d)
                s.unsafe_store(tid, acc)
            barrier()
    if live:
        b.unsafe_store(i * w + c, s.unsafe_load(tid))


def trs_feed_kernel[W: DType](lu: QrWords[W], b: QrWords[W], n: Int32, nrhs: Int32, tri: Int32, lo: Int32, hi: Int32):
    """`trs_feed_cell` for every cell the block feeds: rows [hi, n) going
    forward, rows [0, lo) going backward."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var w = Int(nrhs)
    var fwd = Int(tri) == 0 or Int(tri) == 2
    var rows = Int(n) - Int(hi) if fwd else Int(lo)
    if t < rows * w:
        var i = t // w + (Int(hi) if fwd else 0)
        trs_feed_cell(lu, b, Int(n), w, Int(tri), Int(lo), Int(hi), i, t % w)


def launch_trs_tri[W: DType](ctx: DeviceContext, lu: QrWords[W], b: QrWords[W], n: Int, nrhs: Int, tri: Int) raises:
    """One triangle by TRS_BLOCK-row blocks in the order they finish: the
    same chains as `trs_tri_serial`."""
    var nblk = (n + TRS_BLOCK - 1) // TRS_BLOCK
    # TOMBSTONE: MOJOLEARN_IDN_LU_NB128 (DELETE-slower: grid g50ebe26a5 lu-solve synthetic NV L40S 352.1 -> 541.4 ms, AMD MI325X
    # 331.3 -> 697.0 ms, avg 1.80x) deleted 2026-10-11 by lane/grid-act-16; code recoverable at 885c23dc7.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_NB128.patch; record in docs/TOMBSTONES.md.
    for q in range(nblk):
        var bq = q if (tri == 0 or tri == 2) else nblk - 1 - q
        var lo = bq * TRS_BLOCK
        var hi = min(n, lo + TRS_BLOCK)
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C14_GROUP_RHS (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 8d5d392bf1.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C14_GROUP_RHS.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
        comptime if (TRS_DIAG_FITS and W == DType.float32) or (TRS_DIAG_FITS_64 and W == DType.uint64):
            ctx.enqueue_function[trs_diag_kernel[W]](
                lu, b, Int32(n), Int32(nrhs), Int32(tri), Int32(lo), Int32(hi),
                grid_dim=(nrhs + TRS_DIAG_COLS - 1) // TRS_DIAG_COLS, block_dim=TRS_DIAG_TPB,
            )
        else:
            ctx.enqueue_function[trs_block_kernel[W]](
                lu, b, Int32(n), Int32(nrhs), Int32(tri), Int32(lo), Int32(hi), grid_dim=_blocks(nrhs), block_dim=TPB
            )
        var rows = n - hi if (tri == 0 or tri == 2) else lo
        if rows > 0:
            ctx.enqueue_function[trs_feed_kernel[W]](
                lu, b, Int32(n), Int32(nrhs), Int32(tri), Int32(lo), Int32(hi), grid_dim=_blocks(rows * nrhs), block_dim=TPB
            )


def lu_finish_kernel[W: DType](a: QrWords[W], count: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        a.unsafe_store(i, lu_result_word(a.unsafe_load(i)))


def launch_lu_finish[W: DType](ctx: DeviceContext, a: QrWords[W], count: Int) raises:
    """Canonical NaN result words stay on the GPU, with no added host wait."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        if count > 0:
            ctx.enqueue_function[lu_finish_kernel[W]](a, Int32(count), grid_dim=_blocks(count), block_dim=TPB)


def launch_trisolve[W: DType](
    ctx: DeviceContext, lu: QrWords[W], idx: F32Ptr, src: QrWords[W], dst: QrWords[W], tmp: QrWords[W], n: Int, nrhs: Int, trans: Int
) raises:
    """`trisolve_serial` on device pointers, enqueued (no sync)."""
    var cells = n * nrhs
    if cells <= 0:
        return
    if trans == 0:
        ctx.enqueue_function[trs_gather_kernel[W]](src, idx, dst, Int32(n), Int32(nrhs), grid_dim=_blocks(cells), block_dim=TPB)
        launch_trs_tri(ctx, lu, dst, n, nrhs, 0)
        launch_trs_tri(ctx, lu, dst, n, nrhs, 1)
        launch_lu_finish(ctx, dst, cells)
        return
    ctx.enqueue_function[trs_copy_kernel[W]](src, tmp, Int32(cells), grid_dim=_blocks(cells), block_dim=TPB)
    launch_trs_tri(ctx, lu, tmp, n, nrhs, 2)
    launch_trs_tri(ctx, lu, tmp, n, nrhs, 3)
    ctx.enqueue_function[trs_gather_kernel[W]](tmp, idx, dst, Int32(n), Int32(nrhs), grid_dim=_blocks(cells), block_dim=TPB)
    launch_lu_finish(ctx, dst, cells)


def lu_perm_kernel(piv: I32Ptr, idx: F32Ptr, n: Int32, trans: Int32):
    """The swaps' row order as `trisolve`'s idx, a thread per row: trans 0
    idx[i] = `lu_perm_src`(i) (the gather getrs's swaps make), trans 1 its
    inverse (the scatter of 'T''s swaps last to first). Integer compares."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var p = lu_perm_src(piv, i)
        if Int(trans) == 0:
            idx.unsafe_store(i, Float32(p))
        else:
            idx.unsafe_store(p, Float32(i))


def lu_aux_part_kernel(lu: F32Ptr, piv: I32Ptr, part: F32Ptr, n_in: Int32):
    """Block b's join of rows b RR_OFF_TPB .. (`lu_aux_val`, `lu_aux_join`,
    a pairwise tree) to part[4 b ..]."""
    var n = Int(n_in)
    var b = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var sh = stack_allocation[4 * RR_OFF_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var i = b * RR_OFF_TPB + tid
    var v = SIMD[DType.float32, 4](0.0, 0.0, 0.0, 0.0)
    if i < n:
        v = lu_aux_val(lu, piv, i, n)
    for c in range(4):
        sh[unsafe_offset=4 * tid + c] = v[c]
    barrier()
    var w = RR_OFF_TPB // 2
    while w > 0:
        if tid < w:
            var x = lu_aux_join(
                SIMD[DType.float32, 4](sh[unsafe_offset=4 * tid], sh[unsafe_offset=4 * tid + 1], sh[unsafe_offset=4 * tid + 2], sh[unsafe_offset=4 * tid + 3]),
                SIMD[DType.float32, 4](sh[unsafe_offset=4 * (tid + w)], sh[unsafe_offset=4 * (tid + w) + 1], sh[unsafe_offset=4 * (tid + w) + 2], sh[unsafe_offset=4 * (tid + w) + 3]),
            )
            for c in range(4):
                sh[unsafe_offset=4 * tid + c] = x[c]
        barrier()
        w = w // 2
    if tid == 0:
        for c in range(4):
            part.unsafe_store(4 * b + c, sh[unsafe_offset=c])


def lu_aux_fold_kernel(part: F32Ptr, stats: F32Ptr, nb_in: Int32):
    """ONE block over the nb block shares (nb = ceil(n / RR_OFF_TPB), a
    k-sized fold past the parallel part)."""
    var nb = Int(nb_in)
    var tid = Int(thread_idx.x)
    var sh = stack_allocation[4 * RR_OFF_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var v = SIMD[DType.float32, 4](0.0, 0.0, 0.0, 0.0)
    var b = tid
    while b < nb:
        v = lu_aux_join(v, SIMD[DType.float32, 4](part.unsafe_load(4 * b), part.unsafe_load(4 * b + 1), part.unsafe_load(4 * b + 2), part.unsafe_load(4 * b + 3)))
        b += RR_OFF_TPB
    for c in range(4):
        sh[unsafe_offset=4 * tid + c] = v[c]
    barrier()
    var w = RR_OFF_TPB // 2
    while w > 0:
        if tid < w:
            var x = lu_aux_join(
                SIMD[DType.float32, 4](sh[unsafe_offset=4 * tid], sh[unsafe_offset=4 * tid + 1], sh[unsafe_offset=4 * tid + 2], sh[unsafe_offset=4 * tid + 3]),
                SIMD[DType.float32, 4](sh[unsafe_offset=4 * (tid + w)], sh[unsafe_offset=4 * (tid + w) + 1], sh[unsafe_offset=4 * (tid + w) + 2], sh[unsafe_offset=4 * (tid + w) + 3]),
            )
            for c in range(4):
                sh[unsafe_offset=4 * tid + c] = x[c]
        barrier()
        w = w // 2
    if tid == 0:
        for c in range(4):
            stats.unsafe_store(c, sh[unsafe_offset=c])


def lu_aux_clamp_kernel(lu: F32Ptr, diag: F32Ptr, stats: F32Ptr, n: Int32, clamp: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        lu_aux_clamp(lu, diag, stats.unsafe_load(0), i, Int(n), Int(clamp) != 0)


def launch_lu_solve[W: DType](
    ctx: DeviceContext, lu: QrWords[W], piv: I32Ptr, b: QrWords[W], idx: F32Ptr, dst: QrWords[W], n: Int, nrhs: Int, trans: Int
) raises:
    """lu_solve in the right-looking order (DEVIATION 5308), enqueued (no
    sync): the swaps' row order, then `launch_trisolve` from b into dst
    (trans 1 solves in b itself before its gather)."""
    if n <= 0 or nrhs <= 0:
        return
    ctx.enqueue_function[lu_perm_kernel](piv, idx, Int32(n), Int32(trans), grid_dim=_blocks(n), block_dim=TPB)
    launch_trisolve(ctx, lu, idx, b, dst, b, n, nrhs, trans)


def knn_select_kernel(dmat: F32Ptr, dist: F32Ptr, idx: F32Ptr, n: Int32, m: Int32, k: Int32, exclude_self: Int32):
    """`knn_select_row`, one thread per row."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n):
        knn_select_row(dmat, dist, idx, t, Int(m), Int(k), Int(exclude_self))


def launch_knn_select(
    ctx: DeviceContext, dmat: F32Ptr, dist: F32Ptr, idx: F32Ptr, n: Int, m: Int, k: Int, exclude_self: Int
) raises:
    if n > 0 and k > 0:
        ctx.enqueue_function[knn_select_kernel](
            dmat, dist, idx, Int32(n), Int32(m), Int32(k), Int32(exclude_self), grid_dim=_blocks(n), block_dim=TPB
        )


def launch_colsum[W: DType](ctx: DeviceContext, a: QrWords[W], dst: QrWords[W], p: QrWords[W], n: Int, d: Int) raises:
    var nb = (n + FOLD_BLOCK - 1) // FOLD_BLOCK
    if nb > 1:
        ctx.enqueue_function[colsum_part_kernel[W]](
            a, p, Int32(n), Int32(d), Int32(nb), grid_dim=_blocks(nb * d), block_dim=TPB
        )
        ctx.enqueue_function[fold_kernel[W]](p, dst, Int32(d), Int32(nb), grid_dim=_blocks(d), block_dim=TPB)
    else:
        ctx.enqueue_function[colsum_kernel[W]](a, dst, Int32(n), Int32(d), grid_dim=_blocks(d), block_dim=TPB)


def rowsum_scratch(n: Int, d: Int) -> Int:
    var nb = (d + FOLD_BLOCK - 1) // FOLD_BLOCK
    return nb * n if nb > 1 else 0


# ---- linalg.norm's reduction on a GPU column (lane w530-t13; x_decomp/norm_cell.mojo has the contract). Two
# kernels per pass, the kind a compile-time parameter of each (AGENTS.md part 6: no run-time choice among float
# formulas inside a kernel): one thread per (leaf, output) partial, then one thread per output for its balanced tree
# and finish. The host column runs the same items (x_decomp/host.mojo `_norm_pass_host`).


def xd_norm_part_kernel[kind: Int](
    x: F32Ptr, mx: F32Ptr, part: F32Ptr, length_in: Int64, inner_in: Int64, count_in: Int64, leaf_in: Int64,
    nparts_in: Int64, p: Float32,
):
    # (w570: the sizes cross the launch as Int64, Int is not DevicePassable; read once a thread)
    var length = Int(length_in)
    var inner = Int(inner_in)
    var count = Int(count_in)
    var leaf = Int(leaf_in)
    var nparts = Int(nparts_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= nparts * count:
        return
    var j = t // count
    var u = t - j * count
    var o = u // inner
    var i = u - o * inner
    var scale = Float32(1)
    if norm_scaled[kind](p):
        scale = norm_pow2(-norm_scale_exp(mx.unsafe_load(u)))
    var k0 = j * leaf
    var k1 = min(length, k0 + leaf)
    part.unsafe_store(j * count + u, norm_leaf[kind](x, o * length * inner + i, inner, k0, k1, scale, p))


def xd_norm_fold_kernel[kind: Int](part: F32Ptr, mx: F32Ptr, dst: F32Ptr, count_in: Int64, nparts_in: Int64, p: Float32):
    var count = Int(count_in)  # (w570: as xd_norm_part_kernel)
    var nparts = Int(nparts_in)
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u >= count:
        return
    var e = 0
    if norm_scaled[kind](p):
        e = norm_scale_exp(mx.unsafe_load(u))
    dst.unsafe_store(u, norm_finish[kind](norm_tree[kind](part, u, nparts, count), e, p))


def launch_norm_pass[kind: Int](
    ctx: DeviceContext, x: F32Ptr, mx: F32Ptr, part: F32Ptr, dst: F32Ptr, length: Int, inner: Int, count: Int,
    leaf: Int, nparts: Int, p: Float32,
) raises:
    """One pass: `mx` (each output's largest |x|, read by a scaled kind) and `dst` are different buffers (part 6:
    no buffer twice as a mutable launch argument)."""
    if nparts > 0:
        ctx.enqueue_function[xd_norm_part_kernel[kind]](
            x, mx, part, Int64(length), Int64(inner), Int64(count), Int64(leaf), Int64(nparts), p,
            grid_dim=_blocks(nparts * count), block_dim=TPB,
        )
    ctx.enqueue_function[xd_norm_fold_kernel[kind]](
        part, mx, dst, Int64(count), Int64(nparts), p, grid_dim=_blocks(count), block_dim=TPB
    )


struct LaunchScratch(Movable):
    """The three float32 buffers queued launches still read (`norm_launch`, `_pivot_order_launch`): named by the caller past
    its next wait."""
    var first: DeviceBuffer[DType.float32]
    var second: DeviceBuffer[DType.float32]
    var third: DeviceBuffer[DType.float32]

    def __init__(
        out self, var first: DeviceBuffer[DType.float32], var second: DeviceBuffer[DType.float32],
        var third: DeviceBuffer[DType.float32],
    ):
        self.first = first^
        self.second = second^
        self.third = third^


def norm_launch(
    ctx: DeviceContext, x: F32Ptr, dst: F32Ptr, outer: Int, length: Int, inner: Int, kind: Int, p: Float32
) raises -> LaunchScratch:
    """XD_NORM's launches on device words, enqueued: x (outer, length, inner) into dst (outer x inner >= 1 values). A scaled
    kind's NORM_MAXABS pass leaves each output's largest |x| on the device for the main pass. The kind is resolved here,
    once per call (a compile-time pass per kind)."""
    var count = outer * inner
    var leaf = contract_leaf_size(length)
    var nparts = 0 if length <= 0 else (length + leaf - 1) // leaf
    var dpart = ctx.enqueue_create_buffer[DType.float32](max(nparts * count, 1))
    var dmax = ctx.enqueue_create_buffer[DType.float32](count)
    var dnone = ctx.enqueue_create_buffer[DType.float32](1)
    if kind == NORM_SUMSQ or (kind == NORM_POWP and p > Float32(0)):
        launch_norm_pass[NORM_MAXABS](ctx, x, _p(dnone), _p(dpart), _p(dmax), length, inner, count, leaf,
                                      nparts, p)
    if kind == NORM_SUMSQ:
        launch_norm_pass[NORM_SUMSQ](ctx, x, _p(dmax), _p(dpart), dst, length, inner, count, leaf,
                                     nparts, p)
    elif kind == NORM_SUMABS:
        launch_norm_pass[NORM_SUMABS](ctx, x, _p(dmax), _p(dpart), dst, length, inner, count, leaf,
                                      nparts, p)
    elif kind == NORM_MAXABS:
        launch_norm_pass[NORM_MAXABS](ctx, x, _p(dmax), _p(dpart), dst, length, inner, count, leaf,
                                      nparts, p)
    elif kind == NORM_MINABS:
        launch_norm_pass[NORM_MINABS](ctx, x, _p(dmax), _p(dpart), dst, length, inner, count, leaf,
                                      nparts, p)
    elif kind == NORM_NONZERO:
        launch_norm_pass[NORM_NONZERO](ctx, x, _p(dmax), _p(dpart), dst, length, inner, count, leaf,
                                       nparts, p)
    elif kind == NORM_POWP:
        launch_norm_pass[NORM_POWP](ctx, x, _p(dmax), _p(dpart), dst, length, inner, count, leaf,
                                    nparts, p)
    else:
        raise Error("x_decomp: unknown norm kind " + String(kind))
    return LaunchScratch(dpart^, dmax^, dnone^)


def pivot_order_down[W: DType](ctx: DeviceContext, x: QrWords[W], order: I32Ptr, m: Int, n: Int, parts: Int, steps: Int,
                               tolerance: Scalar[W]) raises:
    """XD_PIVOT_ORDER of the device words x, n >= 1, its answer into host memory at `order`. Waits. Which compiled form runs is
    chosen here, once a call: a tolerance below 0 asks for no count (x_decomp/pivot_order.mojo WHERE IT STOPS)."""
    if ult(tolerance, unum[W, 0.0]()):
        _pivot_order_down[False](ctx, x, order, m, n, parts, steps, tolerance)
    else:
        _pivot_order_down[True](ctx, x, order, m, n, parts, steps, tolerance)


def _pivot_order_down[W: DType, //, COUNTS: Bool](ctx: DeviceContext, x: QrWords[W], order: I32Ptr, m: Int, n: Int, parts: Int, steps: Int,
                                                  tolerance: Scalar[W]) raises:
    var words = n + 1 if COUNTS else n
    var dp = ctx.enqueue_create_buffer[DType.int32](words)
    var held = _pivot_order_launch[COUNTS](ctx, x, dp, m, n, parts, steps, tolerance)
    _down_i(ctx, dp, order, words)
    ctx.synchronize()
    _ = held^
    _ = dp^


def _pivot_order_launch[W: DType, //, COUNTS: Bool](ctx: DeviceContext, x: QrWords[W], taken: DeviceBuffer[DType.int32], m: Int, n: Int,
                                                    parts: Int, steps: Int, tolerance: Scalar[W]) raises -> LaunchScratch:
    """XD_PIVOT_ORDER's launches on device words, enqueued: the n >= 1 columns of x in the order they are taken into `taken`
    (every choice is the device's). COUNTS: how many were into word n, which is read every PV_LOOK steps, and a run that has ended
    is queued no further; else nothing is read."""
    var order = I32Ptr(unsafe_from_address=Int(taken.unsafe_ptr()))
    comptime unit = 2 if W == DType.uint64 else 1  # float32 words a number: the scratch is of them
    var dw = ctx.enqueue_create_buffer[DType.float32](max(m * n * parts, 1) * unit)
    var dl = ctx.enqueue_create_buffer[DType.float32](n * unit)
    var dt = ctx.enqueue_create_buffer[DType.float32](2 * unit)
    var w = QrWords[W](unsafe_from_address=Int(dw.unsafe_ptr()))
    var lengths = QrWords[W](unsafe_from_address=Int(dl.unsafe_ptr()))
    var word = QrWords[W](unsafe_from_address=Int(dt.unsafe_ptr()))
    ctx.enqueue_function[pv_load_kernel[W]](
        x, w, lengths, order, Int64(m), Int64(n), Int64(parts), grid_dim=_blocks(n), block_dim=TPB
    )
    comptime if COUNTS:
        ctx.enqueue_function[pv_top_count_kernel[W]](lengths, order, word, Int64(n), tolerance, grid_dim=1, block_dim=1)
    else:
        ctx.enqueue_function[pv_top_kernel[W]](lengths, word, Int64(n), grid_dim=1, block_dim=1)
    ctx.enqueue_function[pv_scale_kernel[W]](
        w, lengths, word, Int64(m), Int64(n), Int64(parts), grid_dim=_blocks(n), block_dim=TPB
    )
    for j in range(min(min(m, n), steps)):  # driver-loop: over the pivots, each chosen after the pass before
        comptime if COUNTS:
            if j % PV_LOOK == 0 and j > 0:
                var count = taken.create_sub_buffer[DType.int32](n, 1)
                var home = List[Int32](length=1, fill=Int32(0))
                _down_i(ctx, count, I32Ptr(unsafe_from_address=Int(home.unsafe_ptr())), 1)
                ctx.synchronize()
                _ = count^  # a view, read by the copy the wait ended
                if Int(home[0]) < j:
                    break
        ctx.enqueue_function[pv_choose_kernel[W, COUNTS]](Int64(j), lengths, order, word, Int64(n), grid_dim=1, block_dim=1)
        ctx.enqueue_function[pv_project_kernel[W]](
            Int64(j), w, lengths, order, word, Int64(m), Int64(n), Int64(parts), grid_dim=_blocks(n), block_dim=TPB
        )
    return LaunchScratch(dw^, dl^, dt^)


def launch_rowsum[W: DType](ctx: DeviceContext, a: QrWords[W], dst: QrWords[W], p: QrWords[W], n: Int, d: Int) raises:
    var nb = (d + FOLD_BLOCK - 1) // FOLD_BLOCK
    if nb > 1:
        ctx.enqueue_function[rowsum_part_kernel[W]](
            a, p, Int32(n), Int32(d), Int32(nb), grid_dim=_blocks(nb * n), block_dim=TPB
        )
        ctx.enqueue_function[fold_kernel[W]](p, dst, Int32(n), Int32(nb), grid_dim=_blocks(n), block_dim=TPB)
    else:
        ctx.enqueue_function[rowsum_kernel[W]](a, dst, Int32(n), Int32(d), grid_dim=_blocks(n), block_dim=TPB)


def launch_sqdist(
    ctx: DeviceContext, a: F32Ptr, b: F32Ptr, dst: F32Ptr, na: Int, nb: Int, d: Int, kind: Int, pw: Float32
) raises:
    """The kit's distance matrix, enqueued: `kind` (cells.mojo XD_DIST_*) picks the compile-time instance once per
    launch."""
    if kind == XD_DIST_SQEUCLIDEAN:
        ctx.enqueue_function[sqdist_kernel[XD_DIST_SQEUCLIDEAN]](
            a, b, dst, Int32(na), Int32(nb), Int32(d), pw, grid_dim=_blocks(na * nb), block_dim=TPB,
        )
    elif kind == XD_DIST_MANHATTAN:
        ctx.enqueue_function[sqdist_kernel[XD_DIST_MANHATTAN]](
            a, b, dst, Int32(na), Int32(nb), Int32(d), pw, grid_dim=_blocks(na * nb), block_dim=TPB,
        )
    elif kind == XD_DIST_CHEBYSHEV:
        ctx.enqueue_function[sqdist_kernel[XD_DIST_CHEBYSHEV]](
            a, b, dst, Int32(na), Int32(nb), Int32(d), pw, grid_dim=_blocks(na * nb), block_dim=TPB,
        )
    elif kind == XD_DIST_MINKOWSKI:
        ctx.enqueue_function[sqdist_kernel[XD_DIST_MINKOWSKI]](
            a, b, dst, Int32(na), Int32(nb), Int32(d), pw, grid_dim=_blocks(na * nb), block_dim=TPB,
        )
    elif kind == XD_DIST_COSINE:
        ctx.enqueue_function[sqdist_kernel[XD_DIST_COSINE]](
            a, b, dst, Int32(na), Int32(nb), Int32(d), pw, grid_dim=_blocks(na * nb), block_dim=TPB,
        )
    else:
        raise Error("RuntimeError: x_decomp: unknown distance kind " + String(kind))


def absmax_scratch(n: Int, d: Int, by_col: Bool) -> Int:
    var cnt = d if by_col else n
    var length = n if by_col else d
    var nb = (length + FOLD_BLOCK - 1) // FOLD_BLOCK
    return 2 * nb * cnt if nb > 1 and cnt > 0 else 0


def launch_absmax[W: DType](ctx: DeviceContext, a: QrWords[W], dst: QrWords[W], p: QrWords[W], n: Int, d: Int, by_col: Bool) raises:
    """absmax_sign_cell per column (by_col) or row, in FOLD_BLOCK slices past
    one block (DEVIATION 5317), enqueued."""
    var cnt = d if by_col else n
    var length = n if by_col else d
    var nb = (length + FOLD_BLOCK - 1) // FOLD_BLOCK
    if nb > 1:
        ctx.enqueue_function[absmax_part_kernel[W]](
            a, p, Int32(n), Int32(d), Int32(1 if by_col else 0), Int32(nb),
            grid_dim=_blocks(nb * cnt), block_dim=TPB,
        )
        ctx.enqueue_function[absmax_fold_kernel[W]](p, dst, Int32(cnt), Int32(nb), grid_dim=_blocks(cnt), block_dim=TPB)
    else:
        ctx.enqueue_function[absmax_kernel[W]](
            a, dst, Int32(n), Int32(d), Int32(1 if by_col else 0), grid_dim=_blocks(cnt), block_dim=TPB,
        )


def orth_tsqr_select_kernel(r: F32Ptr, c: F32Ptr, l: Int32):
    """RSVD_IDN_TSQR_ORTHO: C = diag(R[j, j] != 0) from the rank-guarded R
    (one thread per cell of the l x l C)."""
    var ll = Int(l)
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q < ll * ll:
        var i = q // ll
        var j = q - i * ll
        var v = Float32(0)
        if i == j and r.unsafe_load(j * ll + j) != Float32(0):
            v = Float32(1)
        c.unsafe_store(q, v)


# TOMBSTONE: MOJOLEARN_IDN_RSVD_ORTH_LEAN (noise) deleted 2026-10-11 by fdf3608ff; code recoverable at fdf3608ff^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RSVD_ORTH_LEAN.patch
def _orth_tsqr_device(ctx: DeviceContext, da: DeviceBuffer[DType.float32], m: Int, l: Int) raises:
    """RSVD_IDN_TSQR_ORTHO (x_decomp/tsqr_core.mojo): `da` (m x l) replaced
    by Q of its blocked TSQR with the rank-guarded selection, Q = Q_full C.
    One factor pass (R comes home as the TSQR's contract, a NaN check), the
    guard and the selection on the device, one apply pass, one copy back."""
    var cells = m * l
    var dw = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_copy(dst_buf=dw, src_buf=da)
    var r = List[Float32](length=l * l, fill=Float32(0))
    var pr = F32Ptr(unsafe_from_address=Int(r.unsafe_ptr()))
    # this call's own factorization (lane r3-small; no process slot remains)
    var held = ts_factor_device(ctx, dw, m, l, pr, True)
    var dr = ctx.enqueue_create_buffer[DType.float32](l * l)
    var dc = ctx.enqueue_create_buffer[DType.float32](l * l)
    ctx.enqueue_copy(dst_buf=dr, src_ptr=pr)
    ctx.enqueue_function[orth_guard_kernel](dr.unsafe_ptr(), Int32(l), grid_dim=1, block_dim=1)
    ctx.enqueue_function[orth_tsqr_select_kernel](
        dr.unsafe_ptr(), dc.unsafe_ptr(), Int32(l), grid_dim=_blocks(l * l), block_dim=TPB
    )
    var dq = ts_apply_device_owned(ctx, dc, held, m, l, l)
    var dd = da
    ctx.enqueue_copy(dst_buf=dd, src_buf=dq)
    ctx.synchronize()
    _ = r^
    _ = dw^
    _ = dr^
    _ = dc^
    _ = dq^
    _ = dd^
    _ = held^


def orth_diag_work_floats(m: Int, l: Int) -> Int:
    """The floats `orth_on_device_diag` takes as `work`: the first pass's Q (m x l), then R (l x l)."""
    return max(m * l, 1) + max(l * l, 1)


def orth_work_floats(m: Int, l: Int) -> Int:
    """The floats `orth_on_device` takes as `work`: none on the TSQR route, which waits for its own buffers."""
    comptime if RSVD_IDN_TSQR_ORTHO and TS_SMEM_OK:
        if orth_tsqr_shape_ok(m, l):
            return 0
    return orth_diag_work_floats(m, l)


def orth_on_device(
    ctx: DeviceContext, da: DeviceBuffer[DType.float32], m: Int, l: Int, work: DeviceBuffer[DType.float32],
    work_at: Int,
) raises:
    """DevExec.orth's two passes on a device matrix, in place (its values
    replaced by the orthonormalized columns): R of the matrix (`qr_factor`
    on a device copy, as `device_qr_r`), the rank guard on the host
    (DEVIATION 5318), then A R^-1 by rows (`trsm_kernel`, DEVIATION 5309).
    The two-pass route is enqueued only (the guard reads R on the device);
    the caller waits before any host read. The TSQR route waits (its R
    crosses through a host list).
    RSVD_IDN_TSQR_ORTHO: one blocked TSQR pass instead (`_orth_tsqr_device`)
    for the shapes the TSQR takes.
    `work`: the caller's scratch, `orth_work_floats(m, l)` floats from
    `work_at` on (not read on the TSQR route). The last queued launch reads
    it, so the caller names it past its own wait."""
    comptime if RSVD_IDN_TSQR_ORTHO and TS_SMEM_OK:
        if orth_tsqr_shape_ok(m, l):
            _orth_tsqr_device(ctx, da, m, l)
            return
    # no diagonal asked: a view stands in for it, no launch reads it (was a one-float buffer a call)
    var unread = work.create_sub_buffer[DType.float32](work_at, 1)
    orth_on_device_diag(ctx, da, m, l, unread, False, work, work_at)
    _ = unread^


# TOMBSTONE: MOJOLEARN_IDN_SVD_TALL_LEAN (noise) deleted 2026-10-11 by f4b8fa942; code recoverable at f4b8fa942^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SVD_TALL_LEAN.patch
def orth_on_device_diag(
    ctx: DeviceContext, da: DeviceBuffer[DType.float32], m: Int, l: Int, mut ddiag: DeviceBuffer[DType.float32],
    with_diag: Bool, work: DeviceBuffer[DType.float32], work_at: Int,
) raises:
    """`orth_on_device`, and with `with_diag` the product of the two passes'
    guarded R diagonals into `ddiag` (l floats the caller filled with 1.0):
    `ddiag[j] = R2[j, j] * R1[j, j]`, whose sign orients Q's column j along
    the input's (Q_j . A_j = (R2 R1)[j, j]), and a dependent column's is 0
    (lane neural-pass17, `linalg.svd`'s U). `work`: `orth_diag_work_floats(m, l)`
    floats of the caller's from `work_at` on, named past the caller's wait."""
    var cells = m * l if m * l > 0 else 1
    var dq = work.create_sub_buffer[DType.float32](work_at, cells)
    var r_buf = work.create_sub_buffer[DType.float32](work_at + cells, l * l if l > 0 else 1)
    var dw = ctx.enqueue_create_buffer[DType.float32](cells)
    var scratch = ctx.enqueue_create_buffer[DType.float32](qr_slice_count(m, l) * l * l if l > 0 else 1)
    # TOMBSTONE: MOJOLEARN_SVD_FAST_CHOLQR (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1 (each pass as
    # CholeskyQR); code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_SVD_FAST_CHOLQR.patch.
    for p in range(2):
        var src = da if p == 0 else dq
        var dst = dq if p == 0 else da
        ctx.enqueue_copy(dst_buf=dw, src_buf=src)
        # lane/decomp-apple2: the guard cell (k-sized: the l x l R) on one
        # device thread, in stream order after the R it reads, so R never
        # leaves the device (cgr-decomp: the MOJOLEARN_XD_ORTH_DEV=0 host
        # round trip is deleted)
        _ = qr_factor(ctx, dw, scratch, r_buf, m, l)
        ctx.enqueue_function[orth_guard_kernel](r_buf.unsafe_ptr(), Int32(l), grid_dim=1, block_dim=1)
        # TOMBSTONE: MOJOLEARN_CHOL_FAST_BLOCKED (DROPPED-slower+quality) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
        # Tried: the blocked kernel for the CholeskyQR Gram factor when l > 32 (that CholeskyQR pass is itself deleted with MOJOLEARN_SVD_FAST_CHOLQR).
        # Restore: git apply experiments/removed/MOJOLEARN_CHOL_FAST_BLOCKED.patch; record in docs/TOMBSTONES.md.
        if with_diag and l > 0:
            ctx.enqueue_function[orth_diag_kernel](
                r_buf.unsafe_ptr(), ddiag.unsafe_ptr(), Int32(l), grid_dim=_blocks(l), block_dim=TPB
            )
        ctx.enqueue_function[trsm_kernel](
            src.unsafe_ptr(), r_buf.unsafe_ptr(), dst.unsafe_ptr(), Int32(m), Int32(l), grid_dim=_blocks(m), block_dim=TPB
        )
        _ = src^
        _ = dst^
    # Enqueued only (lane consol-n0-readmission): the two synchronize() calls
    # here (one per pass, one at the end) read nothing. The guard reads R on
    # the device in stream order, and every caller downloads and waits before it
    # reads a result on the host (DevExec.orth / orth_diag, dev_orth_diag_run)
    # or reads it only from later launches (dev_orth_run). The last pass's
    # guard and trsm are still queued here: they read only `da`, `ddiag` and
    # `work`, the caller's. `dw` and `scratch` are read by `qr_factor` alone,
    # which waited (`qr_factor_split`).
    _ = dq^
    _ = dw^
    _ = scratch^
    _ = r_buf^


@always_inline
def _lu_fast_mma_factor(
    ctx: DeviceContext, a: F32Ptr, piv: I32Ptr, info: F32Ptr, act: F32Ptr,
    p0: F32Ptr, p1: F32Ptr, pa: F32Ptr, pb: F32Ptr, n: Int, maxb: Int,
) raises:
    """Forwards to `lu_fast_mma_factor` (x_decomp/lu_fast_mma.mojo, fast-only) with the same arguments. It exists
    because `launch_lu` calls it inside `if nb > 0:`, where an import cannot be written: the import of the fast-only
    module sits here, directly under this function's `comptime if LU_FAST_MMA`. Inlined; `launch_lu` calls it once
    per factorization and only inside its own `comptime if LU_FAST_MMA`; nothing in any other build."""
    comptime if LU_FAST_MMA:
        from x_decomp.lu_fast_mma import lu_fast_mma_factor
        lu_fast_mma_factor(ctx, a, piv, info, act, p0, p1, pa, pb, n, maxb)


def launch_lu[W: DType](
    ctx: DeviceContext, a: QrWords[W], piv: I32Ptr, info: F32Ptr, scal: QrWords[W], act: QrWords[W], n: Int, precise: Bool = False
) raises:
    """DevExec.lu's launches on device pointers, enqueued (no sync): `a`
    (n x n) factored in place, `piv` (n), `info` (1), `scal` (LU_SCAL_LEN) and `act`
    (n) scratch. DevExec.lu and the resident kit (x_decomp/kit_device.mojo)
    both call it, so the two run one launch sequence. `precise` is LLE's
    near-null spectral transform: retain scalar trailing updates, whose
    rounding is needed by its ill-conditioned triangular solves. Ordinary
    callers keep the existing MMA choice.

    OF BINARY64 WORDS (lane S10ea) the same launches, `scal` and `act` of them too, with the one-cell trail (`lu_trail_tiled_kernel`, whose
    page fits every column): the register-blocked trails and the fast panels are float32's."""
    # lu_serial's cells, step by step at every n: the pivot search over
    # every block (a parallel reduction, `lu_pivot`'s choice), the swap (with
    # the diagonal step on column k's thread), the
    # multipliers and the trailing update one thread per cell. (The
    # one-thread `lu_kernel` for n <= MOJOLEARN_XD_LU_SERIAL and the
    # one-thread pivot scan are deleted: the same cells in the same order.)
    ctx.enqueue_function[lu_info_init_kernel](info, grid_dim=1, block_dim=1)
    # lane neural-pass115: the r4 trail defaults off on AMD (the peer's
    # MI325X: lu-factor 868 -> 930 ms with it; the L40S and the M4 gain):
    # =1 opts in. The same words either way. (np115's fused one-block step,
    # MOJOLEARN_XD_LU_STEP_FUSED, is not on main: a new one-block launch,
    # refused by tools/hooks/no_host_routes.py.)
    var trail_r4 = True
    comptime if TARGET_COLUMN == COLUMN_AMD:
        trail_r4 = False
    var swaps_trsm = lu_swaps_trsm_on()
    var trail_rb = lu_trail_rb_on()
    var nb = min(lu_panel_width(), LU_PANEL_NB)
    # TOMBSTONE: MOJOLEARN_IDN_LU_NB128 (DELETE-slower: grid g50ebe26a5 lu-solve synthetic NV L40S 352.1 -> 541.4 ms, AMD MI325X
    # 331.3 -> 697.0 ms, avg 1.80x) deleted 2026-10-11 by lane/grid-act-16; code recoverable at 885c23dc7.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_NB128.patch; record in docs/TOMBSTONES.md.
    if nb > 0:
        # The blocked route (lane neural-pass32): the panel's steps run
        # the per-step kernels over the panel's columns; the trailing
        # columns then get the panel's swaps in order, the U rows
        # brought up to date, and every trailing cell the panel's
        # steps in order through tiles. The same cells in the same
        # order as the per-step route below.
        var k0 = 0
        # LU_FAST_STEP1 (FAST + Apple default, x_decomp/lu_fast.mojo):
        # each panel column one launch instead of five; the same cells.
        var step1 = False
        comptime if LU_FAST_STEP1 and W == DType.float32:
            step1 = True
        var lfs_mb = lfs_blocks(n)
        var lfs_p0 = ctx.enqueue_create_buffer[DType.float32](n * nb if step1 else 1)
        var lfs_p1 = ctx.enqueue_create_buffer[DType.float32](n * nb if step1 else 1)
        var lfs_pa = ctx.enqueue_create_buffer[DType.float32](2 * lfs_mb if step1 else 1)
        var lfs_pb = ctx.enqueue_create_buffer[DType.float32](2 * lfs_mb if step1 else 1)
        # LU_FAST_MMA (FAST + Apple default, x_decomp/lu_fast_mma.mojo):
        # 256-column outer blocks, the trailing updates delayed and run on
        # the Apple matrix unit (one pass over the trailing square per 256
        # columns instead of per 32). Off: main's loop below.
        comptime if LU_FAST_MMA and W == DType.float32:
            if not precise and nb == LU_PANEL_NB:
                _lu_fast_mma_factor(
                    ctx, rebind[F32Ptr](a), piv, info, rebind[F32Ptr](act), _p(lfs_p0), _p(lfs_p1), _p(lfs_pa), _p(lfs_pb), n, lfs_mb
                )
                k0 = n
        # TOMBSTONE: MOJOLEARN_IDN_LU_DELAYED_UPDATE (loser: noise, lu-factor NV 1.02x / AMD 1.01x, bits changed) deleted 2026-10-11 by aaf94d8a9; code recoverable at aaf94d8a9^.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_DELAYED_UPDATE.patch
        while k0 < n:
            var k1 = min(k0 + nb, n)
            comptime if W == DType.float32:
                if step1:
                    lu_fast_panel(
                        ctx, rebind[F32Ptr](a), piv, info, rebind[F32Ptr](act), _p(lfs_p0), _p(lfs_p1), _p(lfs_pa), _p(lfs_pb), k0, k1, n, lfs_mb
                    )
            for k in range(k0, k1 if not step1 else k0):
                enqueue_lu_pivot(ctx, a, piv, scal, k, n)
                ctx.enqueue_function[lu_swap_cols_kernel[W]](
                    a, piv, info, scal, act, Int32(k), Int32(n), Int32(0), Int32(k1),
                    grid_dim=_blocks(k1), block_dim=TPB,
                )
                if n - k - 1 > 0:
                    ctx.enqueue_function[lu_l_kernel[W]](
                        a, scal, Int32(k), Int32(n), grid_dim=_blocks(n - k - 1), block_dim=TPB
                    )
                if k1 - k - 1 > 0 and n - k - 1 > 0:
                    ctx.enqueue_function[lu_update_panel_kernel[W]](
                        a, scal, Int32(k), Int32(n), Int32(k1),
                        grid_dim=_blocks((n - k - 1) * (k1 - k - 1)), block_dim=TPB,
                    )
            if k1 < n:
                if swaps_trsm:
                    ctx.enqueue_function[lu_swaps_trsm_kernel[W]](
                        a, piv, act, Int32(k0), Int32(k1), Int32(n),
                        grid_dim=_blocks(n - k1), block_dim=TPB,
                    )
                else:
                    ctx.enqueue_function[lu_apply_swaps_kernel[W]](
                        a, piv, Int32(k0), Int32(k1), Int32(n),
                        grid_dim=_blocks(n - k1), block_dim=TPB,
                    )
                    if k1 - k0 > 1:
                        ctx.enqueue_function[lu_trsm_kernel[W]](
                            a, act, Int32(k0), Int32(k1), Int32(n),
                            grid_dim=_blocks(n - k1), block_dim=TPB,
                        )
                var r4 = False
                comptime if LU_TRAIL_R4:
                    r4 = trail_r4
                var tiled = True
                comptime if W == DType.float32:
                    if trail_rb:
                        # lane neural-pass135's register-blocked trail (default);
                        # MOJOLEARN_XD_LU_TRAIL_RB=0 falls back to np115's r4 arm
                        var rtiles = (n - k1 + LU_RB_TILE - 1) // LU_RB_TILE
                        ctx.enqueue_function[lu_trail_rb_kernel](
                            rebind[F32Ptr](a), rebind[F32Ptr](act), Int32(k0), Int32(k1), Int32(n), Int32(k1 - k0),
                            grid_dim=(rtiles, rtiles, 1), block_dim=(LU_TILE_TPB, 1, 1),
                        )
                        tiled = False
                    elif r4:
                        var t4 = (n - k1 + LUR_T - 1) // LUR_T
                        ctx.enqueue_function[lu_trail_r4_kernel](
                            rebind[F32Ptr](a), rebind[F32Ptr](act), Int32(k0), Int32(k1), Int32(n), Int32(k1 - k0),
                            grid_dim=(t4, t4, 1), block_dim=(LU_TILE_TPB, 1, 1),
                        )
                        tiled = False
                if tiled:
                    var tiles = (n - k1 + LU_TILE - 1) // LU_TILE
                    ctx.enqueue_function[lu_trail_tiled_kernel[W]](
                        a, act, Int32(k0), Int32(k1), Int32(n), Int32(k1 - k0),
                        grid_dim=(tiles, tiles, 1), block_dim=(LU_TILE_TPB, 1, 1),
                    )
            k0 = k1
        if step1:
            # the scratch dies here: wait for the launches that use it
            ctx.synchronize()
        _ = lfs_p0^
        _ = lfs_p1^
        _ = lfs_pa^
        _ = lfs_pb^
    for k in range(n if nb == 0 else 0):
        enqueue_lu_pivot(ctx, a, piv, scal, k, n)
        ctx.enqueue_function[lu_swap_kernel[W]](
            a, piv, info, scal, act, Int32(k), Int32(n), grid_dim=_blocks(n), block_dim=TPB
        )
        if n - k - 1 > 0:
            ctx.enqueue_function[lu_l_kernel[W]](
                a, scal, Int32(k), Int32(n), grid_dim=_blocks(n - k - 1), block_dim=TPB
            )
            ctx.enqueue_function[lu_update_kernel[W]](
                a, scal, Int32(k), Int32(n),
                grid_dim=_blocks((n - k - 1) * (n - k - 1)), block_dim=TPB,
            )

    launch_lu_finish(ctx, a, n * n)


def svd_rt_kernel[W: DType](h: QrWords[W], rt: QrWords[W], n_in: Int32):
    """rt = R^T (n x n) of the R that geqrf left on and above the diagonal of h's first n rows (n columns)."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < n * n:
        var i = t // n
        var j = t - i * n
        rt.unsafe_store(j * n + i, h.unsafe_load(t) if j >= i else unum[W, 0.0]())


@fieldwise_init
struct DevExec(Exec):
    @staticmethod
    def gemm(a: F32Ptr, b: F32Ptr, c: F32Ptr, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, m * k)
        var db = _up(ctx, b, k * n)
        var dc = ctx.enqueue_create_buffer[DType.float32](m * n if m * n > 0 else 1)
        var ns = gemm_scratch(m, k, n)
        var dp = ctx.enqueue_create_buffer[DType.float32](ns if ns > 0 else 1)
        launch_gemm(ctx, _p(da), _p(db), _p(dc), _p(dp), m, k, n, ta, tb)
        _down(ctx, dc, c, m * n)
        ctx.synchronize()
        _ = da^
        _ = db^
        _ = dc^
        _ = dp^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def classical_centered_gram(x: F32Ptr, means: F32Ptr, output: F32Ptr, n: Int, d: Int) raises:
        var ctx = xd_ctx()
        var dx = _up(ctx, x, n * d)
        var dm = _up(ctx, means, d)
        var dg = ctx.enqueue_create_buffer[DType.float32](max(d * d, 1))
        if d > 0:
            # C23_MCD (lane classical-decomp): the panel-256 reference cell's
            # value, row-parallel (core/blocked_moments.mojo)
            bm_centered_gram_panels(ctx, _p(dg), _p(dx), _p(dm), n, d, C23_MCD_LEAF_ROWS)
        _down(ctx, dg, output, d * d)
        ctx.synchronize()
        _ = dx^
        _ = dm^
        _ = dg^

    @staticmethod
    def classical_contrast(y: F32Ptr, gx: F32Ptr, gp: F32Ptr, count: Int, fun: Int, alpha: Float32) raises:
        var ctx = xd_ctx()
        var dy = _up(ctx, y, count)
        var dg = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
        var dp = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
        if count > 0:
            ctx.enqueue_function[contrast_kernel](_p(dy), _p(dg), _p(dp), Int32(count), Int32(fun), alpha,
                                                 grid_dim=_blocks(count), block_dim=TPB)
        _down(ctx, dg, gx, count)
        _down(ctx, dp, gp, count)
        ctx.synchronize()
        _ = dy^
        _ = dg^
        _ = dp^

    @staticmethod
    def ew(
        op: Int, a: F32Ptr, b: F32Ptr, lb: Int, bm: Int, c: F32Ptr, lc: Int, cm: Int,
        dst: F32Ptr, count: Int, d: Int, s: Float32,
    ) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, count)
        var db = _up(ctx, b, lb)
        var dc = _up(ctx, c, lc)
        var dout = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
        launch_ew(ctx, op, _p(da), _p(db), bm, _p(dc), cm, _p(dout), count, d, s)
        _down(ctx, dout, dst, count)
        ctx.synchronize()
        _ = da^
        _ = db^
        _ = dc^
        _ = dout^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def colsum(a: F32Ptr, dst: F32Ptr, n: Int, d: Int) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, n * d)
        var dout = ctx.enqueue_create_buffer[DType.float32](d if d > 0 else 1)
        var ns = colsum_scratch(n, d)
        var dp = ctx.enqueue_create_buffer[DType.float32](ns if ns > 0 else 1)
        launch_colsum(ctx, _p(da), _p(dout), _p(dp), n, d)
        _down(ctx, dout, dst, d)
        ctx.synchronize()
        _ = da^
        _ = dout^
        _ = dp^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def rowsum(a: F32Ptr, dst: F32Ptr, n: Int, d: Int) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, n * d)
        var dout = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        var ns = rowsum_scratch(n, d)
        var dp = ctx.enqueue_create_buffer[DType.float32](ns if ns > 0 else 1)
        launch_rowsum(ctx, _p(da), _p(dout), _p(dp), n, d)
        _down(ctx, dout, dst, n)
        ctx.synchronize()
        _ = da^
        _ = dout^
        _ = dp^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def pivot_order(x: F32Ptr, order: I32Ptr, m: Int, n: Int, parts: Int, steps: Int, tolerance: Float32) raises:
        """lane w844: XD_PIVOT_ORDER on a GPU column (x_decomp/pivot_order.mojo): x goes up once, every choice is the device's,
        the order comes down once."""
        if n <= 0:
            return
        var ctx = xd_ctx()
        var dx = _up(ctx, x, m * n * parts)
        pivot_order_down(ctx, _p(dx), order, m, n, parts, steps, tolerance)
        ctx.synchronize()
        _ = dx^
        _ = ctx^

    @staticmethod
    def norm_reduce(x: F32Ptr, dst: F32Ptr, outer: Int, length: Int, inner: Int, kind: Int, p: Float32) raises:
        """lane w530-t13: XD_NORM on a GPU column. x goes up once, `norm_launch`, only the outputs come down. Nothing is
        computed on the host."""
        var count = outer * inner
        if count <= 0:
            return
        var ctx = xd_ctx()
        var dx = _up(ctx, x, count * length)
        var dout = ctx.enqueue_create_buffer[DType.float32](count)
        var held = norm_launch(ctx, _p(dx), _p(dout), outer, length, inner, kind, p)
        _down(ctx, dout, dst, count)
        ctx.synchronize()
        _ = dx^
        _ = held^
        _ = dout^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def sqdist(a: F32Ptr, b: F32Ptr, dst: F32Ptr, na: Int, nb: Int, d: Int, kind: Int = 0, pw: Float32 = Float32(2)) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, na * d)
        var db = _up(ctx, b, nb * d)
        var dout = ctx.enqueue_create_buffer[DType.float32](na * nb if na * nb > 0 else 1)
        launch_sqdist(ctx, _p(da), _p(db), _p(dout), na, nb, d, kind, pw)
        _down(ctx, dout, dst, na * nb)
        ctx.synchronize()
        _ = da^
        _ = db^
        _ = dout^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def rand(dst: F32Ptr, count: Int, seed: UInt32, stream: UInt32, kind: Int) raises:
        var ctx = xd_ctx()
        var dout = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
        ctx.enqueue_function[rand_kernel](
            dout.unsafe_ptr(), Int32(count), seed, stream, Int32(kind), grid_dim=_blocks(count), block_dim=TPB
        )
        _down(ctx, dout, dst, count)
        ctx.synchronize()
        _ = dout^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def lu(a: F32Ptr, piv: I32Ptr, info: F32Ptr, n: Int) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, n * n)
        var dp = ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1)
        var di = ctx.enqueue_create_buffer[DType.float32](1)
        var ds = ctx.enqueue_create_buffer[DType.float32](LU_SCAL_LEN)
        var dact = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        launch_lu(
            ctx, _p(da), I32Ptr(unsafe_from_address=Int(dp.unsafe_ptr())), _p(di), _p(ds), _p(dact), n
        )
        _down(ctx, da, a, n * n)
        _down_i(ctx, dp, piv, n)
        _down(ctx, di, info, 1)
        ctx.synchronize()
        _ = da^
        _ = dp^
        _ = di^
        _ = ds^
        _ = dact^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def lu_ordered(a: F32Ptr, piv: I32Ptr, info: F32Ptr, n: Int) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, n * n)
        var dp = ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1)
        var di = ctx.enqueue_create_buffer[DType.float32](1)
        var ds = ctx.enqueue_create_buffer[DType.float32](LU_SCAL_LEN)
        var dact = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        launch_lu(
            ctx, _p(da), I32Ptr(unsafe_from_address=Int(dp.unsafe_ptr())), _p(di), _p(ds), _p(dact), n, True
        )
        _down(ctx, da, a, n * n)
        _down_i(ctx, dp, piv, n)
        _down(ctx, di, info, 1)
        ctx.synchronize()
        _ = da^
        _ = dp^
        _ = di^
        _ = ds^
        _ = dact^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def knn_select(dmat: F32Ptr, dist: F32Ptr, idx: F32Ptr, n: Int, m: Int, k: Int, exclude_self: Int) raises:
        var ctx = xd_ctx()
        var dd = _up(ctx, dmat, n * m)
        var ds = ctx.enqueue_create_buffer[DType.float32](max(n * k, 1))
        var di = ctx.enqueue_create_buffer[DType.float32](max(n * k, 1))
        launch_knn_select(ctx, _p(dd), _p(ds), _p(di), n, m, k, exclude_self)
        _down(ctx, ds, dist, n * k)
        _down(ctx, di, idx, n * k)
        ctx.synchronize()
        _ = dd^
        _ = ds^
        _ = di^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def trisolve(lu: F32Ptr, idx: F32Ptr, src: F32Ptr, dst: F32Ptr, n: Int, nrhs: Int, trans: Int) raises:
        var ctx = xd_ctx()
        var dl = _up(ctx, lu, n * n)
        var di = _up(ctx, idx, n)
        var ds = _up(ctx, src, n * nrhs)
        var dd = ctx.enqueue_create_buffer[DType.float32](max(n * nrhs, 1))
        var dt = ctx.enqueue_create_buffer[DType.float32](max(n * nrhs, 1))
        launch_trisolve(ctx, _p(dl), _p(di), _p(ds), _p(dd), _p(dt), n, nrhs, trans)
        _down(ctx, dd, dst, n * nrhs)
        ctx.synchronize()
        _ = dl^
        _ = di^
        _ = ds^
        _ = dd^
        _ = dt^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def lu_solve(lu: F32Ptr, piv: I32Ptr, b: F32Ptr, n: Int, nrhs: Int, trans: Int = 0) raises:
        if n <= 0 or nrhs <= 0:
            return
        var cx = xd_ctx()
        var ul = _up(cx, lu, n * n)
        var up = _up_i(cx, piv, n)
        var ub = _up(cx, b, n * nrhs)
        var ui = cx.enqueue_create_buffer[DType.float32](n)
        var ud = cx.enqueue_create_buffer[DType.float32](n * nrhs)
        launch_lu_solve(cx, _p(ul), I32Ptr(unsafe_from_address=Int(up.unsafe_ptr())), _p(ub), _p(ui), _p(ud), n, nrhs, trans)
        _down(cx, ud, b, n * nrhs)
        cx.synchronize()
        _ = ul^
        _ = up^
        _ = ub^
        _ = ui^
        _ = ud^
        cx.synchronize()
        _ = cx^

    # TOMBSTONE: MOJOLEARN_IDN_MCD_CHOL (LOSER on quality, ab1 2026-11-18) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e. (DevExec.chol_inv)
    # (kept from the deleted DevExec.chol_inv:)
    # TOMBSTONE: MOJOLEARN_IDN_CHOL_OPS_FIT (opt-in B arm, EXP:581 RUN OWED; AMD 1.14-1.25x slower 2026-11-13) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 860e94a3f4.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_OPS_FIT.patch; record in docs/TOMBSTONES.md.
    # TOMBSTONE: MOJOLEARN_IDN_CHOL_OPS_FIT (decided B arm, the executor Cholesky ops; L40S ba08dac006 14 cells B 0.91-1.10x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_OPS_FIT.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.

    @staticmethod
    def chol(a: F32Ptr, info: F32Ptr, n: Int) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, n * n)
        var di = ctx.enqueue_create_buffer[DType.float32](1)
        # lane/neural-net-experiment (2026-09-30, the classical pass): the
        # unblocked left-looking Cholesky ran as ONE thread for every n
        # (n^3 / 6 fmas in a row). `chol_serial`'s cells, step by step:
        # column j's diagonal on one thread (its j-long chain), then every
        # row below it one thread per row (each its own j-long chain, the
        # same chain `chol_serial` walks for that cell, reading only cells
        # final before the step), and the mirror cell zeroed there. Same
        # cells, same order per cell, same bits. cpu-gpu-cleanup c-decomp
        # (2026-10-02): one launch per column (`chol_step_kernel`), every row
        # thread recomputing the pivot's chain itself, so neither the
        # one-thread kernel (MOJOLEARN_XD_CHOL_SERIAL) nor the one-thread
        # diagonal launch remains; n launches.
        # TOMBSTONE: MOJOLEARN_CHOL_FAST_BLOCKED (DROPPED-slower+quality) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
        # Tried: launch_chol_blocked for n > 32 here.
        # Restore: git apply experiments/removed/MOJOLEARN_CHOL_FAST_BLOCKED.patch; record in docs/TOMBSTONES.md.
        # lane chol-host (2026-10-15): the rows below the pivot start their
        # chain from `dg`, the input diagonal's copy, because row j's thread
        # rewrites a[j, j] in the same launch (see `chol_step_kernel`).
        var dg = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        ctx.enqueue_function[lu_info_init_kernel](di.unsafe_ptr(), grid_dim=1, block_dim=1)
        ctx.enqueue_function[chol_diag_copy_kernel](
            da.unsafe_ptr(), dg.unsafe_ptr(), Int32(n), grid_dim=_blocks(n), block_dim=TPB
        )
        for j in range(n):
            ctx.enqueue_function[chol_step_kernel](
                da.unsafe_ptr(), dg.unsafe_ptr(), di.unsafe_ptr(), Int32(j), Int32(n), grid_dim=_blocks(n - j), block_dim=TPB
            )
        _down(ctx, da, a, n * n)
        _down(ctx, di, info, 1)
        ctx.synchronize()
        _ = da^
        _ = di^
        _ = dg^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def eigh(a: F32Ptr, w: F32Ptr, v: F32Ptr, n: Int, uplo: Int) raises:
        """THE eigh at every size (`eigh_into`: the tridiagonal solve from
        n = TD_MIN_N, the round-robin Jacobi below it and whenever that
        solve refuses; the host column runs `eigh_op_sym_host`, the same
        route). A solve that does not converge raises. uplo 1 / 2 reads the
        lower / upper triangle (numpy's UPLO), mirrored on the device; 0 the
        whole matrix."""
        var ctx = xd_ctx()
        var da = _up(ctx, a, n * n)
        DevExec._eigh_on(ctx, da, w, v, n, uplo)
        _ = da^
        _ = ctx^

    @staticmethod
    def eigh_into(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], mut dw: DeviceBuffer[DType.float32],
        mut dv: DeviceBuffer[DType.float32], n: Int,
    ) raises -> Optional[EighTail]:
        """The dense symmetric eigh of the device matrix in `da` (n x n, both
        triangles, consumed) into the device buffers dw (n, ascending) and
        dv (n x n, vectors in columns, sign-flipped). Host-driven: the
        tridiagonal route's refusal word and the Jacobi's convergence test
        are read on the host (0.8.55 / 0.8.66's `_eigh_on` route), and an
        unconverged solve raises here. dw and dv stay on the device, so the
        resident kits (x_decomp/kit_device.mojo `DKit.eigh`,
        x_decomp/resident.mojo) keep w and V resident.

        Lane perf-decomp-eigh (2026-11-13): replaces `eigh_enq` (the
        read-free executor op `eigh_op_sym`), whose Jacobi ran in ONE block
        for 33 <= n < TD_MIN_N and for every refused tridiagonal solve (see
        `_eigh_par_test`). The same words: x_decomp/rr_batch.mojo is the
        multi-block solver's cells in its order.

        The answer is what the queued tail still reads (None: the route
        waited for everything); name it past the next wait on `ctx`, as da,
        dw and dv. Every route waits at least once before its tail, so the
        tail of an earlier solve on `ctx` is done when this returns."""
        comptime if EIGH_TRIDIAG_ROUTE:
            if n >= TD_MIN_N:
                var tail = DevExec._eigh_td_try_dev(ctx, da, dw, dv, n)
                if tail:
                    return tail^
        return DevExec._eigh_jacobi_dev(ctx, da, dw, dv, n)

    @staticmethod
    def _eigh_jacobi_dev(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], mut dw: DeviceBuffer[DType.float32],
        mut dv: DeviceBuffer[DType.float32], n: Int,
    ) raises -> Optional[EighTail]:
        """The round-robin Jacobi of `da` (consumed) into dw, dv: up to
        XD_EIGH_ONE_BLOCK_N the one-launch batched kernel with a batch of
        one (`_eigh_batch_on`, one sync), above it the per-round multi-block
        launches (`_eigh_par_dev`). An unconverged solve raises. The answer
        is `eigh_into`'s."""
        # TOMBSTONE: MOJOLEARN_IDN_EIGH_BLOCK_ON (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at c41dc34810.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_EIGH_BLOCK_ON.patch; record in docs/TOMBSTONES.md.
        # (the define is refused at build time in core/experiment_guards_decomposition.mojo)
        if n <= XD_EIGH_ONE_BLOCK_N:
            DevExec._eigh_batch_on(ctx, da, 1, n, dw, dv)
            return Optional[EighTail](None)
        return Optional[EighTail](DevExec._eigh_par_dev(ctx, da, dw, dv, n))

    @staticmethod
    def _eigh_td_try_dev(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], mut dw: DeviceBuffer[DType.float32],
        mut dv: DeviceBuffer[DType.float32], n: Int,
    ) raises -> Optional[EighTail]:
        """x_decomp/eigh_tridiag.mojo on a device copy of `da` (left
        untouched for the fallback), its refusal word read at ONE wait; on
        success the sign flip, the ascending order and the unscale into dw,
        dv (enqueued) and what they read. None: refused, dw and dv not
        written. (The 0.8.66 `_eigh_td_try`, outputs on the device.)"""
        var dz = ctx.enqueue_create_buffer[DType.float32](n * n)
        var dwt = ctx.enqueue_create_buffer[DType.float32](2 * n)  # the values, then the order's positions
        var dinfo = ctx.enqueue_create_buffer[DType.float32](4)
        var hinfo = ctx.enqueue_create_host_buffer[DType.float32](4)
        var scratch = EighTdScratch(ctx, n)
        var dfac = DevExec._eigh_td_start_dev(ctx, da, n, dz, dwt, dinfo, scratch)
        ctx.enqueue_copy(dst_buf=hinfo, src_buf=dinfo)
        ctx.synchronize()
        _ = scratch^
        _ = dinfo^
        var refused = hinfo.unsafe_ptr().unsafe_load(2) != Float32(0.0)
        _ = hinfo^
        if refused:
            _ = dfac^
            _ = dz^
            _ = dwt^
            return Optional[EighTail](None)
        DevExec._eigh_td_finish_dev(ctx, dz, dwt, dfac, dw, dv, n)
        return Optional[EighTail](EighTail(dz^, dwt^, dfac^))

    @staticmethod
    def eigh_td_tried(n: Int) -> Bool:
        """Whether `eigh_into` tries the tridiagonal solve first at this n
        (its own test, for a caller that runs the two halves below itself)."""
        comptime if EIGH_TRIDIAG_ROUTE:
            return n >= TD_MIN_N
        return False

    @staticmethod
    def _eigh_td_start_dev(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], n: Int, mut dz: DeviceBuffer[DType.float32],
        mut dwt: DeviceBuffer[DType.float32], mut dinfo: DeviceBuffer[DType.float32], mut scratch: EighTdScratch,
    ) raises -> DeviceBuffer[DType.float32]:
        """`_eigh_td_try_dev`'s launches up to its wait, ENQUEUED: the work
        copy of `da` (left untouched), the Jacobi's power-of-two range scale
        on the copy and x_decomp/eigh_tridiag.mojo into dz (n x n), dwt (n)
        and dinfo (4; dinfo[2] != 0 is a refusal). Returns the scale's
        factors for `_eigh_td_finish_dev`. Nothing is read: the caller reads
        dinfo at its own wait (lane sp-mcd-wide, 2026-11-20: MinCovDet's
        lockstep reads every candidate's refusal word at ONE wait) and names
        `scratch` past it (one for every solve queued before that wait)."""
        var dfac = ctx.enqueue_create_buffer[DType.float32](es_rect_words(1, n))
        DevExec._eigh_td_start_into(ctx, da, n, dz, dwt, dinfo, scratch, dfac)
        return dfac^

    @staticmethod
    def _eigh_td_start_into(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], n: Int, mut dz: DeviceBuffer[DType.float32],
        mut dwt: DeviceBuffer[DType.float32], mut dinfo: DeviceBuffer[DType.float32], mut scratch: EighTdScratch,
        mut dfac: DeviceBuffer[DType.float32],
    ) raises:
        """`_eigh_td_start_dev` with the scale's factors in the caller's own buffer (`es_rect_words(1, n)` words), which solves
        queued one after another may share, as `scratch`: each one's tail reads them before the next one's launches write."""
        var nn = n * n
        var dwork = scratch.words.create_sub_buffer[DType.float32](scratch.work, nn)
        ctx.enqueue_function[td_copy_kernel](
            da.unsafe_ptr(), dwork.unsafe_ptr(), Int32(nn), grid_dim=_pj_blocks(nn), block_dim=PJ_TPB
        )
        # the Jacobi's power-of-two range scale on the copy
        enqueue_es_scale_rect_into(ctx, _p(dwork), 1, n, n, _p(dfac))
        eigh_td_enqueue(ctx, dwork, n, dz, dwt, dinfo, scratch)

    @staticmethod
    def _eigh_td_finish_dev(
        ctx: DeviceContext, mut dz: DeviceBuffer[DType.float32], mut dwt: DeviceBuffer[DType.float32],
        dfac: DeviceBuffer[DType.float32], mut dw: DeviceBuffer[DType.float32],
        mut dv: DeviceBuffer[DType.float32], n: Int,
    ) raises:
        """`_eigh_td_try_dev`'s launches after an accepted solve, ENQUEUED:
        the sign flip, the ascending order and the unscale into dw (n) and
        dv (n x n). `dwt` holds 2 n words (the order's positions behind the
        values). The caller holds dz, dwt and dfac to its next wait."""
        ctx.enqueue_function[sign_flip_kernel](
            dz.unsafe_ptr(), Int32(n), grid_dim=(n, 1, 1), block_dim=(SIGNFLIP_TPB, 1, 1)
        )
        enqueue_eigh_ascending(ctx, _p(dwt), _p(dz), n, (_p(dwt).unsafe_offset(n)).unsafe_bitcast[Int32](), _p(dw), _p(dv))
        enqueue_es_unscale(ctx, _p(dw), dfac, 1, n)

    @staticmethod
    def _eigh_par_dev(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], mut dw: DeviceBuffer[DType.float32],
        mut dv: DeviceBuffer[DType.float32], n: Int,
    ) raises -> EighTail:
        """The two-sided Jacobi in the round-robin ordering on the device
        copy in `da` (consumed): `eigh_par_cs_kernel` / `eigh_par_update_kernel`
        per round over the whole grid, the convergence test before every
        sweep folded on the device (`_eigh_par_test`, three scalars read),
        then `sign_flip_kernel` and the ascending permutation into dw (n) and
        dv (n x n), enqueued. Returns what that queued tail reads. (The
        0.8.66 `_eigh_par_on`, outputs on the device.)"""
        # lane idn-cov-overflow: the power-of-two range scale
        # (x_decomp/eigh_scale.mojo; the host's `host_eigh_rr_sorted` takes
        # the same), so the convergence test's squares stay finite
        var dfac = enqueue_es_scale(ctx, _p(da), 1, n)
        var m = n + (n % 2)
        var h = m // 2
        var dvr = ctx.enqueue_create_buffer[DType.float32](n * n)
        var dcs = ctx.enqueue_create_buffer[DType.float32](2 * h)
        var doff = ctx.enqueue_create_buffer[DType.float32](4 * n)  # the test's 3 n, then the order's positions
        var dpart = ctx.enqueue_create_buffer[DType.float32](3 * _pj_off_blocks(n))
        var dfold = ctx.enqueue_create_buffer[DType.float32](3)
        var hfold = ctx.enqueue_create_host_buffer[DType.float32](3)
        ctx.enqueue_function[pj_identity_kernel[DType.float32]](dvr.unsafe_ptr(), Int32(n), grid_dim=_pj_blocks(n * n), block_dim=PJ_TPB)
        var converged = False
        var fro_in = Float32(-1.0)
        var fro_now = Float32(0.0)
        var off_last = Float32(0.0)
        for sweep in range(RR_EIGH_SWEEPS + 1):  # driver-loop: over Jacobi sweeps (host convergence test)
            var tst = _eigh_par_test(ctx, da, doff, dpart, dfold, hfold, n)
            if not (tst[2] >= Float32(0.0)):
                raise Error(
                    "eigh: a block of the round-robin Jacobi's convergence test did not run (its mark is"
                    " still -1): a launch failure, not a convergence failure. Check that the binding is"
                    " built for this device."
                )
            off_last = tst[0]
            fro_now = ftz(tst[0] + tst[1])
            if fro_in < Float32(0.0):
                fro_in = fro_now
            if rr_converged(tst[0], tst[1], Float32(JACOBI_TOL)):
                converged = True
                break
            if sweep == RR_EIGH_SWEEPS:
                break
            for rd in range(m - 1):  # driver-loop: over Jacobi rounds of one sweep
                ctx.enqueue_function[eigh_par_cs_kernel](
                    da.unsafe_ptr(), dcs.unsafe_ptr(), Int32(n), Int32(m), Int32(rd),
                    grid_dim=_pj_blocks(h), block_dim=PJ_TPB,
                )
                ctx.enqueue_function[eigh_par_update_kernel](
                    da.unsafe_ptr(), dvr.unsafe_ptr(), dcs.unsafe_ptr(), Int32(n), Int32(m), Int32(rd),
                    grid_dim=_pj_blocks(h * h + n * h), block_dim=PJ_TPB,
                )
                _round_sync(ctx, rd)
        # J^T A J keeps ||A||_F: a solve that moved it is not an answer
        if converged and not rr_fro_kept(fro_in, fro_now):
            converged = False
        if not converged:
            raise Error(
                "eigh: the round-robin Jacobi did not converge in " + String(RR_EIGH_SWEEPS)
                + " sweeps at n = " + String(n) + " (off-diagonal mass " + String(off_last)
                + " of " + String(fro_now) + "). An unconverged decomposition is not returned as if"
                " it were one; check the input for NaN or infinity and rescale columns of very different size."
            )
        ctx.enqueue_function[sign_flip_kernel](
            dvr.unsafe_ptr(), Int32(n), grid_dim=(n, 1, 1), block_dim=(SIGNFLIP_TPB, 1, 1)
        )
        # the last test's kernel left the diagonal of the converged A in
        # doff[2n, 3n); the ascending order on the device
        # (decomposition/spectrum_order_device.mojo)
        enqueue_eigh_ascending(
            ctx, _p(doff).unsafe_offset(2 * n), _p(dvr), n, (_p(doff).unsafe_offset(3 * n)).unsafe_bitcast[Int32](), _p(dw), _p(dv)
        )
        enqueue_es_unscale(ctx, _p(dw), dfac, 1, n)
        # the rounds' and the tests' buffers: the last test above waited for every launch that reads them
        _ = dcs^
        _ = dpart^
        _ = dfold^
        _ = hfold^
        return EighTail(dvr^, doff^, dfac^)

    @staticmethod
    def ols_finite_status_check(words: List[Int32]) raises:
        """`ols_tsqr_factor`'s two finite status words (X at 0, y at 1), already
        on the host: copied down with the means before the factor, landed by
        the factor's own drain (lane ols-regression, 2026-11-14: no second
        copy, no second synchronize, no per-call pinned buffer). A nonzero
        word raises the entry's non-finite refusal, which the door maps to
        scikit-learn's wording (bindings/admitted_input_run.mojo
        admitted_finite_entry_refuse)."""
        if words[0] != Int32(0):
            raise Error("mojolearn: X contains NaN or infinity")
        if words[1] != Int32(0):
            raise Error("mojolearn: y contains NaN or infinity")

    @staticmethod
    def eigh_status_check(hs: HostBuffer[DType.int32], n: Int) raises:
        """An `_eigh_batch_enq` status word, read after the caller's sync: a
        nonzero word raises (DEVIATION 590)."""
        var bad = Int(hs.unsafe_ptr().unsafe_load(0))
        if bad != 0:
            raise Error(
                "eigh: " + String(bad) + " solve(s) at n = " + String(n) + " did not converge in "
                + String(RR_EIGH_SWEEPS) + " sweeps. An unconverged decomposition is not returned as if"
                " it were one; check the input for NaN or infinity and rescale columns of very different size."
            )

    @staticmethod
    def _eigh_on(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], w: F32Ptr, v: F32Ptr, n: Int, uplo: Int
    ) raises:
        """`eigh` on the device matrix in `da` (n x n, overwritten): the
        triangle mirrored when uplo != 0, then `eigh_into`, w and v out to
        host memory at one sync. `eigh` and the resident entry
        (x_decomp/resident.mojo `dev_eigh_run`) both call it."""
        if uplo != 0:
            ctx.enqueue_function[sym_from_triangle_kernel](
                da.unsafe_ptr(), Int32(n), Int32(uplo), grid_dim=_pj_blocks(n * n), block_dim=PJ_TPB
            )
        var dw = ctx.enqueue_create_buffer[DType.float32](n)
        var dv = ctx.enqueue_create_buffer[DType.float32](n * n)
        var tail = DevExec.eigh_into(ctx, da, dw, dv, n)
        _down(ctx, dw, w, n)
        _down(ctx, dv, v, n * n)
        ctx.synchronize()
        _ = tail^
        _ = dw^
        _ = dv^

    @staticmethod
    def _eigh_batch_enq(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], batch: Int, n: Int,
        mut dw: DeviceBuffer[DType.float32], mut dvo: DeviceBuffer[DType.float32],
    ) raises -> EighBatch:
        """`eigh_op_dense` on `batch` n x n problems already on the device in
        `da` (consumed): dw (batch x n ascending), dvo (batch x n x n,
        vectors in columns), ENQUEUED; the answer's status word counts the
        unconverged problems (read it with `eigh_status_check`), and the
        answer holds what the launches read: name it past the caller's
        wait."""
        var gate = step_gate_open_word(ctx)
        var status = ctx.enqueue_create_buffer[DType.int32](1)
        var scratch = ctx.enqueue_create_buffer[DType.float32](eigh_op_dense_words(batch, n))
        eigh_op_dense(ctx, gate, da, dw, dvo, status, batch, n, _p(scratch))
        return EighBatch(status^, gate^, scratch^)

    @staticmethod
    def _eigh_jacobi_on(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], w: F32Ptr, v: F32Ptr, n: Int
    ) raises:
        """The round-robin Jacobi at EVERY n (`_eigh_jacobi_dev`: one block up
        to XD_EIGH_ONE_BLOCK_N, the per-round multi-block launches above) on
        the device matrix in `da` (consumed), w and v out to host memory. For
        the callers whose host oracle is the Jacobi at every size (the
        spectral Lanczos projected solve, x_decomp/rr_solve.mojo); `_eigh_on`
        takes the tridiagonal route from TD_MIN_N. Lane perf-decomp-eigh
        (2026-11-13): was `eigh_op_dense` (one block) at every n."""
        var dw = ctx.enqueue_create_buffer[DType.float32](n)
        var dv = ctx.enqueue_create_buffer[DType.float32](n * n)
        var tail = DevExec._eigh_jacobi_dev(ctx, da, dw, dv, n)
        _down(ctx, dw, w, n)
        _down(ctx, dv, v, n * n)
        ctx.synchronize()
        _ = tail^
        _ = dw^
        _ = dv^

    @staticmethod
    def _eigh_batch_on(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], batch: Int, n: Int,
        mut dw: DeviceBuffer[DType.float32], mut dvo: DeviceBuffer[DType.float32],
    ) raises:
        """`_eigh_batch_enq`, then ONE sync for its status word; an
        unconverged problem raises. (Was `_rr_batch_on` /
        `_rr_batch_enq` / `_rr_batch_check`, the same kernel.)"""
        var solve = DevExec._eigh_batch_enq(ctx, da, batch, n, dw, dvo)
        var hs = ctx.enqueue_create_host_buffer[DType.int32](1)
        ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=solve.status)
        ctx.synchronize()
        _ = solve^
        DevExec.eigh_status_check(hs, n)

    @staticmethod
    def eigh_batch(a: F32Ptr, w: F32Ptr, v: F32Ptr, batch: Int, n: Int) raises:
        """`eigh` of `batch` n x n problems stacked in `a`, one block each
        (`eigh_op_dense`): w batch x n ascending, v batch x n x n (vectors
        in columns); the same words `eigh` gives each one below TD_MIN_N."""
        if batch <= 0:
            return
        var ctx = xd_ctx()
        var da = _up(ctx, a, batch * n * n)
        var dw = ctx.enqueue_create_buffer[DType.float32](batch * n)
        var dvo = ctx.enqueue_create_buffer[DType.float32](batch * n * n)
        var solve = DevExec._eigh_batch_enq(ctx, da, batch, n, dw, dvo)
        _down(ctx, dw, w, batch * n)
        _down(ctx, dvo, v, batch * n * n)
        var hs = ctx.enqueue_create_host_buffer[DType.int32](1)
        ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=solve.status)
        ctx.synchronize()
        _ = da^
        _ = dw^
        _ = dvo^
        _ = solve^
        _ = ctx^
        DevExec.eigh_status_check(hs, n)

    @staticmethod
    def lle_apply(wb: F32Ptr, idx: F32Ptr, emb: F32Ptr, dst: F32Ptr, nq: Int, nf: Int, nn: Int, nc: Int) raises:
        """LLE transform's out = W E[idx] (`lle_apply_cell`), one thread a cell."""
        var ctx = xd_ctx()
        var dwb = _up(ctx, wb, nq * nn)
        var di = _up(ctx, idx, nq * nn)
        var de = _up(ctx, emb, nf * nc)
        var dout = ctx.enqueue_create_buffer[DType.float32](max(nq * nc, 1))
        ctx.enqueue_function[lle_apply_kernel](
            _p(dwb), _p(di), _p(de), _p(dout), Int32(nq), Int32(nn), Int32(nc), grid_dim=_blocks(nq * nc), block_dim=TPB
        )
        _down(ctx, dout, dst, nq * nc)
        ctx.synchronize()
        _ = dwb^
        _ = di^
        _ = de^
        _ = dout^
        _ = ctx^

    @staticmethod
    def lle_local(
        x: F32Ptr, idx: F32Ptr, bmat: F32Ptr, method: Int, n: Int, d: Int, nn: Int, nc: Int, tol: Float32
    ) raises:
        """LocallyLinearEmbedding's stacked factor B for method 0 LTSA (n nn x
        n), 1 Hessian (n (nn - 1 - nc) x n), 2 modified (n nn x n), every
        per-sample step a cell of x_decomp/lle_local.mojo on the device and
        the local eigensolves batched (x_decomp/rr_batch.mojo). B is written
        whole (zeros included); one download."""
        var ctx = xd_ctx()
        var nn2 = n * nn * nn
        var rows = n * (nn - 1 - nc) if method == 1 else n * nn
        var dx = _up(ctx, x, n * d)
        var di = _up(ctx, idx, n * nn)
        var db = ctx.enqueue_create_buffer[DType.float32](max(rows * n, 1))
        enqueue_fill(ctx, db, Float32(0.0))
        var dg = ctx.enqueue_create_buffer[DType.float32](max(nn2, 1))
        var dmu = ctx.enqueue_create_buffer[DType.float32](max(n * d, 1))
        if method == 2:
            ctx.enqueue_function[lle_gram_kernel](
                _p(dx), _p(di), _p(dx), _p(dg), Int32(n), Int32(d), Int32(nn), grid_dim=_blocks(nn2), block_dim=TPB
            )
        else:
            ctx.enqueue_function[lle_mean_kernel](
                _p(dx), _p(di), _p(dmu), Int32(n), Int32(d), Int32(nn), grid_dim=_blocks(n * d), block_dim=TPB
            )
            ctx.enqueue_function[lle_gram_kernel](
                _p(dx), _p(di), _p(dmu), _p(dg), Int32(n), Int32(d), Int32(nn), grid_dim=_blocks(nn2), block_dim=TPB
            )
        var dw = ctx.enqueue_create_buffer[DType.float32](max(n * nn, 1))
        var dv = ctx.enqueue_create_buffer[DType.float32](max(nn2, 1))
        DevExec._eigh_batch_on(ctx, dg, n, nn, dw, dv)
        if method == 0:
            ctx.enqueue_function[ltsa_kernel](
                _p(dv), _p(di), _p(db), Int32(n), Int32(nn), Int32(nc), grid_dim=_blocks(nn2), block_dim=TPB
            )
        elif method == 1:
            var ncy = hessian_ncy(nc)
            var ncol = nn - 1 - nc
            var extra = ncol - nc * (nc + 1) // 2
            var dq = ctx.enqueue_create_buffer[DType.float32](max(n * nn * ncy, 1))
            ctx.enqueue_function[hessian_q_kernel](
                _p(dv), _p(dq), Int32(n), Int32(nn), Int32(nc), grid_dim=_blocks(n), block_dim=TPB
            )
            var dvc = ctx.enqueue_create_buffer[DType.float32](max(nn2, 1))
            if extra > 0:
                var dc = ctx.enqueue_create_buffer[DType.float32](max(nn2, 1))
                ctx.enqueue_function[hessian_comp_kernel](
                    _p(dq), _p(dc), Int32(n), Int32(nn), Int32(nc), grid_dim=_blocks(nn2), block_dim=TPB
                )
                var dw2 = ctx.enqueue_create_buffer[DType.float32](max(n * nn, 1))
                DevExec._eigh_batch_on(ctx, dc, n, nn, dw2, dvc)
                _ = dc^
                _ = dw2^
            ctx.enqueue_function[hessian_kernel](
                _p(dq), _p(dvc), _p(di), _p(db), Int32(n), Int32(nn), Int32(nc), tol,
                grid_dim=_blocks(n * ncol), block_dim=TPB,
            )
            ctx.synchronize()
            _ = dq^
            _ = dvc^
        else:
            var nev = min(d, nn)
            var dwr = ctx.enqueue_create_buffer[DType.float32](max(n * nn, 1))
            var drho = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
            var dscr = ctx.enqueue_create_buffer[DType.float32](max(3 * n * nn, 1))
            ctx.enqueue_function[mlle_weights_kernel](
                _p(dw), _p(dv), _p(dwr), _p(drho), _p(dscr), Int32(n), Int32(nn), Int32(nev), Int32(nc),
                grid_dim=_blocks(n), block_dim=TPB,
            )
            # eta = the median of rho: an exact radix sort of its keys
            var keys = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
            var vals = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
            var tk = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
            var tv = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
            var cnt = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(n), 1))
            ctx.enqueue_function[mlle_key_kernel](
                _p(drho), keys.unsafe_ptr(), vals.unsafe_ptr(), Int32(n), grid_dim=_blocks(n), block_dim=TPB
            )
            fast_radix_sort_pairs_u32(ctx, n, keys, vals, tk, tv, cnt)
            var dsrt = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
            ctx.enqueue_function[mlle_unkey_kernel](keys.unsafe_ptr(), _p(dsrt), Int32(n), grid_dim=_blocks(n), block_dim=TPB)
            ctx.enqueue_function[mlle_rows_kernel](
                _p(dw), _p(dv), _p(dwr), _p(di), _p(db), _p(dscr), _p(dsrt), Int32(n), Int32(nn), Int32(nev), tol,
                grid_dim=_blocks(n), block_dim=TPB,
            )
            ctx.synchronize()
            _ = dwr^
            _ = drho^
            _ = dscr^
            _ = keys^
            _ = vals^
            _ = tk^
            _ = tv^
            _ = cnt^
            _ = dsrt^
        _down(ctx, db, bmat, rows * n)
        ctx.synchronize()
        _ = dx^
        _ = di^
        _ = db^
        _ = dg^
        _ = dmu^
        _ = dw^
        _ = dv^
        _ = ctx^

    @staticmethod
    def cd_rows(w: F32Ptr, hht: F32Ptr, xht: F32Ptr, perm: I32Ptr, viol: F32Ptr, n: Int, k: Int) raises:
        var ctx = xd_ctx()
        var dw = _up(ctx, w, n * k)
        var dh = _up(ctx, hht, k * k)
        var dx = _up(ctx, xht, n * k)
        var dp = _up_i(ctx, perm, k)
        var dv = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        ctx.enqueue_function[cd_rows_kernel](
            dw.unsafe_ptr(), dh.unsafe_ptr(), dx.unsafe_ptr(), dp.unsafe_ptr(), dv.unsafe_ptr(), Int32(n), Int32(k),
            grid_dim=_blocks(n), block_dim=TPB,
        )
        _down(ctx, dw, w, n * k)
        _down(ctx, dv, viol, n)
        ctx.synchronize()
        _ = dw^
        _ = dh^
        _ = dx^
        _ = dp^
        _ = dv^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def orth(a: F32Ptr, m: Int, l: Int) raises:
        """`orth_on_device`: under IDENTICAL one blocked TSQR pass with the
        rank-guarded selection (RSVD_IDN_TSQR_ORTHO) for the shapes the TSQR
        takes; otherwise two passes of R (`qr_factor`), the rank guard on the
        device and A R^-1 by rows (`trsm_kernel`). One upload, one download."""
        var ctx = xd_ctx()
        # the matrix, then the passes' scratch, in one buffer
        var cells = m * l if m * l > 0 else 1
        var held = ctx.enqueue_create_buffer[DType.float32](cells + orth_work_floats(m, l))
        _up_into(ctx, held, a, m * l)
        var da = held.create_sub_buffer[DType.float32](0, cells)
        orth_on_device(ctx, da, m, l, held, cells)
        _down(ctx, da, a, m * l)
        ctx.synchronize()
        _ = da^
        _ = held^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def orth_diag(a: F32Ptr, m: Int, l: Int, diag: F32Ptr) raises:
        """`orth`, and `diag` (l floats) the product of the two passes' R
        diagonals (`orth_on_device_diag`). One upload, two downloads."""
        var ctx = xd_ctx()
        # the matrix, then the passes' scratch, in one buffer
        var cells = m * l if m * l > 0 else 1
        var held = ctx.enqueue_create_buffer[DType.float32](cells + orth_diag_work_floats(m, l))
        _up_into(ctx, held, a, m * l)
        var da = held.create_sub_buffer[DType.float32](0, cells)
        var dd = ctx.enqueue_create_buffer[DType.float32](l if l > 0 else 1)
        enqueue_fill(ctx, dd, Float32(1.0))
        orth_on_device_diag(ctx, da, m, l, dd, True, held, cells)
        _down(ctx, da, a, m * l)
        _down(ctx, dd, diag, l)
        ctx.synchronize()
        _ = da^
        _ = held^
        _ = dd^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def svd(a: F32Ptr, m: Int, n: Int, s: F32Ptr, v: F32Ptr) raises:
        """The tall route: the bounded Householder QR, then the one-sided
        Jacobi SVD of R in the round-robin order (x_decomp/rr_svd.mojo, one
        block a pair, every pair of a round at once) keeping V."""
        # TWO SVD BODIES, THE REASON (audit w530-t13a): linalg.svdvals keeps its own values-only cyclic Jacobi (no V)
        # beside this round-robin one; x_decomp/linalg_public.mojo `host_svdvals` states why both stay until the owed
        # A/B (docs/apple-fast/EXPERIMENTS.md `MOJOLEARN_XD_FAST_SVDVALS_RR_BODY`) decides
        DevExec.svd_cells(a, m, n, s, v, QRB_CELLS)

    @staticmethod
    def svd_cells(a: F32Ptr, m: Int, n: Int, s: F32Ptr, v: F32Ptr, qr_cells: Int) raises:
        """`svd` with the QR's work per launch named: dense_check proves the
        bits do not depend on it. cgr-decomp (2026-10-03): the one-block
        cyclic solvers (`svd_of_r`, `one_sided_svd2_chunk_kernel`) and their
        MOJOLEARN_XD_JACOBI switch are replaced by the round-robin rounds."""
        var ctx = xd_ctx()
        var da = _up(ctx, a, m * n)
        DevExec._svd_on(ctx, da, m, n, s, v, qr_cells)
        _ = da^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def _svd_on(
        ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], m: Int, n: Int, s: F32Ptr, v: F32Ptr, qr_cells: Int
    ) raises:
        """`svd_cells` on the device matrix in `da` (m x n, overwritten by the
        QR): s (n) and v (n x n) out to host memory, every launch waited for.
        `svd_cells` and the resident entry (x_decomp/resident.mojo
        `dev_svd_py`, lane fam-decomp) both call it: one launch sequence."""
        # TOMBSTONE: MOJOLEARN_XD_FAST_SVD_ONE_BLOCK (NOISE: NV L40S 8 cells, median 1.00, 0.97..1.05) deleted 2026-11-24 by lane/o3-decomp (ab-outcome-3); code recoverable at c23cb55fda.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XD_FAST_SVD_ONE_BLOCK.ab-outcome-3.patch
        var s_buf = ctx.enqueue_create_buffer[DType.float32](n)
        var vt = ctx.enqueue_create_buffer[DType.float32](n * n)
        var rounds = DevExec._svd_rounds(ctx, da, m, n, qr_cells, s_buf, vt)
        var v_buf = ctx.enqueue_create_buffer[DType.float32](n * n)
        ctx.enqueue_function[pj_transpose_kernel[DType.float32]](_p(vt), _p(v_buf), Int32(n), grid_dim=_pj_blocks(n * n), block_dim=PJ_TPB)
        _down(ctx, s_buf, s, n)
        _down(ctx, v_buf, v, n * n)
        ctx.synchronize()
        _ = rounds^
        # a NaN left is a launch cut short (or a NaN input): refused (the
        # test runs on the device copy, lane cpu3-core)
        var t_nan = xd_first_where(ctx, s_buf, n, 1, 2)
        if t_nan >= 0:
            raise Error("x_decomp svd: singular value " + String(t_nan) + " of " + String(n)
                        + " is NaN after the solve (a device launch cut short, or a NaN input): refused")
        _ = vt^
        _ = v_buf^
        _ = s_buf^

    @staticmethod
    def svd_desc_into[W: DType](
        ctx: DeviceContext, mut da: DeviceBuffer[W], m: Int, n: Int, qr_cells: Int,
        mut s_out: DeviceBuffer[W], mut vt_out: DeviceBuffer[W],
    ) raises -> SvdTail[W]:
        """`_svd_on`'s solve (the round launches, `_svd_rounds`) of the tall
        device matrix in `da` (m x n, consumed) with the outputs left on the
        device in the descending order every caller sorts into: s_out (n,
        descending, ties in index order) and vt_out (n x n, row a the right
        singular vector of s_out[a]), by x_decomp/svd_ops.mojo's order kernels
        (`so_desc_rank_kernel`, `so_desc_commit_kernel`: `svd_order`'s
        words). A NaN singular value raises (one wait, `_svd_on`'s test).
        The answer is what the queued order reads: name it, s_out and vt_out
        past the next wait on `ctx` (an earlier solve's is done here: this
        one waits before its order).

        Lane perf-decomp-eigh (2026-11-13): the resident kit's SVD
        (x_decomp/kit_device.mojo `DKit.svd`; FactorAnalysis EM every
        iteration, LLE's subspace iteration, PLS) ran `svd_op_tall`, the
        Jacobi of R in ONE block, by default since lane n9b-device-svd-qr
        (2026-11-09), while that route was the B arm
        MOJOLEARN_XD_FAST_SVD_ONE_BLOCK of `_svd_on` (deleted 2026-11-24,
        no faster on the NVIDIA L40S). Measured against
        0.8.66: factor-analysis/istella fit NVIDIA 6525 -> 15992 ms (2.45x),
        AMD 4143 -> 19733 ms (4.76x). This is 0.8.66's solve (round
        launches over the whole grid) with n9b's resident order."""
        var s_buf = ctx.enqueue_create_buffer[W](n)
        var vt = ctx.enqueue_create_buffer[W](n * n)
        var rounds = DevExec._svd_rounds(ctx, da, m, n, qr_cells, s_buf, vt)
        var t_nan = xd_first_where(ctx, s_buf, n, 1, 2)
        _ = rounds^  # the test above waited
        if t_nan >= 0:
            raise Error("x_decomp svd: singular value " + String(t_nan) + " of " + String(n)
                        + " is NaN after the solve (a device launch cut short, or a NaN input): refused")
        var gate = step_gate_open_word(ctx)
        var gp = I32Ptr(unsafe_from_address=Int(gate.unsafe_ptr()))
        var pos = ctx.enqueue_create_buffer[DType.int32](n)
        var bad = ctx.enqueue_create_buffer[DType.int32](1)
        enqueue_fill(ctx, bad, Int32(0))
        var pp = I32Ptr(unsafe_from_address=Int(pos.unsafe_ptr()))
        var pb = I32Ptr(unsafe_from_address=Int(bad.unsafe_ptr()))
        ctx.enqueue_function[so_desc_rank_kernel[W]](
            gp, _p(s_buf), pp, pb, Int32(n), grid_dim=_blocks(n), block_dim=TPB
        )
        ctx.enqueue_function[so_desc_commit_kernel[W]](
            gp, _p(s_buf), _p(vt), pp, pb, _p(s_out), _p(vt_out), Int32(n), grid_dim=_blocks(n * n), block_dim=TPB
        )
        return SvdTail[W](s_buf^, vt^, gate^, pos^, bad^)

    @staticmethod
    def _svd_rounds[W: DType](
        ctx: DeviceContext, mut da: DeviceBuffer[W], m: Int, n: Int, qr_cells: Int,
        mut s_buf: DeviceBuffer[W], mut vt: DeviceBuffer[W],
    ) raises -> SvdRounds[W]:
        """The solve `_svd_on` and `svd_desc_into` share, on the device matrix
        in `da` (m x n, overwritten by the QR): the range scale, the bounded
        QR, the round-robin one-sided Jacobi of R^T by round launches (a
        wait every XD_SVD_GROUP sweeps for the convergence word), the
        norms and the unscale. On return (in stream order) s_buf (n) holds
        the singular values in the Jacobi's column order and vt (n x n) the
        right singular vectors in its ROWS. An unconverged solve raises.
        The answer is what the queued launches still read: name it past the
        caller's own wait. (Lane perf-decomp-eigh: `_svd_on`'s body, split out unchanged.)

        Over the word W (lane S10e, 2027-01-02). THE QR IS EACH WIDTH'S OWN: of
        float32 words the bounded one, whose kernels are tuned for them
        (x_decomp/householder_qr.mojo, the split panel); of binary64 ones the
        sliced one (x_decomp/qr_sliced.mojo), whose R it leaves in place."""
        var r_words = n * n
        comptime if W != DType.float32:
            r_words = 1  # (the sliced QR's R lies in da)
        var r_buf = ctx.enqueue_create_buffer[W](r_words)
        var rt = ctx.enqueue_create_buffer[W](n * n)
        var mm = n + (n % 2)
        var h = mm // 2
        # TOMBSTONE: MOJOLEARN_IDN_SVD_TALL_LEAN (noise) deleted 2026-10-11 by f4b8fa942; code recoverable at f4b8fa942^.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_SVD_TALL_LEAN.patch
        var flags = ctx.enqueue_create_buffer[DType.float32](max(h, 1) * XD_SVD_GROUP)
        var dfirst = ctx.enqueue_create_buffer[DType.int32](XD_SVD_GROUP)
        var hfirst = ctx.enqueue_create_host_buffer[DType.int32](XD_SVD_GROUP)
        ctx.synchronize()
        # lane idn-cov-overflow: the power-of-two range scale of
        # x_decomp/eigh_scale.mojo on A before the QR (its column norms and
        # the Jacobi's ||r_i||^2 are folded squares); s unscaled below, U
        # and V do not move. `HostExec.svd` takes the same.
        var dfac = enqueue_es_scale_rect(ctx, _p(da), 1, m, n)
        # bounded in work per launch and poisoned (x_decomp/qr_bounded.mojo):
        # a launch macOS cut short leaves NaN in R, hence in s, refused below
        comptime if W == DType.float32:
            var scratch = ctx.enqueue_create_buffer[DType.float32](qr_slice_count(m, n) * n * n)
            var tall = rebind[DeviceBuffer[DType.float32]](da).copy()  # (handles of the two buffers)
            var corner = rebind[DeviceBuffer[DType.float32]](r_buf).copy()
            _ = qr_factor_bounded(ctx, tall, scratch, corner, m, n, qr_cells)
            _ = scratch^  # (the QR drains its passes)
            _ = tall^
            _ = corner^
            ctx.enqueue_function[pj_transpose_kernel[W]](_p(r_buf), _p(rt), Int32(n), grid_dim=_pj_blocks(n * n), block_dim=PJ_TPB)
        else:
            var tau = ctx.enqueue_create_buffer[W](n)
            var scratch = ctx.enqueue_create_buffer[W](qs_geqrf_words(m, n))
            qs_geqrf_device(ctx, da, tau, m, n, _p(scratch))
            ctx.enqueue_function[svd_rt_kernel[W]](_p(da), _p(rt), Int32(n), grid_dim=_pj_blocks(n * n), block_dim=PJ_TPB)
            ctx.synchronize()
            _ = tau^  # read by the launches the wait ended
            _ = scratch^
        ctx.enqueue_function[pj_identity_kernel[W]](_p(vt), Int32(n), grid_dim=_pj_blocks(n * n), block_dim=PJ_TPB)
        var converged = n < 2
        var executed = 0
        while not converged and executed < X_DECOMP_SVD_SWEEPS:
            # XD_SVD_GROUP sweeps behind one wait (IDN_XD_SVD_GROUP), sweep g
            # of the group on flag slice g and lowest-flag word g
            var group = min(XD_SVD_GROUP, X_DECOMP_SVD_SWEEPS - executed)
            enqueue_fill(ctx, flags, Float32(0.0))
            enqueue_fill(ctx, dfirst, XD_NO_FLAG)
            for sg in range(group):
                var fl = _p(flags).unsafe_offset(sg * h)
                for rd in range(mm - 1):
                    ctx.enqueue_function[rs_round_kernel[W]](
                        _p(rt), _p(vt), fl, Int32(n), Int32(mm), Int32(rd),
                        unum[W, X_DECOMP_SVD_TOL if W == DType.float32 else X_DECOMP_SVD_TOL_64](),
                        grid_dim=h, block_dim=RS_TPB,
                    )
                    _round_sync(ctx, rd)
                # the sweep's rotation flags fold on the device in every mode
                # (lane cpu3-core: the host walk over the h flags is gone)
                ctx.enqueue_function[xd_flag_first_kernel](
                    fl, Int32(h), dfirst.unsafe_ptr().unsafe_offset(sg), grid_dim=_blocks(h), block_dim=TPB
                )
            ctx.enqueue_copy(dst_buf=hfirst, src_buf=dfirst)
            ctx.synchronize()
            for sg in range(group):  # small-loop(group: sweeps behind one wait, at most XD_SVD_GROUP = 4): one readback word per sweep
                executed += 1
                var any = hfirst.unsafe_ptr().unsafe_load(sg) != XD_NO_FLAG
                if not any:
                    converged = True
                    break
        if not converged:
            raise Error(
                "x_decomp svd: the round-robin one-sided Jacobi did not converge in " + String(X_DECOMP_SVD_SWEEPS)
                + " sweeps at n_cols = " + String(n) + ". An unconverged decomposition is not returned as if it"
                " were one; check the input for NaN or infinity and rescale columns of very different size."
            )
        ctx.enqueue_function[rs_norm_kernel[W]](_p(rt), _p(s_buf), Int32(n), grid_dim=n, block_dim=RS_TPB)
        enqueue_es_unscale(ctx, _p(s_buf), dfac, 1, n)
        # waited for above: each group of sweeps drains its flags
        _ = flags^
        _ = dfirst^
        _ = hfirst^
        return SvdRounds[W](r_buf^, rt^, dfac^)

    @staticmethod
    def lasso_rows(
        g: F32Ptr, q: F32Ptr, w: F32Ptr, h: F32Ptr, its: F32Ptr, n: Int, k: Int, alpha: Float32,
        max_iter: Int, tol: Float32, positive: Bool,
    ) raises:
        var ctx = xd_ctx()
        var dg = _up(ctx, g, k * k)
        var dq = _up(ctx, q, n * k)
        var dw = _up(ctx, w, n * k)
        var dh = ctx.enqueue_create_buffer[DType.float32](n * k if n * k > 0 else 1)
        var di = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        var grp = False
        comptime if DECOMP_FAST_LASSO_GRP:
            # lane/apple-fast-gap-clus3: a 32-thread block per row (x_decomp/lasso_grp.mojo)
            grp = n > 0 and k >= 1 and k <= LG_MAXK
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d1bf9a2e59.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
        if grp:
            ctx.enqueue_function[lasso_grp_kernel](
                dg.unsafe_ptr(), dq.unsafe_ptr(), dw.unsafe_ptr(), di.unsafe_ptr(), Int32(n), Int32(k),
                alpha, Int32(max_iter), tol, Int32(1 if positive else 0), grid_dim=n, block_dim=LG_TPB,
            )
        else:
            ctx.enqueue_function[lasso_rows_kernel](
                dg.unsafe_ptr(), dq.unsafe_ptr(), dw.unsafe_ptr(), dh.unsafe_ptr(), di.unsafe_ptr(), Int32(n), Int32(k),
                alpha, Int32(max_iter), tol, Int32(1 if positive else 0), grid_dim=_blocks(n), block_dim=TPB,
            )
        _down(ctx, dw, w, n * k)
        _down(ctx, di, its, n)
        ctx.synchronize()
        _ = dg^
        _ = dq^
        _ = dw^
        _ = dh^
        _ = di^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def lu_aux(
        lu: F32Ptr, piv: I32Ptr, pm: F32Ptr, im: F32Ptr, diag: F32Ptr, stats: F32Ptr, n: Int, clamp: Int
    ) raises:
        """An LU factor's companions on the device: pm / im the swaps' row
        order and its inverse (`lu_perm_kernel`), stats = (max |u_ii|, zero
        pivots, negative pivots, swaps), diag = u_ii, and with `clamp` the
        pivots under eps max |u_jj| floored (lu written back)."""
        var ctx = xd_ctx()
        var dl = _up(ctx, lu, n * n)
        DevExec._lu_aux_on(ctx, _p(dl), piv, pm, im, diag, stats, n, clamp)
        if clamp != 0:
            _down(ctx, dl, lu, n * n)
        ctx.synchronize()
        _ = dl^
        _ = ctx^

    @staticmethod
    def _lu_aux_on(
        ctx: DeviceContext, pl: F32Ptr, piv: I32Ptr, pm: F32Ptr, im: F32Ptr, diag: F32Ptr, stats: F32Ptr, n: Int,
        clamp: Int,
    ) raises:
        """`lu_aux` on the device factor at `pl` (n x n, its tiny pivots
        floored in place with `clamp`); piv, pm, im, diag and stats are host
        memory. Waits. `lu_aux` and the resident entry (x_decomp/resident.mojo
        `dev_lu_aux_py`, lane fam-decomp) both call it: one launch sequence."""
        var nb = _pj_off_blocks(n)
        var dp = _up_i(ctx, piv, n)
        var dpm = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        var dim = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        var dd = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        var dpart = ctx.enqueue_create_buffer[DType.float32](4 * nb)
        var dst = ctx.enqueue_create_buffer[DType.float32](4)
        var pp = I32Ptr(unsafe_from_address=Int(dp.unsafe_ptr()))
        ctx.enqueue_function[lu_perm_kernel](pp, _p(dpm), Int32(n), Int32(0), grid_dim=_blocks(n), block_dim=TPB)
        ctx.enqueue_function[lu_perm_kernel](pp, _p(dim), Int32(n), Int32(1), grid_dim=_blocks(n), block_dim=TPB)
        ctx.enqueue_function[lu_aux_part_kernel](pl, pp, _p(dpart), Int32(n), grid_dim=nb, block_dim=RR_OFF_TPB)
        ctx.enqueue_function[lu_aux_fold_kernel](_p(dpart), _p(dst), Int32(nb), grid_dim=1, block_dim=RR_OFF_TPB)
        ctx.enqueue_function[lu_aux_clamp_kernel](
            pl, _p(dd), _p(dst), Int32(n), Int32(clamp), grid_dim=_blocks(n), block_dim=TPB
        )
        _down(ctx, dpm, pm, n)
        _down(ctx, dim, im, n)
        _down(ctx, dd, diag, n)
        _down(ctx, dst, stats, 4)
        ctx.synchronize()
        _ = dp^
        _ = dpm^
        _ = dim^
        _ = dd^
        _ = dpart^
        _ = dst^

    @staticmethod
    def lars_rows(g: F32Ptr, q: F32Ptr, w: F32Ptr, na: F32Ptr, n: Int, k: Int, m: Int, nnz: Int) raises:
        """sparse_encode 'lars': one thread a row (`lars_row`)."""
        var ctx = xd_ctx()
        var per = k * k + LARS_ROW_EXTRA * k
        var dg = _up(ctx, g, k * k)
        var dq = _up(ctx, q, n * k)
        var dw = ctx.enqueue_create_buffer[DType.float32](n * k if n * k > 0 else 1)
        var ds = ctx.enqueue_create_buffer[DType.float32](n * per if n * per > 0 else 1)
        var dn = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d1bf9a2e59.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
        ctx.enqueue_function[lars_rows_kernel](
            dg.unsafe_ptr(), dq.unsafe_ptr(), dw.unsafe_ptr(), ds.unsafe_ptr(), dn.unsafe_ptr(), Int32(n), Int32(k),
            Int32(m), Int32(nnz), grid_dim=_blocks(n), block_dim=TPB,
        )
        _down(ctx, dw, w, n * k)
        _down(ctx, dn, na, n)
        ctx.synchronize()
        _ = dg^
        _ = dq^
        _ = dw^
        _ = ds^
        _ = dn^
        _ = ctx^

    @staticmethod
    def omp_rows(g: F32Ptr, q: F32Ptr, w: F32Ptr, s: F32Ptr, na: F32Ptr, n: Int, k: Int, nnz: Int) raises:
        var ctx = xd_ctx()
        var per = k * k + 3 * k
        # TOMBSTONE: MOJOLEARN_DECOMP_FAST_OMP_BLOCK (unmeasured Apple FAST opt-in arm, EXP:449 verdict owed) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 6aa22d61f9.
        # Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_OMP_BLOCK.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
        # DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_DECOMP_FAST_OMP_BLOCK: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
        # TOMBSTONE: MOJOLEARN_DECOMP_FAST_OMP_BLOCK (opt-in arm: one OMP block per row; EXP:449 OPEN, no A/B recorded) deleted 2026-11-15 by lane/expdel2-17-decomposition; code recoverable at 0d75c7cca2.
        # Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_OMP_BLOCK.patch; record in docs/TOMBSTONES.md.
        # DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_DECOMP_FAST_OMP_BLOCK: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
        # (Sweep 2026-11-15: x_decomp/omp_block.mojo (DECOMP_FAST_OMP_BLOCK, omp_block_fits, omp_block_kernel), with no importer left, deleted; restore it from 7c6df8f9f7 with the patch.)
        var dg = _up(ctx, g, k * k)
        var dq = _up(ctx, q, n * k)
        var dw = ctx.enqueue_create_buffer[DType.float32](n * k if n * k > 0 else 1)
        var ds = ctx.enqueue_create_buffer[DType.float32](n * per if n * per > 0 else 1)
        var dn = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d1bf9a2e59.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
        ctx.enqueue_function[omp_rows_kernel](
            dg.unsafe_ptr(), dq.unsafe_ptr(), dw.unsafe_ptr(), ds.unsafe_ptr(), dn.unsafe_ptr(), Int32(n), Int32(k),
            Int32(nnz), grid_dim=_blocks(n), block_dim=TPB,
        )
        _down(ctx, dw, w, n * k)
        _down(ctx, dn, na, n)
        ctx.synchronize()
        _ = dg^
        _ = dq^
        _ = dw^
        _ = ds^
        _ = dn^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def rand_gamma(dst: F32Ptr, count: Int, seed: UInt32, stream: UInt32, shape: Float32) raises:
        var ctx = xd_ctx()
        var dout = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
        ctx.enqueue_function[gamma_kernel](
            dout.unsafe_ptr(), Int32(count), seed, stream, shape, grid_dim=_blocks(count), block_dim=TPB
        )
        _down(ctx, dout, dst, count)
        ctx.synchronize()
        _ = dout^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def lda_rows(
        x: F32Ptr, ew: F32Ptr, d: F32Ptr, e: F32Ptr, s: F32Ptr, its: F32Ptr, n: Int, k: Int, v: Int,
        prior: Float32, max_iter: Int, tol: Float32,
    ) raises:
        var ctx = xd_ctx()
        var dx = _up(ctx, x, n * v)
        var dw = _up(ctx, ew, k * v)
        var dd = _up(ctx, d, n * k)
        var de = _up(ctx, e, n * k)
        var ds = ctx.enqueue_create_buffer[DType.float32](n * (v + k) if n > 0 else 1)
        var di = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        launch_lda_rows(ctx, _p(dx), _p(dw), _p(dd), _p(de), _p(ds), _p(di), n, k, v, prior, max_iter, tol)
        _down(ctx, dd, d, n * k)
        _down(ctx, de, e, n * k)
        _down(ctx, di, its, n)
        ctx.synchronize()
        _ = dx^
        _ = dw^
        _ = dd^
        _ = de^
        _ = ds^
        _ = di^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def dijkstra_rows(w: F32Ptr, dist: F32Ptr, reached: F32Ptr, n: Int) raises:
        # the compressed arcs (x_decomp/graph_cells.mojo `arc_count_row` / `arc_fill_row`, the undirected weight once
        # per arc) are built on the host (data movement, the checks' path; the product's run builds them on the device:
        # x_decomp/graph_device.mojo `dev_graph_dijkstra_run`), then every row runs on the device through the one
        # shortest-path body, DIJKSTRA_ROWS rows a launch so the heap and position scratch stay small
        var rp = List[Int32](length=n + 1, fill=Int32(0))
        var cnt = List[Int32](length=n if n > 0 else 1, fill=Int32(0))
        var pc = I32Ptr(unsafe_from_address=Int(cnt.unsafe_ptr()))
        for u in range(n):  # driver-loop: over the nodes (the checks' host arc build)
            arc_count_row(u, w, n, pc)
        for u in range(n):  # driver-loop: over the nodes (the offsets' running sum)
            rp[u + 1] = rp[u] + cnt[u]
        var ne = Int(rp[n])
        var adj = List[Int32](length=ne if ne > 0 else 1, fill=Int32(0))
        var wt = List[Float32](length=ne if ne > 0 else 1, fill=Float32(0))
        var prp = I32Ptr(unsafe_from_address=Int(rp.unsafe_ptr()))
        var padj = I32Ptr(unsafe_from_address=Int(adj.unsafe_ptr()))
        var pwt = F32Ptr(unsafe_from_address=Int(wt.unsafe_ptr()))
        for u in range(n):  # driver-loop: over the nodes (the checks' host arc build)
            arc_fill_row(u, w, n, prp, padj, pwt)
        var ctx = xd_ctx()
        var drp = _up_i(ctx, prp, n + 1)
        var dadj = _up_i(ctx, padj, ne)
        var dwt = _up(ctx, pwt, ne)
        var dd = ctx.enqueue_create_buffer[DType.float32](n * n if n > 0 else 1)
        var chunk = max(1, min(n, DIJKSTRA_ROWS))
        var dpos = ctx.enqueue_create_buffer[DType.int32](chunk * n if n > 0 else 1)
        var dh = ctx.enqueue_create_buffer[DType.int32](chunk * n if n > 0 else 1)
        var dr = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        var r0 = 0
        while r0 < n:  # driver-loop: over the launches of DIJKSTRA_ROWS rows
            var rows = min(chunk, n - r0)
            ctx.enqueue_function[dijkstra_kernel](
                drp.unsafe_ptr(), dadj.unsafe_ptr(), dwt.unsafe_ptr(), dd.unsafe_ptr(),
                dh.unsafe_ptr(), dpos.unsafe_ptr(), dr.unsafe_ptr(), Int32(n), Int32(r0), Int32(rows),
                grid_dim=_blocks(rows), block_dim=TPB,
            )
            r0 += rows
        _down(ctx, dd, dist, n * n)
        _down(ctx, dr, reached, n)
        ctx.synchronize()
        _ = drp^
        _ = dadj^
        _ = dwt^
        _ = dd^
        _ = dpos^
        _ = dh^
        _ = dr^
        ctx.synchronize()
        _ = ctx^
        _ = rp^
        _ = cnt^
        _ = adj^
        _ = wt^

    @staticmethod
    def barycenter_rows(
        x: F32Ptr, y: F32Ptr, nbr: F32Ptr, wt: F32Ptr, flags: F32Ptr, n: Int, ny: Int, d: Int, k: Int, reg: Float32
    ) raises:
        var ctx = xd_ctx()
        var dx = _up(ctx, x, n * d)
        var dy = _up(ctx, y, ny * d)
        var dnb = _up(ctx, nbr, n * k)
        var dwt = ctx.enqueue_create_buffer[DType.float32](n * k if n * k > 0 else 1)
        var ds = ctx.enqueue_create_buffer[DType.float32](n * (k * k + k * d) if n > 0 else 1)
        var df = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        ctx.enqueue_function[barycenter_kernel](
            dx.unsafe_ptr(), dy.unsafe_ptr(), dnb.unsafe_ptr(), dwt.unsafe_ptr(), ds.unsafe_ptr(), df.unsafe_ptr(),
            Int32(n), Int32(d), Int32(k), reg, grid_dim=_blocks(n), block_dim=TPB,
        )
        _down(ctx, dwt, wt, n * k)
        _down(ctx, df, flags, n)
        ctx.synchronize()
        _ = dx^
        _ = dy^
        _ = dnb^
        _ = dwt^
        _ = ds^
        _ = df^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def als_rows(c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, flags: F32Ptr, n: Int, m: Int, f: Int, reg: Float32) raises:
        var ctx = xd_ctx()
        var dc = _up(ctx, c, n * m)
        var dy = _up(ctx, y, m * f)
        var dg = _up(ctx, yty, f * f)
        var dx = ctx.enqueue_create_buffer[DType.float32](n * f if n * f > 0 else 1)
        var ns = als_scratch(n, f)
        var ds = ctx.enqueue_create_buffer[DType.float32](ns if ns > 0 else 1)
        var df = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        launch_als_rows(ctx, _p(dc), _p(dy), _p(dg), _p(dx), _p(ds), _p(df), n, m, f, m, 1, reg)
        _down(ctx, dx, x, n * f)
        _down(ctx, df, flags, n)
        ctx.synchronize()
        _ = dc^
        _ = dy^
        _ = dg^
        _ = dx^
        _ = ds^
        _ = df^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def absmax_sign(a: F32Ptr, dst: F32Ptr, n: Int, d: Int, by_col: Bool) raises:
        var ctx = xd_ctx()
        var da = _up(ctx, a, n * d)
        var cnt = d if by_col else n
        var dout = ctx.enqueue_create_buffer[DType.float32](cnt if cnt > 0 else 1)
        var ns = absmax_scratch(n, d, by_col)
        var dp = ctx.enqueue_create_buffer[DType.float32](ns if ns > 0 else 1)
        launch_absmax(ctx, _p(da), _p(dout), _p(dp), n, d, by_col)
        _down(ctx, dout, dst, cnt)
        ctx.synchronize()
        _ = da^
        _ = dout^
        _ = dp^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def geqrf(a: F32Ptr, tau: F32Ptr, m: Int, n: Int) raises:
        """Every fold over slices of rows, a fixed tree (x_decomp/
        qr_sliced.mojo; lane hr-qr), on every column at every size."""
        # TOMBSTONE: MOJOLEARN_QR_FAST_DEV (DROPPED-slower: rab3-qrdev istella 1628.1 -> 7319.9 ms, taxi 47.6 -> 91.7) deleted 2026-10-09
        # on lane/owed-deletions-D1 (x_decomp/fast_qr.mojo grid-fold geqrf / orgqr, with its sub-arm MOJOLEARN_AFCL_L09); code
        # recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_QR_FAST_DEV.patch; record in docs/TOMBSTONES.md.
        var ctx = xd_ctx()
        var kk = m if m < n else n
        var da = _up(ctx, a, m * n)
        var dt = ctx.enqueue_create_buffer[DType.float32](kk if kk > 0 else 1)
        var scratch = ctx.enqueue_create_buffer[DType.float32](qs_geqrf_words(m, n))
        qs_geqrf_device(ctx, da, dt, m, n, _p(scratch))
        _down(ctx, da, a, m * n)
        _down(ctx, dt, tau, kk)
        ctx.synchronize()
        _ = scratch^
        _ = da^
        _ = dt^
        _ = ctx^

    @staticmethod
    def orgqr(h: F32Ptr, tau: F32Ptr, q: F32Ptr, m: Int, n: Int, kk: Int, qc: Int) raises:
        # TOMBSTONE: MOJOLEARN_QR_FAST_DEV (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1: see geqrf.
        var ctx = xd_ctx()
        var dh = _up(ctx, h, m * n)
        var dt = _up(ctx, tau, kk if kk > 0 else 1)
        var dq = ctx.enqueue_create_buffer[DType.float32](m * qc if m * qc > 0 else 1)
        var scratch = ctx.enqueue_create_buffer[DType.float32](qs_orgqr_words(m, qc))
        qs_orgqr_device(ctx, dh, dt, dq, m, n, kk, qc, _p(scratch))
        _down(ctx, dq, q, m * qc)
        ctx.synchronize()
        _ = scratch^
        _ = dh^
        _ = dt^
        _ = dq^
        _ = ctx^

    @staticmethod
    def als_cg_rows(c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, steps: F32Ptr, n: Int, m: Int, f: Int, reg: Float32, cg: Int) raises:
        var ctx = xd_ctx()
        var dc = _up(ctx, c, n * m)
        var dy = _up(ctx, y, m * f)
        var dg = _up(ctx, yty, f * f)
        var dx = _up(ctx, x, n * f)
        var ds = ctx.enqueue_create_buffer[DType.float32](n * 3 * f if n * f > 0 else 1)
        var dstp = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
        ctx.enqueue_function[als_cg_kernel](
            dc.unsafe_ptr(), dy.unsafe_ptr(), dg.unsafe_ptr(), dx.unsafe_ptr(), ds.unsafe_ptr(), dstp.unsafe_ptr(),
            Int32(n), Int32(m), Int32(f), reg, Int32(cg), grid_dim=_blocks(n), block_dim=TPB,
        )
        _down(ctx, dx, x, n * f)
        _down(ctx, dstp, steps, n)
        ctx.synchronize()
        _ = dc^
        _ = dy^
        _ = dg^
        _ = dx^
        _ = ds^
        _ = dstp^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def qr_r(a: F32Ptr, m: Int, n: Int, r: F32Ptr) raises:
        # A goes up straight from the caller's memory in every mode (lane
        # cpu3-core: the List staging arm, a host copy loop, is gone; the
        # same buffers and launch, the same words). Merge 2026-10-05: this is
        # FA_FAST_QRR's FAST + Apple upload (lane apple-fast-rec-decomp) taken
        # in every mode; its _OFF rollback (the host List staging) is gone with
        # the staging itself, same R bits (FA_FAST_QRR deleted 2026-11-15).
        _validate_shape(m, n, "qr")
        var ctx = xd_ctx()
        var da = _up(ctx, a, m * n)
        DevExec._qr_r_on(ctx, da, m, n, r)
        _ = da^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def _qr_r_on(ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], m: Int, n: Int, r: F32Ptr) raises:
        """R (n x n, host memory at `r`) of the Householder QR of the device
        matrix in `da` (m x n, destroyed by `qr_factor`): `device_qr_r`'s
        buffers and launch. Waits. The caller has validated the shape."""
        var scratch = ctx.enqueue_create_buffer[DType.float32](qr_slice_count(m, n) * n * n)
        var r_buf = ctx.enqueue_create_buffer[DType.float32](n * n)
        ctx.synchronize()
        _ = qr_factor(ctx, da, scratch, r_buf, m, n)
        _down(ctx, r_buf, r, n * n)
        ctx.synchronize()
        _ = scratch^
        _ = r_buf^

    @staticmethod
    def tsqr_factor(a: F32Ptr, b: F32Ptr, r: F32Ptr, m: Int, d: Int, nrhs: Int, keep: Bool) raises -> Int:
        """The blocked TSQR on the device (x_decomp/tsqr_device.mojo)."""
        # lane ne2-i-j (2026-11-07): the QR family's plan, read once here
        # (x_decomp/tsqr_multi_gpu.mojo; one device unless a parallel driver
        # bound a plan, and the same words either way)
        var plan = tsqr_plan_current()
        var ctx = xd_ctx()
        var n = d + nrhs
        # with keep, the five buffers move into a heap owner whose address is
        # the handle (lane linalg-owner, 2026-11-22; no process slot)
        var held = List[DeviceBuffer[DType.float32]]()
        # THE FOLD X WORD (core/fold_x_device.mojo, lane vdf-scope-linear3): a
        # LinearRegression fold without the centered one-entry route (no
        # intercept, unweighted) hands its slot here; `_up_fold_x` copies it
        # on the device (host words: the upload, unchanged).
        if nrhs == 0:
            var da = _up_fold_x(ctx, a, m * n)
            held = ts_factor_dispatch(plan, ctx, da, m, n, r, keep)
            _ = da^
        else:
            var ta = _up_fold_x(ctx, a, m * d)
            # (audit w1090b) the right-hand sides too: LinearRegression's targets in a slot, as given or prepared
            # (glm/impl/ols_prep_device.mojo). `_up` read a slot's word as a host address. One compare for host words
            var tb = _up_fold_x(ctx, b, m * nrhs)
            var da = ts_pack_device(ctx, ta, tb, m, d, nrhs)
            comptime if IDN_XD_NO_WAIT:
                # no wait before the factorization: a and b live until its own
                held = ts_factor_dispatch(plan, ctx, da, m, n, r, keep)
                _ = ta^
                _ = tb^
            else:
                ctx.synchronize()
                _ = ta^
                _ = tb^
                held = ts_factor_dispatch(plan, ctx, da, m, n, r, keep)
            _ = da^
        ctx.synchronize()
        _ = ctx^
        if keep:
            return ts_dev_owner_new(held^, m, n)
        return 0

    @staticmethod
    def ols_tsqr_factor(
        a: F32Ptr, b: F32Ptr, r: F32Ptr, mu: F32Ptr, ymean: MutPointer[UInt64, MutAnyOrigin], m: Int, d: Int
    ) raises:
        """LinearRegression's centered TSQR in ONE entry (lane
        idn-dense-linalg): X (m x d) and y (m) go up once; the exact column
        sums (`col_sums_buf`), the means (`col_means_buf`), the centering
        (`center_cell`, inside the pack) and the blocked TSQR of
        [X - mu | y - ymean] all read the resident buffers. The words of
        lm_col_sums + lm_center + tsqr_factor, which crossed X four times."""
        # lane ne2-i-j (2026-11-07): the QR family's plan, read once here;
        # under `fit_gram_estimator(..., devices=...)` the TSQR's row blocks
        # run over its devices (x_decomp/tsqr_multi_gpu.mojo, the same
        # words), one device otherwise.
        var plan = tsqr_plan_current()
        var ctx = xd_ctx()
        var n = d + 1
        # THE FOLD X WORD (core/fold_x_device.mojo, lane vdf-scope-linear2): a
        # negative X address names a model-selection fold's rows in a device
        # store slot (glm/linear_member.mojo `_fold_device`): one device
        # copy instead of the upload, the same words; tested below as uploaded.
        var ta = _up_fold_x(ctx, a, m * d)
        # (audit w1090b) y too: a session's targets lent beside its X (core/member_abi.mojo MEMBER_DEVICE_Y_FIT) come here
        # as a slot's word, which `_up` read as a host address. One compare for host words
        var tb = _up_fold_x(ctx, b, m)
        # The finite test of the words this entry uploads (lane
        # fable-perf-classical-0855, 2026-11-13; core/admitted_finite_status.mojo):
        # two status words on the stream, read with the factor's one drain.
        # Before, LinearRegression's door scanned X on the host (its one
        # new pass over X against 0.8.55, whose as_f32_c scanned nothing):
        # ols/taxi fit NVIDIA L40S 16.5 -> 18.9 ms, AMD 13.2 -> 14.2 ms
        # (candidate 4c2340386abc vs the 0.8.55 column, 2026-11-13,
        # ~/mojolearn-evidence/measure-candidate/*-4c2340386abc). The door
        # defers X to this entry and refuses in scikit-learn's wording
        # (bindings/admitted_input_run.mojo admitted_finite_entry_refuse).
        var dstat = ctx.enqueue_create_buffer[DType.int32](2)
        # lane fb16-audit (2026-11-18): ONE fill of both words, then the two
        # tests (the d652a4b0a1 form). `enqueue_finite_word` fills its own
        # word, so two calls cost two fills here, one launch more per fit
        # than before. Under MOJOLEARN_ADMIT_FAST_FINITE_VERDICT each word is
        # one single-block launch with no fill, so the helper stays there.
        comptime if ADMIT_FAST_FINITE_VERDICT:
            enqueue_finite_word(ctx, ta.unsafe_ptr(), m * d, dstat, 0)
            enqueue_finite_word(ctx, tb.unsafe_ptr(), m, dstat, 1)
        else:
            enqueue_fill(ctx, dstat, Int32(0))
            if m * d > 0:
                enqueue_finite_status(ctx, ta.unsafe_ptr(), m * d, dstat.unsafe_ptr(), 0)
            if m > 0:
                enqueue_finite_status(ctx, tb.unsafe_ptr(), m, dstat.unsafe_ptr(), 1)
        # The words come down with the means below (pageable host words; the
        # factor's final synchronize lands them): no pinned buffer per call.
        var hstat = List[Int32](length=2, fill=0)
        var d_sx = ctx.enqueue_create_buffer[DType.uint64](d)
        var d_sy = ctx.enqueue_create_buffer[DType.uint64](1)
        col_sums_pair_buf(ctx, ta, tb, d_sx, d_sy, m, d)
        var d_mx = ctx.enqueue_create_buffer[DType.float32](d)
        var d_my = ctx.enqueue_create_buffer[DType.float32](1)
        var d_m64 = ctx.enqueue_create_buffer[DType.uint64](n)
        col_means_buf(ctx, d_sx, d_sy, d_mx, d_my, d_m64, m, d)
        var da = ts_pack_center_device(ctx, ta, tb, d_mx, d_my, m, d)
        # the fit's outputs: mu (float32) and the y mean (binary64 bits)
        ctx.enqueue_copy(dst_ptr=mu, src_buf=d_mx)
        ctx.enqueue_copy(dst_ptr=ymean, src_buf=d_m64.create_sub_buffer[DType.uint64](d, 1))
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(hstat.unsafe_ptr())),
                         src_buf=dstat)
        # This entry's own copies down and waits, counted under
        # -D MOJOLEARN_STEP_PHASE_TIMERS (core/step_phase.mojo; nothing
        # otherwise; checks/ols_call_cost_check.mojo). The factor's own
        # waits (col_sums_buf, ts_factor_finish) are not counted here.
        step_count_d2h()
        step_count_d2h()
        step_count_d2h()
        comptime if TARGET_COLUMN == COLUMN_APPLE:
            ctx.synchronize()
            step_count_sync()
        try:
            _ = ts_factor_dispatch(plan, ctx, da, m, n, r, False)
        except factor_error:
            # A non-finite X or y reaches R as NaN, and the factor's own R
            # refusal (x_decomp/tsqr_device.mojo ts_factor_device, "R entry
            # ... is NaN") drains and raises before the status words above
            # are read: read them now, so a non-finite input refuses with
            # the admission message first on every column (Apple, NVIDIA,
            # AMD; lane ols-finite-refusal-apple, 2026-11-13). Only the
            # refusal path pays this read; a finite fit reads the words once
            # below, as before. The refusal path drains again before it reads
            # them: a factor error raised before the factor's own drain.
            ctx.synchronize()
            step_count_sync()
            DevExec.ols_finite_status_check(hstat)
            raise factor_error^
        # ts_factor_dispatch's last step synchronizes (R into the host r),
        # so the status words copied above have landed.
        DevExec.ols_finite_status_check(hstat)
        _ = hstat^
        _ = dstat^
        _ = ta^
        _ = tb^
        _ = d_sx^
        _ = d_sy^
        _ = d_mx^
        _ = d_my^
        _ = d_m64^
        _ = da^
        _ = ctx^

    # TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch

    @staticmethod
    def lu_gesv(a: F32Ptr, b: F32Ptr, info: F32Ptr, n: Int, nrhs: Int) raises:
        """numpy.linalg.solve with the factor resident (lane
        idn-dense-linalg): `lu`'s launches, then `lu_solve`'s on the same
        device buffers; b (n x nrhs) becomes X, a is only read, info as
        `lu`'s. The factor and the pivots never visit the host."""
        if n <= 0 or nrhs <= 0:
            return
        var ctx = xd_ctx()
        var da = _up(ctx, a, n * n)
        var dp = ctx.enqueue_create_buffer[DType.int32](n)
        var di = ctx.enqueue_create_buffer[DType.float32](1)
        var ds = ctx.enqueue_create_buffer[DType.float32](LU_SCAL_LEN)
        var dact = ctx.enqueue_create_buffer[DType.float32](n)
        var pp = I32Ptr(unsafe_from_address=Int(dp.unsafe_ptr()))
        launch_lu(ctx, _p(da), pp, _p(di), _p(ds), _p(dact), n)
        comptime if TARGET_COLUMN == COLUMN_APPLE:
            ctx.synchronize()
        var ub = _up(ctx, b, n * nrhs)
        var ui = ctx.enqueue_create_buffer[DType.float32](n)
        var ud = ctx.enqueue_create_buffer[DType.float32](n * nrhs)
        launch_lu_solve(ctx, _p(da), pp, _p(ub), _p(ui), _p(ud), n, nrhs, 0)
        _down(ctx, ud, b, n * nrhs)
        _down(ctx, di, info, 1)
        ctx.synchronize()
        _ = da^
        _ = dp^
        _ = di^
        _ = ds^
        _ = dact^
        _ = ub^
        _ = ui^
        _ = ud^
        ctx.synchronize()
        _ = ctx^

    @staticmethod
    def tsqr_apply(handle: Int, c: F32Ptr, q: F32Ptr, m: Int, n: Int, k: Int) raises:
        """Q c over the factorization `handle` owns; the owner is freed on
        every path (k == 0 only frees it)."""
        var owner = ts_dev_owner(handle)
        try:
            if k == 0:
                return
            if owner[].m != m or owner[].n != n:
                raise Error("x_decomp tsqr: no kept factorization of this shape (tsqr_r with keep first)")
            var ctx = xd_ctx()
            var dq = ts_apply_device(ctx, c, owner[].bufs, m, n, k)
            _down(ctx, dq, q, m * k)
            ctx.synchronize()
            _ = dq^
            _ = ctx^
        finally:
            ts_dev_release(handle)

    @staticmethod
    def vendor() -> String:
        return String(COMPILED_VENDOR)
