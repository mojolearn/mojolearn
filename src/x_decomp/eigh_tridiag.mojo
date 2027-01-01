# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""lane/apple-fast-w4-eigh (2026-10-04): FAST + Apple eigh by Householder
tridiagonalization, double-float bisection and twisted-factorization vectors,
FAST + Apple.

Why: main's eigh on the board (n = 4096) is the round-robin Jacobi. Every
round of every sweep reads and writes the whole matrix (4095 rounds a sweep,
two launches each), 43.7 s on the M3 against numpy's 4.8 s, and its float32
rotations leave a 6.1e-5 eigenvalue error (numpy 3.5e-8). The tangent and
cache repairs (EIGH_FAST_TANGENT, EIGH_TANGENT_CACHE) fixed the error but kept
the Jacobi's cost. This is a different algorithm (LAPACK's ssytrd + bisection
+ inverse iteration, laid out for the GPU):

1. Tridiagonalize, A = Q T Q^T, in panels of TD_NB columns (LAPACK latrd,
   lower). Per column four grid launches: `td_col_kernel` (the column
   updated by the panel's earlier reflectors, block partial norms, d_j),
   `td_gemv_kernel` (every block folds the partials into the reflector, then
   y = A_trail v one threadgroup a row, the 2 jj panel dot products, and the
   v / e_j / tau_j stores; v is kept in A's column j below the diagonal for
   step 4), `td_p_kernel` (p = tau (y - V W^T v - W V^T v), partial p . v)
   and `td_w_kernel` (w = p - tau/2 (p . v) v). Per panel one rank-2 TD_NB
   update of the trailing square (`td_syr2k_kernel`, 32 x 32 tiles).
2. Eigenvalues of T by Sturm-count bisection in double-float (two float32
   words, error-free two-sum / fma two-product, the compensated arithmetic
   131a0d78a already ran on the M3), one thread per eigenvalue index, T
   scaled by a power of two (exact). df64 matters: the float32 eigenvalue of
   T is not accurate enough for the vectors below.
3. Eigenvectors of T by the twisted factorization (Dhillon's one-shot inverse
   iteration): T - lambda = L+ D+ L+^T = U- D- U-^T, r = argmin |gamma_r|,
   z_r = 1 and the two bidiagonal recurrences out from r, all in df64, one
   thread per eigenvalue. Vector error ~ eps_df ||T|| / gap, eps_df ~ 1e-14,
   so no reorthogonalization is needed above TD_GAP_MIN_REL.
4. V = Q Z: panels last to first in compact WY form, Z -= Y (T_p (Y^T Z))
   (`td_gram_kernel`, `td_tfac_kernel`, `td_bt_s_kernel` split over rows,
   `td_bt_t_kernel`, `td_bt_z_kernel`).

Refusal: a gap below TD_GAP_MIN_REL max|lambda| (repeated or clustered
eigenvalues, where one-shot vectors are not orthogonal), a nonfinite or
out-of-range T, or a nonfinite vector norm sets info[2]; the caller then runs
main's round-robin Jacobi on the untouched input. One readback decides.
"""
from std.math import fma
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_EIGH_TRIDIAG
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from std.sys.compile import is_defined
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    identical_div,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
    ftz,
)
from core.device_room import device_room
from core.device_zero import enqueue_fill
from gemm.block_update import BLK_TPB, blk_gemm_sub, blk_pack_kernel, blk_workspace_floats
from gemm.checks.gemm_identical import identical_gemm_into, identical_gemm_workspace_max_floats
from gemm.contract import OP_NN, OP_NT, OP_TN
from x_decomp.cells import F32Ptr, I32Ptr
# The host-safe half (constants, route switch, df64 helpers, per-thread
# items), shared verbatim with the CPU column (x_decomp/eigh_tridiag_host.mojo).
from x_decomp.eigh_tridiag_cells import (
    tf_add,
    tf_fma,
    tf_mul,
    EIGH_TD_IDN,
    TD_BISECT_MAX,
    TD_EPS_DF,
    TD_GAP_MIN_REL,
    TD_MIN_N,
    TD_NB,
    TD_PIVMIN,
    TD_TPB,
    _quick,
    _td_cell_kern,
    _td_house,
    _td_v,
    _td_y,
    _two_sum,
    df_div,
    df_guard,
    df_neg,
    df_sq,
    td_bisect_item,
    td_finite,
    td_gap_item,
    td_scale_kern,
    td_sturm_kern,
    td_tfac_item,
    td_vec_item,
)

#: Promotion preparation, 2026-10-04; source e79a96e03d0331450a65544a7f55d06c7b140576.
#: M3 w2-eigh-panels-q-20261004: original main-relative criterion PASS across
#: eight cases, exact finite B<=A for every metric; no tolerance added.
#: Board eigerr 6.08669e-5 -> 4.26951e-7, residual 5.37499e-5 -> 6.13409e-7,
#: orthogonality .0011713 -> 1.68868e-6. Absolute 3.5e-7 target still FAIL;
#: Gram fallback orthogonality FAIL unchanged. Opponent-quality HOLD remains.
#: The handoff explicitly permits main-relative acceptance, not a fake strict PASS.
#: M3 w2-eigh-panels-t-20261004: 43765.6 -> 700.3 ms (one run/arm).
#: Same synchronized output storage as the Jacobi.
# TOMBSTONE: MOJOLEARN_EIGH_FAST_TRIDIAG_PANELS_OFF (unmeasured old path beside the FAST Apple default, EXP:931 M3 43765.6 -> 700.3 ms) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 15bbecfc2b.
# Restore: git apply experiments/removed/MOJOLEARN_EIGH_FAST_TRIDIAG_PANELS_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-classical (2026-12-02): `or CF_EIGH_TRIDIAG` opens this FAST route on the NVIDIA and AMD fast set by default
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo). False in identical.
comptime EIGH_FAST_TRIDIAG = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_EIGH_TRIDIAG
#: lane gap-linalg (2026-10-08; plan gaps-2026-10-08 (git history) section 3.1):
#: the same algorithm promoted to IDENTICAL on NVIDIA and AMD. Default on
#: since 2026-10-11 (see below). What makes it identical:
#:   1. every product that meets an add, every division and every sqrt in
#:      this file is spelled through checks/numerics (`identical_mul_add`,
#:      `identical_mul`, `identical_div`, `identical_sqrt`): one rounding
#:      each, no contraction left to the backend (IDENTITY_PATHS rows 9, 10,
#:      49). Under FAST those names are the plain operators, so the Apple
#:      FAST route compiles the expressions it had.
#:   2. every cross-thread fold is a fixed partition: the block folds of
#:      `td_col_kernel`, `td_gemv_kernel`, `td_p_kernel`, `td_w_kernel` and
#:      `td_gram_kernel` are shared-memory trees over TD_TPB = 256 slots
#:      (a comptime count, not a wave width) whose per-thread partials cover
#:      rows at a fixed stride of TD_TPB, and the partial arrays they fold
#:      are indexed by block over a grid that is a function of (n, j) only.
#:      The bisection and the twisted recurrences are per-thread serial.
#:   3. the two n^3 products go through the identical GEMM
#:      (gemm/block_update.mojo): the rank-2k trailing update
#:      `A -= [V | W] [W | V]^T` as ONE OP_NT product at k = 2 TD_NB = 64
#:      (one leaf: the chain runs the V W^T terms q = 0..31 then the W V^T
#:      terms), and the back-transform `Z -= Y (T (Y^T Z))` as three
#:      products (OP_TN at k = rows, the contract's fold tree; OP_NN at
#:      k = 32 twice).
#:   4. the refusal is decided by T's bits (identical on both vendors), so
#:      both take the same branch; the fallback is the identical Jacobi.
#: BITS CHANGE against the Jacobi (a different algorithm); NVIDIA, AMD and
#: Apple move together. The host column runs the same route since
#: 2026-10-13 (x_decomp/eigh_tridiag_host.mojo, `HostExec.eigh`; lane
#: apple-neighbors-gpu-cpu): before, it kept the Jacobi, so every eigh from
#: n = TD_MIN_N differed between the GPU and CPU columns (KernelPCA's dense
#: solve in bindings/mojolearn/tests/test_x_neighbors_repeat.py). The
#: definitions EIGH_TD_IDN, TD_* and the df64 helpers live in
#: x_decomp/eigh_tridiag_cells.mojo. The FAST Apple route is untouched in structure
#: (`td_syr2k_kernel`, `td_bt_*_kernel`).
#: PROMOTED to the IDENTICAL default (lane eigh-promote, 2026-10-11).
#: A/B one run per arm, main@5876e9205, eigh/synthetic (algos family):
#:   AMD MI325X  8620.1 ms -> 353.7 ms (run a1600)
#:   NVIDIA L40S 21119.9 ms -> 367.2 ms (run v0006)
#:   digest dbbb891997... on both vendors (NV == AMD: identical);
#:   max_eigenvalue_error 5.95e-05 -> 3.69e-07, relative_residual 6.67e-07.
#: The Jacobi path stays compiled as the refusal fallback.
#: Either route: `DevExec._eigh_on` reads this.
comptime EIGH_TRIDIAG_ROUTE = EIGH_FAST_TRIDIAG or EIGH_TD_IDN
# TOMBSTONE: MOJOLEARN_EIGH_FAST_PANEL_DF (DROPPED-slower: rab3-eighdf 693.09 -> 1107.60 ms, +59.8%) and its _OFF deleted
# 2026-11-08 by 27c5e3aff3; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_EIGH_FAST_PANEL_DF.patch
comptime TD_NBP = TD_NB + 1
#: Threads per block of the one-thread-per-eigenvalue kernels (small blocks
#: spread n threads over more cores).
comptime TD_EIG_TPB = 32
#: Row splits of the back-transform's Y^T Z.
comptime TD_KSPLIT = 16
#: Panels between waits (bounds a command buffer's length). On every vendor: a caller may queue many solves before its
#: own wait (x_decomp/kit_device.mojo `_ls_eigh`, one a candidate), so without these the queue has no bound in their number.
#: OWED A/B (lane w1437; docs/apple-fast/EXPERIMENTS.md): -D MOJOLEARN_IDN_TD_PACE_APPLE_ONLY=1 keeps the waits every 4 panels for
#: Metal, whose command buffers have a length. Elsewhere a solve then waits once in TD_IN_FLIGHT launches, and a caller that queues
#: several solves asks `td_solves_queued` how many go before its own wait. The same words: a wait reads nothing.
comptime TD_PACED = TARGET_HAS_APPLE_GPU or not is_defined["MOJOLEARN_IDN_TD_PACE_APPLE_ONLY"]()
#: the most launches queued between two waits without the pacing: a few MB of arguments, and far past the depth at which more in
#: flight hides any more of a launch's cost
comptime TD_IN_FLIGHT = 1 << 14
#: launches of one panel: four a column in the reduction, a dozen in the trailing update and the back-transform
comptime _TD_PANEL_LAUNCHES = 4 * TD_NB + 12
comptime TD_SYNC_PANELS = 4 if TD_PACED else TD_IN_FLIGHT // _TD_PANEL_LAUNCHES


def td_solves_queued(ctx: DeviceContext, solves: Int, n: Int) raises -> Int:
    """How many of `solves` n x n solves are queued before a wait: all of them where the pacing waits of each bound the queue; else as
    many as TD_IN_FLIGHT launches hold, and as the device's free memory holds the answers of (core/device_room.mojo; a solve reads
    no other's words, so none depends on the count). At least one."""
    comptime if TD_PACED:
        return solves
    var most = max(1, TD_IN_FLIGHT // (_td_npan(n) * _TD_PANEL_LAUNCHES))
    return max(1, device_room(ctx, min(solves, most), 4 * (n * n + 4 * n + 8)))



# ===========================================================================
# 1. Tridiagonalization (panels of TD_NB reflectors)
# ===========================================================================


def td_copy_kernel(src: F32Ptr, dst: F32Ptr, count_in: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count_in):
        dst.unsafe_store(t, ftz(src.unsafe_load(t)))



# TOMBSTONE: MOJOLEARN_EIGH_FAST_PANEL_DF (_td_cell_df, _td_cell_any: the double-float column read) deleted 2026-11-08 by
# 27c5e3aff3; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_EIGH_FAST_PANEL_DF.patch


def td_col_kernel(
    a: F32Ptr, vp: F32Ptr, wp: F32Ptr, xcol: F32Ptr, part: F32Ptr, dd: F32Ptr, n_in: Int32, j_in: Int32,
    jj_in: Int32,
):
    """Column j updated by the panel's earlier reflectors: xcol[i] = A_cur[i, j]
    (rows > j), part[b] = block b's sum of xcol[i]^2 over rows > j + 1, and
    (block 0) d_j = A_cur[j, j]; at j = n - 2 also d_{n-1} (the last
    reflector is the identity). grid ceil((n - j - 1) / TD_TPB)."""
    var n = Int(n_in)
    var j = Int(j_in)
    var jj = Int(jj_in)
    var b = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var red = stack_allocation[TD_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var i = j + 1 + b * TD_TPB + tid
    var s = Float32(0.0)
    if i < n:
        var x = _td_cell_kern(a, vp, wp, n, i, j, jj)
        xcol.unsafe_store(i, x)
        if i >= j + 2:
            s = tf_mul(x, x)
    red[unsafe_offset=tid] = s
    barrier()
    var w = TD_TPB // 2
    while w > 0:
        if tid < w:
            red[unsafe_offset=tid] = tf_add(red[unsafe_offset=tid], red[unsafe_offset=tid + w])
        barrier()
        w = w // 2
    if tid == 0:
        part.unsafe_store(b, red[unsafe_offset=0])
    if b == 0 and tid == 1:
        dd.unsafe_store(j, _td_cell_kern(a, vp, wp, n, j, j, jj))
        if j == n - 2:
            dd.unsafe_store(n - 1, _td_cell_kern(a, vp, wp, n, n - 1, n - 1, jj))



def td_gemv_kernel(
    a: F32Ptr, xcol: F32Ptr, part: F32Ptr, vp: F32Ptr, wp: F32Ptr, vv: F32Ptr, tau: F32Ptr, ee: F32Ptr,
    y: F32Ptr, tv: F32Ptr, n_in: Int32, j_in: Int32, jj_in: Int32, np_in: Int32,
):
    """Every block first forms column j's reflector (`_td_house` of the
    td_col_kernel partials), then:
    blocks 0 .. m - 1 (m = n - j - 1): y[j + 1 + b] = A[j + 1 + b, j + 1 :] . v
    (stale A; td_p_kernel folds in the panel's earlier reflectors);
    blocks m .. m + 2 jj - 1: tv[q] = W[:, q] . v (q < jj), V[:, q - jj] . v;
    the last ceil(m / TD_TPB) blocks store v (vv, V[:, jj], A[j + 1 :, j])
    and e_j, tau_j."""
    var n = Int(n_in)
    var j = Int(j_in)
    var jj = Int(jj_in)
    var m = n - j - 1
    var b = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var red = stack_allocation[TD_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    # column j's reflector from the partial sums, folded in the same order
    # in every block (so every block holds the same scalars)
    var np_ = Int(np_in)
    var s0 = Float32(0.0)
    var q0 = tid
    while q0 < np_:
        s0 = tf_add(s0, part.unsafe_load(q0))
        q0 += TD_TPB
    red[unsafe_offset=tid] = s0
    barrier()
    var w0 = TD_TPB // 2
    while w0 > 0:
        if tid < w0:
            red[unsafe_offset=tid] = tf_add(red[unsafe_offset=tid], red[unsafe_offset=tid + w0])
        barrier()
        w0 = w0 // 2
    var hh = _td_house(xcol.unsafe_load(j + 1), red[unsafe_offset=0])
    barrier()
    var scale = hh[2]
    if b >= m + 2 * jj:
        var i = j + 1 + (b - m - 2 * jj) * TD_TPB + tid
        if i < n:
            var v = _td_v(xcol, j, scale, i)
            vv.unsafe_store(i, v)
            vp.unsafe_store(i * TD_NB + jj, v)
            a.unsafe_store(i * n + j, v)
        if b == m + 2 * jj and tid == 0:
            ee.unsafe_store(j, hh[0])
            tau.unsafe_store(j, hh[1])
        return
    var s = Float32(0.0)
    # TOMBSTONE: MOJOLEARN_EIGH_FAST_PANEL_DF (the double-float GEMV row) deleted 2026-11-08 by 27c5e3aff3; code recoverable at 41ffcec665.
    # Restore: git apply experiments/removed/MOJOLEARN_EIGH_FAST_PANEL_DF.patch
    if b < m:
        var row = (j + 1 + b) * n
        var c = j + 1 + tid
        while c < n:
            s = tf_fma(a.unsafe_load(row + c), _td_v(xcol, j, scale, c), s)
            c += TD_TPB
    else:
        var q = b - m
        var i = j + 1 + tid
        if q < jj:
            while i < n:
                s = tf_fma(wp.unsafe_load(i * TD_NB + q), _td_v(xcol, j, scale, i), s)
                i += TD_TPB
        else:
            var q2 = q - jj
            while i < n:
                s = tf_fma(vp.unsafe_load(i * TD_NB + q2), _td_v(xcol, j, scale, i), s)
                i += TD_TPB
    red[unsafe_offset=tid] = s
    barrier()
    var w = TD_TPB // 2
    while w > 0:
        if tid < w:
            red[unsafe_offset=tid] = tf_add(red[unsafe_offset=tid], red[unsafe_offset=tid + w])
        barrier()
        w = w // 2
    if tid == 0:
        if b < m:
            y.unsafe_store(j + 1 + b, red[unsafe_offset=0])
        else:
            tv.unsafe_store(b - m, red[unsafe_offset=0])


def td_p_kernel(
    vp: F32Ptr, wp: F32Ptr, vv: F32Ptr, y: F32Ptr, tv: F32Ptr, tau: F32Ptr, pb: F32Ptr, part: F32Ptr,
    n_in: Int32, j_in: Int32, jj_in: Int32,
):
    """pb[i] = tau (y - V (W^T v) - W (V^T v))[i] for rows > j, part[b] = block
    b's sum of pb[i] v[i]. grid ceil((n - j - 1) / TD_TPB)."""
    var n = Int(n_in)
    var j = Int(j_in)
    var jj = Int(jj_in)
    var b = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var red = stack_allocation[TD_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sh = stack_allocation[2 * TD_NB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    if tid < 2 * jj:
        sh[unsafe_offset=tid] = tv.unsafe_load(tid)
    barrier()
    var i = j + 1 + b * TD_TPB + tid
    var s = Float32(0.0)
    if i < n:
        var u = y.unsafe_load(i)
        for p in range(jj):
            u = tf_fma(-vp.unsafe_load(i * TD_NB + p), sh[unsafe_offset=p], u)
            u = tf_fma(-wp.unsafe_load(i * TD_NB + p), sh[unsafe_offset=jj + p], u)
        var pv = tf_mul(tau.unsafe_load(j), u)
        pb.unsafe_store(i, pv)
        s = tf_mul(pv, vv.unsafe_load(i))
    red[unsafe_offset=tid] = s
    barrier()
    var w = TD_TPB // 2
    while w > 0:
        if tid < w:
            red[unsafe_offset=tid] = tf_add(red[unsafe_offset=tid], red[unsafe_offset=tid + w])
        barrier()
        w = w // 2
    if tid == 0:
        part.unsafe_store(b, red[unsafe_offset=0])


def td_w_kernel(
    wp: F32Ptr, vv: F32Ptr, pb: F32Ptr, part: F32Ptr, tau: F32Ptr, n_in: Int32, j_in: Int32, jj_in: Int32, np_in: Int32
):
    """W[i, jj] = pb[i] - tau/2 (p . v) v[i], rows > j; every block folds the
    np partial dots in the same order. grid ceil((n - j - 1) / TD_TPB)."""
    var n = Int(n_in)
    var j = Int(j_in)
    var jj = Int(jj_in)
    var np_ = Int(np_in)
    var b = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var red = stack_allocation[TD_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var s = Float32(0.0)
    var q = tid
    while q < np_:
        s = tf_add(s, part.unsafe_load(q))
        q += TD_TPB
    red[unsafe_offset=tid] = s
    barrier()
    var w = TD_TPB // 2
    while w > 0:
        if tid < w:
            red[unsafe_offset=tid] = tf_add(red[unsafe_offset=tid], red[unsafe_offset=tid + w])
        barrier()
        w = w // 2
    var alpha2 = tf_mul(tf_mul(Float32(-0.5), tau.unsafe_load(j)), red[unsafe_offset=0])
    var i = j + 1 + b * TD_TPB + tid
    if i < n:
        wp.unsafe_store(i * TD_NB + jj, tf_fma(alpha2, vv.unsafe_load(i), pb.unsafe_load(i)))


def td_syr2k_kernel(a: F32Ptr, vp: F32Ptr, wp: F32Ptr, n_in: Int32, kend_in: Int32, g_in: Int32):
    """A[kend :, kend :] -= V W^T + W V^T (the panel's TD_NB columns; unused
    columns are zero). One block of TD_TPB per 32 x 32 tile, 2 x 2 cells a
    thread; g x g tiles."""
    var n = Int(n_in)
    var kend = Int(kend_in)
    var g = Int(g_in)
    var b = Int(block_idx.x)
    var by = b // g
    var bx = b - by * g
    var r0 = kend + by * 32
    var c0 = kend + bx * 32
    var tid = Int(thread_idx.x)
    var ty = tid // 16
    var tx = tid - ty * 16
    var svr = stack_allocation[32 * TD_NBP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var swr = stack_allocation[32 * TD_NBP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var svc = stack_allocation[32 * TD_NBP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var swc = stack_allocation[32 * TD_NBP, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    comptime for s in range(32 * TD_NB // TD_TPB):
        var idx = tid + TD_TPB * s
        var rr = idx // TD_NB
        var q = idx - rr * TD_NB
        var ri = r0 + rr
        var ci = c0 + rr
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        var a4 = Float32(0.0)
        if ri < n:
            a1 = vp.unsafe_load(ri * TD_NB + q)
            a2 = wp.unsafe_load(ri * TD_NB + q)
        if ci < n:
            a3 = vp.unsafe_load(ci * TD_NB + q)
            a4 = wp.unsafe_load(ci * TD_NB + q)
        svr[unsafe_offset=rr * TD_NBP + q] = a1
        swr[unsafe_offset=rr * TD_NBP + q] = a2
        svc[unsafe_offset=rr * TD_NBP + q] = a3
        swc[unsafe_offset=rr * TD_NBP + q] = a4
    barrier()
    # TOMBSTONE: MOJOLEARN_EIGH_FAST_PANEL_DF (the compensated rank-2 tile update) deleted 2026-11-08 by 27c5e3aff3; code recoverable at 41ffcec665.
    # Restore: git apply experiments/removed/MOJOLEARN_EIGH_FAST_PANEL_DF.patch
    var acc = Array[Float32, 4](fill=Float32(0.0))
    comptime for q in range(TD_NB):
        comptime for ra in range(2):
            var vr = svr[unsafe_offset=(ty + 16 * ra) * TD_NBP + q]
            var wr = swr[unsafe_offset=(ty + 16 * ra) * TD_NBP + q]
            comptime for cb in range(2):
                acc[ra * 2 + cb] += vr * swc[unsafe_offset=(tx + 16 * cb) * TD_NBP + q] + wr * svc[unsafe_offset=(tx + 16 * cb) * TD_NBP + q]
    comptime for ra in range(2):
        comptime for cb in range(2):
            var ri = r0 + ty + 16 * ra
            var ci = c0 + tx + 16 * cb
            if ri < n and ci < n:
                a.unsafe_store(ri * n + ci, a.unsafe_load(ri * n + ci) - acc[ra * 2 + cb])


# ===========================================================================
# 2-3. Eigenvalues and eigenvectors of T (df64, one thread per eigenvalue)
# ===========================================================================



def td_bisect_kernel(dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr, wl: F32Ptr, n_in: Int32):
    """Thread k: the k-th smallest eigenvalue of the scaled T by Sturm-count
    bisection in df64 from the Gershgorin interval, to TD_EPS_DF relative
    width (or TD_BISECT_MAX halvings)."""
    var n = Int(n_in)
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= n:
        return
    td_bisect_item(dd, ee, info, wh, wl, n, k)


def td_gap_kernel(wh: F32Ptr, wl: F32Ptr, info: F32Ptr, w_out: F32Ptr, n_in: Int32):
    """w_out[k] = lambda_k unscaled (float32); info[2] = 1 when a neighbor
    gap is below TD_GAP_MIN_REL max |lambda| (or not ascending / finite)."""
    var n = Int(n_in)
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= n:
        return
    td_gap_item(wh, wl, info, w_out, n, k)


def td_vec_kernel(
    dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr, wl: F32Ptr,
    dph: F32Ptr, dpl: F32Ptr, dmh: F32Ptr, dml: F32Ptr, z: F32Ptr, n_in: Int32,
):
    """Thread k: T's unit eigenvector for lambda_k into column k of z
    (z[i n + k]) by the twisted factorization in df64. dp* / dm* (n x n,
    [i n + k]) hold D+ and D-. A nonfinite norm sets info[2]."""
    var n = Int(n_in)
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= n:
        return
    td_vec_item(dd, ee, info, wh, wl, dph, dpl, dmh, dml, z, n, k, k, n)


# ===========================================================================
# 4. Back-transform V = Q Z, panels last to first, compact WY
# ===========================================================================



def td_gram_kernel(a: F32Ptr, gm: F32Ptr, n_in: Int32):
    """gm[qa TD_NB + qb] = Y[:, qa] . Y[:, qb]; one block of TD_TPB per pair,
    TD_NB x TD_NB blocks per panel; every panel runs in grid y."""
    var n = Int(n_in)
    var panel = Int(block_idx.y)
    var k = panel * TD_NB
    var cnt = min(TD_NB, n - 1 - k)
    var b = Int(block_idx.x)
    var qa = b // TD_NB
    var qb = b - qa * TD_NB
    var tid = Int(thread_idx.x)
    var red = stack_allocation[TD_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var s = Float32(0.0)
    if qa < cnt and qb < cnt:
        var i = k + 1 + tid
        while i < n:
            s = tf_fma(_td_y(a, n, k, cnt, i, qa), _td_y(a, n, k, cnt, i, qb), s)
            i += TD_TPB
    red[unsafe_offset=tid] = s
    barrier()
    var w = TD_TPB // 2
    while w > 0:
        if tid < w:
            red[unsafe_offset=tid] = tf_add(red[unsafe_offset=tid], red[unsafe_offset=tid + w])
        barrier()
        w = w // 2
    if tid == 0:
        gm.unsafe_store(panel * TD_NB * TD_NB + b, red[unsafe_offset=0])


def td_tfac_kernel(gm: F32Ptr, tau: F32Ptr, tf: F32Ptr, n_in: Int32):
    """LAPACK larft (forward, columnwise): T upper triangular, T[i, i] =
    tau_i, T[r, i] = -tau_i sum_{s=r}^{i-1} T[r, s] G[s, i]. Thread r owns
    row r (no exchange). One block per panel, all panels in parallel."""
    td_tfac_item(gm, tau, tf, Int(n_in), Int(block_idx.x), Int(thread_idx.x))


def td_bt_s_kernel(
    a: F32Ptr, z: F32Ptr, sp: F32Ptr, n_in: Int32, k_in: Int32, cnt_in: Int32, chunk_in: Int32
):
    """sp[(sy TD_NB + q) n + c] = sum over split sy's rows of Y[i, q] Z[i, c].
    grid (ceil(n / TD_TPB), TD_KSPLIT), thread = column c."""
    var n = Int(n_in)
    var k = Int(k_in)
    var cnt = Int(cnt_in)
    var chunk = Int(chunk_in)
    var tid = Int(thread_idx.x)
    var c = Int(block_idx.x) * TD_TPB + tid
    var sy = Int(block_idx.y)
    var ib = k + 1 + sy * chunk
    var ie = min(n, ib + chunk)
    var sy_t = stack_allocation[8 * TD_NB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var acc = Array[Float32, TD_NB](fill=Float32(0.0))
    var i0 = ib
    while i0 < ie:
        var rr = tid // TD_NB
        var q = tid - rr * TD_NB
        var iy = i0 + rr
        var val = Float32(0.0)
        if iy < ie:
            val = _td_y(a, n, k, cnt, iy, q)
        sy_t[unsafe_offset=tid] = val
        barrier()
        if c < n:
            comptime for r in range(8):
                if i0 + r < ie:
                    var zv = z.unsafe_load((i0 + r) * n + c)
                    comptime for qq in range(TD_NB):
                        acc[qq] = identical_mul_add(sy_t[unsafe_offset=r * TD_NB + qq], zv, acc[qq])
        barrier()
        i0 += 8
    if c < n:
        comptime for qq in range(TD_NB):
            sp.unsafe_store((sy * TD_NB + qq) * n + c, acc[qq])


def td_bt_t_kernel(sp: F32Ptr, tf: F32Ptr, s2: F32Ptr, n_in: Int32):
    """s2[a n + c] = sum_{b >= a} T[a, b] sum_sy sp[(sy TD_NB + b) n + c]."""
    var n = Int(n_in)
    var tid = Int(thread_idx.x)
    var c = Int(block_idx.x) * TD_TPB + tid
    var tsh = stack_allocation[TD_NB * TD_NB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    comptime for s in range(TD_NB * TD_NB // TD_TPB):
        tsh[unsafe_offset=tid + TD_TPB * s] = tf.unsafe_load(tid + TD_TPB * s)
    barrier()
    if c < n:
        var sv = Array[Float32, TD_NB](fill=Float32(0.0))
        for sy in range(TD_KSPLIT):
            comptime for q in range(TD_NB):
                sv[q] += sp.unsafe_load((sy * TD_NB + q) * n + c)
        comptime for ra in range(TD_NB):
            var acc = Float32(0.0)
            comptime for q in range(ra, TD_NB):
                acc = identical_mul_add(tsh[unsafe_offset=ra * TD_NB + q], sv[q], acc)
            s2.unsafe_store(ra * n + c, acc)


def td_bt_z_kernel(a: F32Ptr, z: F32Ptr, s2: F32Ptr, n_in: Int32, k_in: Int32, cnt_in: Int32):
    """Z[i, c] -= sum_q Y[i, q] s2[q, c] for 16 rows i >= k + 1 a block row;
    grid (ceil(n / TD_TPB), ceil((n - k - 1) / 16))."""
    var n = Int(n_in)
    var k = Int(k_in)
    var cnt = Int(cnt_in)
    var tid = Int(thread_idx.x)
    var c = Int(block_idx.x) * TD_TPB + tid
    var i0 = k + 1 + Int(block_idx.y) * 16
    var sy_t = stack_allocation[16 * TD_NB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    comptime for s in range(16 * TD_NB // TD_TPB):
        var idx = tid + TD_TPB * s
        var rr = idx // TD_NB
        var q = idx - rr * TD_NB
        sy_t[unsafe_offset=idx] = _td_y(a, n, k, cnt, i0 + rr, q)
    barrier()
    if c < n:
        var sv = Array[Float32, TD_NB](fill=Float32(0.0))
        comptime for q in range(TD_NB):
            sv[q] = s2.unsafe_load(q * n + c)
        comptime for r in range(16):
            var i = i0 + r
            if i < n:
                var acc = Float32(0.0)
                comptime for q in range(TD_NB):
                    acc = identical_mul_add(sy_t[unsafe_offset=r * TD_NB + q], sv[q], acc)
                z.unsafe_store(i * n + c, z.unsafe_load(i * n + c) - acc)


def td_pack_y_kernel(a: F32Ptr, y: F32Ptr, n_in: Int32, k_in: Int32, cnt_in: Int32, rows_in: Int32):
    """EIGH_TD_IDN: panel k's reflector block Y (rows k + 1 .. n - 1, TD_NB
    columns, `_td_y`'s unit diagonal and zeros) packed contiguous, y[i TD_NB
    + q]. A copy: no rounding."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var rows = Int(rows_in)
    if t >= rows * TD_NB:
        return
    var i = t // TD_NB
    var q = t - i * TD_NB
    var k = Int(k_in)
    y.unsafe_store(t, _td_y(a, Int(n_in), k, Int(cnt_in), k + 1 + i, q))


def _td_idn_workspace(n: Int) -> Tuple[Int, Int]:
    """EIGH_TD_IDN: (floats of the block-update scratch, floats of the plain
    GEMM scratch) over every panel of an n x n solve: the rank-2k update
    `blk_gemm_sub(mm, mm, 2 TD_NB)`, the back-transform's
    `blk_gemm_sub(mrows, n, TD_NB)`, and the two plain products
    (TD_NB x n at k = mrows and at k = TD_NB), each sized by its own
    helper. Never below 1."""
    var blk = 1
    var gw = identical_gemm_workspace_max_floats(TD_NB, n, TD_NB)
    var k = 0
    while k < n - 1:
        var cnt = min(TD_NB, n - 1 - k)
        var mm = n - k - cnt
        if mm > 0:
            blk = max(blk, blk_workspace_floats(mm, mm, 2 * TD_NB))
        var mrows = n - k - 1
        blk = max(blk, blk_workspace_floats(mrows, n, TD_NB))
        gw = max(gw, identical_gemm_workspace_max_floats(TD_NB, n, mrows))
        k += cnt
    return (blk, max(1, gw))


# ===========================================================================
# The host side
# ===========================================================================


def _td_grid(count: Int, tpb: Int) -> Int:
    return (count + tpb - 1) // tpb if count > 0 else 1


@always_inline
def td_pad(words: Int) -> Int:
    """A scratch part's words rounded up to 64 (256 bytes): the parts of one
    scratch buffer start where a buffer of their own would."""
    return (words + 63) // 64 * 64


@always_inline
def _td_npan(n: Int) -> Int:
    """The back-transform's panels (n - 1 reflectors, TD_NB a panel)."""
    return (n - 1 + TD_NB - 1) // TD_NB


struct EighTdScratch(Movable):
    """`eigh_td_enqueue`'s scratch for an n x n solve, one buffer, the n x n
    work copy a caller may consume at `work`. The CALLER's: its launches read
    it until the caller's own wait. Solves queued one after another may share
    one (they run in queue order)."""

    var words: DeviceBuffer[DType.float32]
    var ws_blk: Int
    var ws_gemm: Int
    var work: Int

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        # EIGH_TD_IDN: the block-update scratch and the plain GEMM scratch
        # (one float each on the FAST route, never read)
        var blk = 1
        var gemm = 1
        comptime if EIGH_TD_IDN:
            var sized = _td_idn_workspace(n)
            blk = sized[0]
            gemm = sized[1]
        var pk = td_pad(n * 2 * TD_NB if EIGH_TD_IDN else 1)
        var yb = td_pad(n * TD_NB if EIGH_TD_IDN else 1)
        var at = (
            2 * td_pad(n * TD_NB) + 9 * td_pad(n) + td_pad(2 * TD_NB) + 2 * td_pad(_td_grid(n, TD_TPB)) + 2 * pk
            + td_pad(blk) + td_pad(gemm) + td_pad(4 * n * n)
            + td_pad(1 if EIGH_TD_IDN else TD_KSPLIT * TD_NB * n) + td_pad(TD_NB * n) + 2 * yb
            + 2 * td_pad(_td_npan(n) * TD_NB * TD_NB)
        )
        self.ws_blk = blk
        self.ws_gemm = gemm
        self.work = at
        self.words = ctx.enqueue_create_buffer[DType.float32](at + n * n)

    @always_inline
    def part(self, mut at: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
        """The next `words` words as a view (it frees nothing)."""
        var start = at
        at += td_pad(words)
        return self.words.create_sub_buffer[DType.float32](start, words)


@always_inline
def _td_fp(buf: DeviceBuffer[DType.float32]) -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(buf.unsafe_ptr()))


def td_solve_enqueue(
    ctx: DeviceContext, dd: F32Ptr, ee: F32Ptr, info: F32Ptr, wh: F32Ptr, wl: F32Ptr, w: F32Ptr, z: F32Ptr,
    n: Int, scratch: F32Ptr,
) raises:
    """Stages 2 and 3 on a tridiagonal T (diagonal dd, off-diagonal ee):
    `td_bisect_kernel`, `td_gap_kernel`, `td_vec_kernel`, enqueued only. On
    return (in stream order) w holds the eigenvalues ascending, z (n x n)
    the unit vectors in columns (not sign flipped), info[2] != 0 a refusal;
    `info` (4 floats) must be zeroed and wh, wl hold n floats. Shared by
    `eigh_td_enqueue` and the executor op x_decomp/eigh_ops.mojo
    `eigh_op_tridiag`; `scratch` is the twisted factorization's D+ / D-
    (4 n^2 floats), the caller's until its own wait."""
    var g = _td_grid(n, TD_EIG_TPB)
    ctx.enqueue_function[td_bisect_kernel](dd, ee, info, wh, wl, Int32(n), grid_dim=g, block_dim=TD_EIG_TPB)
    ctx.enqueue_function[td_gap_kernel](wh, wl, info, w, Int32(n), grid_dim=g, block_dim=TD_EIG_TPB)
    var nn = n * n
    ctx.enqueue_function[td_vec_kernel](
        dd, ee, info, wh, wl, scratch, scratch.unsafe_offset(nn), scratch.unsafe_offset(2 * nn), scratch.unsafe_offset(3 * nn), z, Int32(n),
        grid_dim=g, block_dim=TD_EIG_TPB,
    )


def eigh_td_enqueue(
    ctx: DeviceContext,
    mut da: DeviceBuffer[DType.float32],
    n: Int,
    mut dz: DeviceBuffer[DType.float32],
    mut dw: DeviceBuffer[DType.float32],
    mut dinfo: DeviceBuffer[DType.float32],
    mut scratch: EighTdScratch,
) raises:
    """The four stages on the symmetric n x n matrix in `da` (overwritten:
    reflectors below the diagonal), ENQUEUED: nothing is read back. In
    stream order dw (n) holds the eigenvalues ascending and dz (n x n) the
    unit eigenvectors in COLUMNS (not yet sign flipped), unless dinfo[2]
    != 0: refused (see the module note), dz / dw undefined, and the caller
    reads dinfo[2] at its own wait and takes its fallback
    (x_decomp/device.mojo `DevExec._eigh_td_try_dev`). `dinfo` holds 4 floats (zeroed here). n >= 2.

    Lane n9-decomp-eigh-families (2026-11-09): this was `eigh_td_on`,
    which read dinfo home after stage 3 and returned the refusal as a Bool
    (one drain per solve); the back-transform now runs whatever the
    refusal word says (its O(n^3) is wasted only on a refusal) so the
    choice is the device's. The TD_SYNC_PANELS waits stay: they read
    nothing and only bound a command buffer's length. Lane w697d: every
    temporary is a view of the caller's `scratch`, which the caller names
    past its own wait (they were buffers of this function, released with
    its launches still queued); the views carve it in the order
    `EighTdScratch` counts."""
    var nref = n - 1
    var at = 0
    var dV = scratch.part(at, n * TD_NB)
    var dW = scratch.part(at, n * TD_NB)
    var dvv = scratch.part(at, n)
    var dy = scratch.part(at, n)
    var dtv = scratch.part(at, 2 * TD_NB)
    var dtau = scratch.part(at, n)
    var ddd = scratch.part(at, n)
    var dee = scratch.part(at, n)
    enqueue_fill(ctx, dee, Float32(0.0))
    var dx = scratch.part(at, n)
    var dpb = scratch.part(at, n)
    var dpart = scratch.part(at, _td_grid(n, TD_TPB))
    var dpart2 = scratch.part(at, _td_grid(n, TD_TPB))
    # EIGH_TD_IDN: the packed [V | W] / [W | V] operands (n x 2 TD_NB each),
    # the block-update scratch and the plain GEMM scratch (one float each
    # on the FAST route, never read)
    var dP1 = scratch.part(at, n * 2 * TD_NB if EIGH_TD_IDN else 1)
    var dP2 = scratch.part(at, n * 2 * TD_NB if EIGH_TD_IDN else 1)
    var dws = scratch.part(at, scratch.ws_blk)
    var dgw = scratch.part(at, scratch.ws_gemm)
    var ap = F32Ptr(unsafe_from_address=Int(da.unsafe_ptr()))
    # the GUARD=False block updates never read `info`; any Int32-typed pointer
    var no_info = I32Ptr(unsafe_from_address=Int(da.unsafe_ptr()))
    # 1. tridiagonalize
    var k = 0
    var panel = 0
    while k < nref:
        var cnt = min(TD_NB, nref - k)
        enqueue_fill(ctx, dV, Float32(0.0))
        enqueue_fill(ctx, dW, Float32(0.0))
        for jj in range(cnt):
            var j = k + jj
            var m = n - j - 1
            var nbm = _td_grid(m, TD_TPB)
            ctx.enqueue_function[td_col_kernel](
                da.unsafe_ptr(), dV.unsafe_ptr(), dW.unsafe_ptr(), dx.unsafe_ptr(), dpart.unsafe_ptr(), ddd.unsafe_ptr(),
                Int32(n), Int32(j), Int32(jj),
                grid_dim=nbm, block_dim=TD_TPB,
            )
            ctx.enqueue_function[td_gemv_kernel](
                da.unsafe_ptr(), dx.unsafe_ptr(), dpart.unsafe_ptr(), dV.unsafe_ptr(), dW.unsafe_ptr(), dvv.unsafe_ptr(),
                dtau.unsafe_ptr(), dee.unsafe_ptr(), dy.unsafe_ptr(), dtv.unsafe_ptr(),
                Int32(n), Int32(j), Int32(jj), Int32(nbm),
                grid_dim=m + 2 * jj + nbm, block_dim=TD_TPB,
            )
            ctx.enqueue_function[td_p_kernel](
                dV.unsafe_ptr(), dW.unsafe_ptr(), dvv.unsafe_ptr(), dy.unsafe_ptr(), dtv.unsafe_ptr(), dtau.unsafe_ptr(),
                dpb.unsafe_ptr(), dpart2.unsafe_ptr(), Int32(n), Int32(j), Int32(jj),
                grid_dim=nbm, block_dim=TD_TPB,
            )
            ctx.enqueue_function[td_w_kernel](
                dW.unsafe_ptr(), dvv.unsafe_ptr(), dpb.unsafe_ptr(), dpart2.unsafe_ptr(), dtau.unsafe_ptr(),
                Int32(n), Int32(j), Int32(jj), Int32(nbm),
                grid_dim=nbm, block_dim=TD_TPB,
            )
        var kend = k + cnt
        var mm = n - kend
        if mm > 0:
            comptime if EIGH_TD_IDN:
                # A[kend:, kend:] -= [V | W] [W | V]^T: the trailing rows of V
                # and W side by side (unused panel columns are zero), ONE
                # identical GEMM at k = 2 TD_NB (one leaf: V W^T's 32 terms,
                # then W V^T's), one subtraction (gemm/block_update.mojo)
                var vp = F32Ptr(unsafe_from_address=Int(dV.unsafe_ptr()))
                var wp = F32Ptr(unsafe_from_address=Int(dW.unsafe_ptr()))
                var p1 = F32Ptr(unsafe_from_address=Int(dP1.unsafe_ptr()))
                var p2 = F32Ptr(unsafe_from_address=Int(dP2.unsafe_ptr()))
                var pcells = mm * TD_NB
                var pgrid = (pcells + BLK_TPB - 1) // BLK_TPB
                ctx.enqueue_function[blk_pack_kernel](
                    p1, vp, Int32(2 * TD_NB), Int32(0), Int32(TD_NB), Int32(kend), Int32(0),
                    Int32(mm), Int32(TD_NB), vp, Int32(0), grid_dim=pgrid, block_dim=BLK_TPB,
                )
                ctx.enqueue_function[blk_pack_kernel](
                    p1, wp, Int32(2 * TD_NB), Int32(TD_NB), Int32(TD_NB), Int32(kend), Int32(0),
                    Int32(mm), Int32(TD_NB), wp, Int32(0), grid_dim=pgrid, block_dim=BLK_TPB,
                )
                ctx.enqueue_function[blk_pack_kernel](
                    p2, wp, Int32(2 * TD_NB), Int32(0), Int32(TD_NB), Int32(kend), Int32(0),
                    Int32(mm), Int32(TD_NB), wp, Int32(0), grid_dim=pgrid, block_dim=BLK_TPB,
                )
                ctx.enqueue_function[blk_pack_kernel](
                    p2, vp, Int32(2 * TD_NB), Int32(TD_NB), Int32(TD_NB), Int32(kend), Int32(0),
                    Int32(mm), Int32(TD_NB), vp, Int32(0), grid_dim=pgrid, block_dim=BLK_TPB,
                )
                blk_gemm_sub[False](
                    ctx, ap, n, kend, kend,
                    p1, 2 * TD_NB, 0, 0,
                    p2, 2 * TD_NB, 0, 0,
                    mm, mm, 2 * TD_NB, OP_NT, False, dws, no_info, ap, False,
                )
            else:
                var g = (mm + 31) // 32
                ctx.enqueue_function[td_syr2k_kernel](
                    da.unsafe_ptr(), dV.unsafe_ptr(), dW.unsafe_ptr(), Int32(n), Int32(kend), Int32(g),
                    grid_dim=g * g, block_dim=TD_TPB,
                )
        k = kend
        panel += 1
        if panel % TD_SYNC_PANELS == 0:
            ctx.synchronize()
    # 2. eigenvalues
    enqueue_fill(ctx, dinfo, Float32(0.0))
    var dwh = scratch.part(at, n)
    var dwl = scratch.part(at, n)
    var dpm = scratch.part(at, 4 * n * n)
    # 3. eigenvectors of T (lane n7-device-linalg-ops: stages 2 and 3 are
    # the executor's tridiagonal op's launches, `td_solve_enqueue`; the
    # drain between them read nothing and is gone)
    td_solve_enqueue(ctx, _td_fp(ddd), _td_fp(dee), _td_fp(dinfo), _td_fp(dwh), _td_fp(dwl), _td_fp(dw), _td_fp(dz),
                     n, _td_fp(dpm))
    # 4. V = Q Z
    var dS = scratch.part(at, 1 if EIGH_TD_IDN else TD_KSPLIT * TD_NB * n)
    var dS2 = scratch.part(at, TD_NB * n)
    # EIGH_TD_IDN: the packed Y (n x TD_NB) and S = Y^T Z (TD_NB x n)
    var dY = scratch.part(at, n * TD_NB if EIGH_TD_IDN else 1)
    var dS32 = scratch.part(at, TD_NB * n if EIGH_TD_IDN else 1)
    var npan = _td_npan(n)
    var dG = scratch.part(at, npan * TD_NB * TD_NB)
    var dT = scratch.part(at, npan * TD_NB * TD_NB)
    # Reflectors and tau are immutable after tridiagonalization. Prepare all
    # panel factors together, preserving every row's arithmetic order.
    ctx.enqueue_function[td_gram_kernel](
        da.unsafe_ptr(), dG.unsafe_ptr(), Int32(n),
        grid_dim=(TD_NB * TD_NB, npan, 1), block_dim=TD_TPB,
    )
    ctx.enqueue_function[td_tfac_kernel](
        dG.unsafe_ptr(), dtau.unsafe_ptr(), dT.unsafe_ptr(), Int32(n),
        grid_dim=npan, block_dim=TD_NB,
    )
    var gx = _td_grid(n, TD_TPB)
    var p = npan - 1
    var done = 0
    while p >= 0:
        var kp = p * TD_NB
        var cnt = min(TD_NB, nref - kp)
        var mrows = n - kp - 1
        comptime if EIGH_TD_IDN:
            # Z[kp + 1:, :] -= Y (T_p (Y^T Z[kp + 1:, :])) as three identical
            # GEMMs: S = Y^T Z (OP_TN, k = mrows, the contract's fold tree),
            # S2 = T_p S (k = TD_NB), and the block update at k = TD_NB
            var ycells = mrows * TD_NB
            ctx.enqueue_function[td_pack_y_kernel](
                da.unsafe_ptr(), dY.unsafe_ptr(), Int32(n), Int32(kp), Int32(cnt), Int32(mrows),
                grid_dim=(ycells + BLK_TPB - 1) // BLK_TPB, block_dim=BLK_TPB,
            )
            var zrows = dz.create_sub_buffer[DType.float32]((kp + 1) * n, mrows * n)
            identical_gemm_into(ctx, dS32, dY, zrows, dgw, TD_NB, n, mrows, OP_TN)
            var tp = dT.create_sub_buffer[DType.float32](p * TD_NB * TD_NB, TD_NB * TD_NB)
            identical_gemm_into(ctx, dS2, tp, dS32, dgw, TD_NB, n, TD_NB, OP_NN)
            var zp = F32Ptr(unsafe_from_address=Int(dz.unsafe_ptr()))
            var yp = F32Ptr(unsafe_from_address=Int(dY.unsafe_ptr()))
            var s2p = F32Ptr(unsafe_from_address=Int(dS2.unsafe_ptr()))
            blk_gemm_sub[False](
                ctx, zp, n, kp + 1, 0,
                yp, TD_NB, 0, 0,
                s2p, n, 0, 0,
                mrows, n, TD_NB, OP_NN, False, dws, no_info, zp, False,
            )
            _ = zrows^
            _ = tp^
        else:
            var chunk = (mrows + TD_KSPLIT - 1) // TD_KSPLIT
            ctx.enqueue_function[td_bt_s_kernel](
                da.unsafe_ptr(), dz.unsafe_ptr(), dS.unsafe_ptr(), Int32(n), Int32(kp), Int32(cnt), Int32(chunk),
                grid_dim=(gx, TD_KSPLIT, 1), block_dim=(TD_TPB, 1, 1),
            )
            ctx.enqueue_function[td_bt_t_kernel](
                dS.unsafe_ptr(), dT.unsafe_ptr().unsafe_offset(p * TD_NB * TD_NB), dS2.unsafe_ptr(), Int32(n), grid_dim=gx, block_dim=TD_TPB
            )
            ctx.enqueue_function[td_bt_z_kernel](
                da.unsafe_ptr(), dz.unsafe_ptr(), dS2.unsafe_ptr(), Int32(n), Int32(kp), Int32(cnt),
                grid_dim=(gx, _td_grid(mrows, 16), 1), block_dim=(TD_TPB, 1, 1),
            )
        done += 1
        if done % TD_SYNC_PANELS == 0:
            ctx.synchronize()
        p -= 1
    # no closing drain: the views above free nothing, `scratch` is the caller's
