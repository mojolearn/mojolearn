# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HostExec: the decomp lane's cells in host loops, one index at a time, in
the order the device assigns them to threads. No GPU import: this file is
compiled into the CPU host binding.

CPU speed (lane decomp-cpu, 2026-09-28): every loop over independent
outputs (an element, a row, a fold block, a slice, a source node) is a
task of `xd_parallel`, cut by a function of the SHAPE only, and each task
writes outputs no other task writes; the O(n^3) cells (gemm, sqdist), the
QR slices and the shortest-path rows have the host spellings of
x_decomp/host_simd.mojo and host_qr.mojo (same words).
So the bits are the same at every thread count."""
from x_decomp.classical_cells import contrast_pair, centered_gram_cell
from x_decomp.eigh_ops_host import eigh_op_dense_host, eigh_op_sym_host
from x_decomp.rr import RR_EIGH_SWEEPS
from x_decomp.eigh_scale import host_es_scale_ptr, host_es_unscale_ptr
from x_decomp.rr_svd import host_rr_svd
from std.memory import bitcast
from std.builtin.sort import sort
from x_decomp.lle_local import (
    hessian_cell,
    hessian_comp_cell,
    hessian_ncy,
    hessian_q_cell,
    lle_apply_cell,
    lle_gram_cell,
    lle_mean_cell,
    ltsa_cell,
    mlle_eta,
    mlle_key,
    mlle_rows_cell,
    mlle_unkey,
    mlle_weights_cell,
)

from x_decomp.linalg_public import host_eigh, host_qr_r
from checks.numerics import ftz
from core.width_words import uabs, ueq, uflush, ugt, unum
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count
from core.host_predict_threads import host_predict_task_count_work  # xd_parallel's grain floor (lane nf-rest)
# lane w530-t13: linalg.norm's reduction (XD_NORM), the cells and the GEMM profile's leaf
from x_decomp.norm_cell import (
    NORM_SUMSQ, NORM_SUMABS, NORM_MAXABS, NORM_MINABS, NORM_NONZERO, NORM_POWP,
    norm_scaled, norm_scale_exp, norm_pow2, norm_leaf, norm_tree, norm_finish,
)
from x_decomp.cells import (
    sym_from_triangle_cell,
    div0,
    lu_perm_src,
    lu_take,
    lu_result_word,
    lu_finish_host,
    lu_aux_clamp,
    lu_aux_join,
    lu_aux_val,
    trs_tri_cols,
    trisolve_serial,
    knn_select_row,
    F32Ptr,
    absmax_sign_cell,
    FOLD_BLOCK,
    colsum_part_cell,
    rowsum_part_cell,
    fold_cell,
    X_DECOMP_SVD_SWEEPS,
    X_DECOMP_SVD_TOL,
    X_DECOMP_SVD_TOL_64,
    QrWords,
    I32Ptr,
    cd_row,
    chol_serial,
    barycenter_row,
    gamma_cell,
    lasso_row,
    omp_row,
    lars_row,
    LARS_ROW_EXTRA,
    orth_diag_cell,
    orth_rank_guard,
    trsm_row,
    rand_cell,
    xd_distance_cell,
    XD_DIST_SQEUCLIDEAN, XD_DIST_MANHATTAN, XD_DIST_CHEBYSHEV, XD_DIST_MINKOWSKI, XD_DIST_COSINE,
)
from x_decomp.als_cells import ALS_STORED, als_cg_row, als_row
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize
from x_decomp.exec_trait import Exec
from x_decomp.pivot_order import pivot_order_host
# TOMBSTONE: MOJOLEARN_IDN_LU_DELAYED_UPDATE (loser: noise, lu-factor NV 1.02x / AMD 1.01x, bits changed) deleted 2026-10-11 by aaf94d8a9; code recoverable at aaf94d8a9^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_DELAYED_UPDATE.patch
# TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch
from gemm.contract import CONTRACT_K_LEAF_MIN, contract_leaf_size, leaf_begin, leaf_count, leaf_end
from x_decomp.tsqr_host import ts_apply_host, ts_apply_host_owned, ts_factor_host, ts_factor_host_owned, ts_release_host, _TsHost
from x_decomp.tsqr_core import RSVD_IDN_TSQR_ORTHO, orth_tsqr_shape_ok
from x_decomp.center_host import center_on_cpu, col_sums_on_cpu
from x_decomp.qr_sliced_host import qs_geqrf_host, qs_orgqr_host
from x_decomp.host_qr import fast_qr_finish, qr_slice, qr_slices
from x_decomp.host_ew import ew_range
from x_decomp.host_lda import lda_doc_row_host, lda_pack_t
from x_decomp.graph_cells import sp_row, arc_count_row, arc_fill_row  # lane w530-t7: the one shortest-path body
from x_decomp.host_simd import (
    gemm_fold_rows,
    gemm_prepare,
    gemm_rowdot,
    rowdot_task,
    rowdot_task_count,
    gemm_swapped,
    gemm_task,
    gemm_task_count,
    sqdist_prepare,
    sqdist_task,
    sqdist_task_count,
    colsum_rows,
    rowsum_rows,
    lu_rows,
)

#: columns of B per host task of the right-looking lu_solve (a schedule cut)
comptime LU_RL_COLS = 16


def lu_solve_rl[W: DType](lu: QrWords[W], piv: I32Ptr, b: QrWords[W], n: Int, nrhs: Int, trans: Int):
    """lu_solve in the right-looking order (DEVIATION 5308), the device's
    chains: B gathered by the swaps' row order (`lu_perm_src`), then
    `trs_tri_cols` on slices of LU_RL_COLS columns over host tasks (each
    column's chains are its own); 'T' solves first and scatters the rows
    back through the same order."""
    if n <= 0 or nrhs <= 0:
        return
    var src = List[Int](length=n, fill=0)
    for i in range(n):
        src[i] = lu_perm_src(piv, i)
    var tmp = List[Scalar[W]](unsafe_uninit_length=n * nrhs)
    var tp = QrWords[W](unsafe_from_address=Int(tmp.unsafe_ptr()))
    for i in range(n):
        var r = src[i] if trans == 0 else i
        for c in range(nrhs):
            tp.unsafe_store(i * nrhs + c, b.unsafe_load(r * nrhs + c))
    var t0 = 0 if trans == 0 else 2
    var slices = (nrhs + LU_RL_COLS - 1) // LU_RL_COLS
    var tasks = host_row_tasks(slices, n * n * LU_RL_COLS)
    var per = (slices + tasks - 1) // tasks

    def run(t: Int) {imm lu, imm tp, imm n, imm nrhs, imm t0, imm per}:
        var c0 = t * per * LU_RL_COLS
        var c1 = min(nrhs, c0 + per * LU_RL_COLS)
        if c1 > c0:
            trs_tri_cols(lu, tp, n, nrhs, t0, c0, c1)
            trs_tri_cols(lu, tp, n, nrhs, t0 + 1, c0, c1)

    var used = (slices + per - 1) // per
    if used <= 1:
        run(0)
    else:
        host_parallelize(run, used)
    for i in range(n):
        var r = i if trans == 0 else src[i]
        for c in range(nrhs):
            b.unsafe_store(r * nrhs + c, lu_result_word(tp.unsafe_load(i * nrhs + c)))
    _ = tmp^
    _ = src^


#: elements per elementwise task, rows per row-fold task: shape-only cuts
comptime EW_CHUNK = 32768
comptime ROW_CHUNK = 1024
comptime LU_ROWS = 32


def xd_parallel[FuncType: def(Int) -> None](ref func: FuncType, n: Int, work: Int = 0):
    """THE ONE THREAD SPLIT of the decomp host column: tasks 0..n-1, each
    writing only its own outputs, run in `host_predict_task_count_work(n, work)`
    contiguous groups (MOJOLEARN_CPU_THREADS is the ceiling; 1 is serial)
    on the host pool (core/host_parallel.mojo). Which thread runs a task
    never changes what it computes."""
    # `work` (the whole call's scalar operations, 0 unknown) applies the grain floor (`host_predict_task_count_work`):
    # the floor is HOST_MIN_TASK_WORK (core/host_predict_threads.mojo), the measured pool-dispatch cost every host
    # split uses, so it is a cost rule over every shape (any n and k whose n * k * (k + 1) clears 2^20 operations
    # splits, any that does not runs on the calling thread), never a size picked for one case. Found when NMF's
    # coordinate-descent sweep dispatched each row of a 40-row W to the pool twice per iteration (test_nmf_threads
    # 1520 s on a loaded box, cpc1-0083). The split stays row-independent: the task count moves no bit.
    var groups = host_predict_task_count_work(n, work)
    var chunk = host_predict_chunk(n, groups)

    def group(g: Int) {imm func, imm n, imm chunk}:
        for i in range(g * chunk, min(n, (g + 1) * chunk)):
            func(i)

    # lane/neural-pass79 (2026-10-01): the groups now run on the host pool
    # (core/host_parallel.mojo, in the caller's floating-point environment);
    # until this lane they ran one after another on the calling thread, so
    # every decomp host op was single threaded. Every task body writes only
    # its own outputs and per-task scratch (rows, blocks, slices; audited),
    # so the bits are the serial loop's.
    # TOMBSTONE: MOJOLEARN_XDECOMP_HOST_SERIAL (opt-in arm: the serial group loop, no A/B recorded) deleted 2026-11-15 by lane/expdel2-17-decomposition; code recoverable at 395d3136ad.
    # Restore: git apply experiments/removed/MOJOLEARN_XDECOMP_HOST_SERIAL.patch; record in docs/TOMBSTONES.md.
    if groups <= 1:
        group(0)
        return
    host_parallelize(group, groups)


# TOMBSTONE: MOJOLEARN_IDN_LU_DELAYED_UPDATE (loser: noise, lu-factor NV 1.02x / AMD 1.01x, bits changed) deleted 2026-10-11 by aaf94d8a9; code recoverable at aaf94d8a9^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_DELAYED_UPDATE.patch (lu_delayed_host, the host column).


# ---- linalg.norm's reduction on the host column (lane w530-t13; x_decomp/norm_cell.mojo has the contract)


def _norm_pass_host[kind: Int](
    x: F32Ptr, mx: F32Ptr, dst: F32Ptr, outer: Int, length: Int, inner: Int, p: Float32
) raises:
    """One reduction pass: every (leaf, output) partial as its own task, then every output's balanced tree and
    finish as its own task (the device's two kernels, item for item). `mx` holds each output's largest |x| for a
    scaled kind (unread otherwise)."""
    var count = outer * inner
    var leaf = contract_leaf_size(length)
    var nparts = 0 if length <= 0 else (length + leaf - 1) // leaf
    var part = List[Float32](length=max(nparts * count, 1), fill=Float32(0))
    var pp = F32Ptr(unsafe_from_address=Int(part.unsafe_ptr()))
    var scaled = norm_scaled[kind](p)

    def leaves(t: Int) {imm x, imm mx, imm pp, imm length, imm inner, imm count, imm leaf, imm p, imm scaled}:
        var j = t // count
        var u = t - j * count
        var o = u // inner
        var i = u - o * inner
        var scale = Float32(1)
        if scaled:
            scale = norm_pow2(-norm_scale_exp(mx.unsafe_load(u)))
        var k0 = j * leaf
        var k1 = min(length, k0 + leaf)
        pp.unsafe_store(j * count + u, norm_leaf[kind](x, o * length * inner + i, inner, k0, k1, scale, p))

    if nparts > 0:
        xd_parallel(leaves, nparts * count, length * count)

    def outs(u: Int) {imm mx, imm pp, imm dst, imm count, imm nparts, imm p, imm scaled}:
        var e = 0
        if scaled:
            e = norm_scale_exp(mx.unsafe_load(u))
        dst.unsafe_store(u, norm_finish[kind](norm_tree[kind](pp, u, nparts, count), e, p))

    xd_parallel(outs, count, nparts * count)
    _ = part^


def norm_reduce_host_run(x: F32Ptr, dst: F32Ptr, outer: Int, length: Int, inner: Int, kind: Int, p: Float32) raises:
    """XD_NORM on the host column: dst[o * inner + i] = the kind's norm of x[(o * length + k) * inner + i] over k.
    A scaled kind takes a NORM_MAXABS pass first (each output's largest |x|, the prescale's exponent). Once per call;
    the kind is resolved here, outside every loop (a compile-time pass per kind)."""
    var count = outer * inner
    if count <= 0:
        return
    var mx = List[Float32](length=count, fill=Float32(0))
    var mp = F32Ptr(unsafe_from_address=Int(mx.unsafe_ptr()))
    if kind == NORM_SUMSQ or (kind == NORM_POWP and p > Float32(0)):
        _norm_pass_host[NORM_MAXABS](x, mp, mp, outer, length, inner, p)
    if kind == NORM_SUMSQ:
        _norm_pass_host[NORM_SUMSQ](x, mp, dst, outer, length, inner, p)
    elif kind == NORM_SUMABS:
        _norm_pass_host[NORM_SUMABS](x, mp, dst, outer, length, inner, p)
    elif kind == NORM_MAXABS:
        _norm_pass_host[NORM_MAXABS](x, mp, dst, outer, length, inner, p)
    elif kind == NORM_MINABS:
        _norm_pass_host[NORM_MINABS](x, mp, dst, outer, length, inner, p)
    elif kind == NORM_NONZERO:
        _norm_pass_host[NORM_NONZERO](x, mp, dst, outer, length, inner, p)
    elif kind == NORM_POWP:
        _norm_pass_host[NORM_POWP](x, mp, dst, outer, length, inner, p)
    else:
        raise Error("x_decomp: unknown norm kind " + String(kind))
    _ = mx^


def _host_dist[KIND: Int](a: F32Ptr, b: F32Ptr, dst: F32Ptr, na: Int, nb: Int, d: Int, pw: Float32) raises:
    """Distance KIND (cells.mojo XD_DIST_*, distance_cells.mojo's one body) of every row pair, rows of `a` as tasks."""
    def pd(i: Int) {imm a, imm b, imm dst, imm nb, imm d, imm pw}:
        for j in range(nb):
            dst.unsafe_store(i * nb + j, xd_distance_cell[KIND](a, b, i, j, d, pw))

    xd_parallel(pd, na, na * nb * d)


struct HostExec(Exec):
    @staticmethod
    def gemm(a: F32Ptr, b: F32Ptr, c: F32Ptr, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises:
        # TOMBSTONE: MOJOLEARN_IDN_XD_KIT_GEMM (noise) deleted 2026-10-11 by 2256fff37; code recoverable at 2256fff37^.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_XD_KIT_GEMM.patch
        # the cell's arithmetic and order, SIMD across outputs (x_decomp/host_simd.mojo)
        if gemm_rowdot(m, n, ta):
            def rd(t: Int) {imm a, imm b, imm c, imm m, imm k}:
                rowdot_task(t, a, b, c, m, k)

            xd_parallel(rd, rowdot_task_count(m), 2 * m * k)
        elif gemm_swapped(m, n):
            # a narrow C (a matrix-vector product): C^T = op(B)^T op(A)^T fills
            # the vector lanes; each output's chain is the same (fma(x, y, acc)
            # == fma(y, x, acc) exactly), then C^T is transposed back
            var ct = List[Float32](length=m * n, fill=Float32(0))
            var pct = F32Ptr(unsafe_from_address=Int(ct.unsafe_ptr()))
            HostExec._gemm_simd(b, a, pct, n, k, m, not tb, not ta)
            def tr(i: Int) {imm c, imm pct, imm m, imm n}:
                for j in range(n):
                    c.unsafe_store(i * n + j, pct.unsafe_load(j * m + i))

            xd_parallel(tr, m, m * n)
            _ = ct^
        else:
            HostExec._gemm_simd(a, b, c, m, k, n, ta, tb)

    @staticmethod
    def _gemm_simd(a: F32Ptr, b: F32Ptr, c: F32Ptr, m: Int, k: Int, n: Int, ta: Bool, tb: Bool):
        var nb = (k + FOLD_BLOCK - 1) // FOLD_BLOCK
        var part = gemm_prepare(c, m, k, n)
        var pp = F32Ptr(unsafe_from_address=Int(part.unsafe_ptr()))
        def task(t: Int) {imm a, imm b, imm c, imm pp, imm m, imm k, imm n, imm ta, imm tb}:
            gemm_task(t, a, b, c, pp, m, k, n, ta, tb)

        xd_parallel(task, gemm_task_count(m, k, n), 2 * m * k * n)
        if nb > 1:
            def fold(i: Int) {imm c, imm pp, imm m, imm n, imm nb}:
                gemm_fold_rows(i, c, pp, m, n, nb)

            xd_parallel(fold, m, m * n * nb)
        _ = part^

    @staticmethod
    def _qr_r(a: F32Ptr, m: Int, n: Int) raises -> List[Float32]:
        """`host_qr_r(a, m, n)`'s R (a is not modified): the slices of
        x_decomp/host_qr.mojo as tasks, then the stacked R's once more."""
        var work = List[Float32](capacity=m * n)
        for t in range(m * n):
            work.append(a.unsafe_load(t))
        if m < 1 or n < 1 or n > 46340 or m < n:
            return host_qr_r(work, m, n)  # refuses the shape, by name
        var pw = F32Ptr(unsafe_from_address=Int(work.unsafe_ptr()))
        var ns = qr_slices(m, n)
        var r = List[Float32](length=n * n, fill=Float32(0))
        var pr = F32Ptr(unsafe_from_address=Int(r.unsafe_ptr()))
        if ns == 1:
            qr_slice(pw, pr, m, n, 1, 0)
        else:
            var scratch = List[Float32](length=ns * n * n, fill=Float32(0))
            var ps = F32Ptr(unsafe_from_address=Int(scratch.unsafe_ptr()))
            def sl(b: Int) {imm pw, imm ps, imm m, imm n, imm ns}:
                qr_slice(pw, ps, m, n, ns, b)

            xd_parallel(sl, ns, 2 * m * n * n)
            fast_qr_finish(ps, pr, ns, n)
            _ = scratch^
        _ = work^
        return r^

    @staticmethod
    def classical_centered_gram(x: F32Ptr, means: F32Ptr, output: F32Ptr, n: Int, d: Int) raises:
        def row(i: Int) {imm x, imm means, imm output, imm n, imm d}:
            for j in range(i, d):
                var v = centered_gram_cell(x, means, n, d, i, j)
                output.unsafe_store(i * d + j, v)
                output.unsafe_store(j * d + i, v)
        xd_parallel(row, d, n * d * d)

    @staticmethod
    def classical_contrast(y: F32Ptr, gx: F32Ptr, gp: F32Ptr, count: Int, fun: Int, alpha: Float32) raises:
        def chunk(t: Int) {imm y, imm gx, imm gp, imm count, imm fun, imm alpha}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):
                var pair = contrast_pair(y.unsafe_load(i), fun, alpha)
                gx.unsafe_store(i, pair[0])
                gp.unsafe_store(i, pair[1])
        xd_parallel(chunk, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)

    @staticmethod
    def ew(
        op: Int, a: F32Ptr, b: F32Ptr, lb: Int, bm: Int, c: F32Ptr, lc: Int, cm: Int,
        dst: F32Ptr, count: Int, d: Int, s: Float32,
    ) raises:
        # ew_cell's statements, lanes across elements (x_decomp/host_ew.mojo)
        def chunk(t: Int) {imm op, imm a, imm b, imm bm, imm c, imm cm, imm dst, imm count, imm d, imm s}:
            ew_range(op, a, b, bm, c, cm, dst, t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK), d, s)

        xd_parallel(chunk, (count + EW_CHUNK - 1) // EW_CHUNK, 16 * count)

    @staticmethod
    def colsum(a: F32Ptr, dst: F32Ptr, n: Int, d: Int) raises:
        var nb = (n + FOLD_BLOCK - 1) // FOLD_BLOCK
        # the cells' chains, SIMD across columns (x_decomp/host_simd.mojo)
        if nb <= 1:
            colsum_rows(a, dst, d, 0, n)
            return
        var part = List[Float32](length=nb * d, fill=Float32(0))
        var pp = F32Ptr(unsafe_from_address=Int(part.unsafe_ptr()))

        def blk(bl: Int) {imm a, imm pp, imm n, imm d}:
            colsum_rows(a, pp.unsafe_offset(bl * d), d, bl * FOLD_BLOCK, min(n, (bl + 1) * FOLD_BLOCK))

        xd_parallel(blk, nb, n * d)
        for j in range(d):
            dst.unsafe_store(j, fold_cell(pp, j, nb, d))
        _ = part^

    @staticmethod
    def rowsum(a: F32Ptr, dst: F32Ptr, n: Int, d: Int) raises:
        var nb = (d + FOLD_BLOCK - 1) // FOLD_BLOCK
        if nb <= 1:
            # rowsum_cell's chains, lanes across rows (host_simd.rowsum_rows)
            def rows(t: Int) {imm a, imm dst, imm n, imm d}:
                rowsum_rows(a, dst, d, t * ROW_CHUNK, min(n, (t + 1) * ROW_CHUNK))

            xd_parallel(rows, (n + ROW_CHUNK - 1) // ROW_CHUNK, n * d)
            return
        var part = List[Float32](length=nb * n, fill=Float32(0))
        var pp = F32Ptr(unsafe_from_address=Int(part.unsafe_ptr()))

        def rowp(i: Int) {imm a, imm dst, imm pp, imm n, imm d, imm nb}:
            for bl in range(nb):
                pp.unsafe_store(bl * n + i, rowsum_part_cell(a, i, d, bl * FOLD_BLOCK, min(d, (bl + 1) * FOLD_BLOCK)))
            dst.unsafe_store(i, fold_cell(pp, i, nb, n))

        xd_parallel(rowp, n, n * d)
        _ = part^

    @staticmethod
    def norm_reduce(x: F32Ptr, dst: F32Ptr, outer: Int, length: Int, inner: Int, kind: Int, p: Float32) raises:
        # lane w530-t13: XD_NORM (linalg.norm, linalg.cond), x_decomp/norm_cell.mojo's cells
        norm_reduce_host_run(x, dst, outer, length, inner, kind, p)

    @staticmethod
    def pivot_order(x: F32Ptr, order: I32Ptr, m: Int, n: Int, parts: Int, steps: Int, tolerance: Float32) raises:
        # lane w844: XD_PIVOT_ORDER; the compiled form without a count for a tolerance below 0
        if tolerance < Float32(0.0):
            pivot_order_host[False](x, order, m, n, parts, steps, tolerance)
        else:
            pivot_order_host[True](x, order, m, n, parts, steps, tolerance)

    @staticmethod
    def sqdist(a: F32Ptr, b: F32Ptr, dst: F32Ptr, na: Int, nb: Int, d: Int, kind: Int = 0, pw: Float32 = Float32(2)) raises:
        if kind == XD_DIST_SQEUCLIDEAN:
            # the cell's arithmetic and order, SIMD across outputs (x_decomp/host_simd.mojo)
            var bt = sqdist_prepare(b, nb, d)
            var pbt = F32Ptr(unsafe_from_address=Int(bt.unsafe_ptr()))
            def sq(t: Int) {imm a, imm pbt, imm dst, imm na, imm nb, imm d}:
                sqdist_task(t, a, pbt, dst, na, nb, d)

            xd_parallel(sq, sqdist_task_count(na), 2 * na * nb * d)
            _ = bt^
            return

        # lane w530-t3: the metric chosen once per call into its compile-time instance (`_host_dist`)
        if kind == XD_DIST_MANHATTAN:
            _host_dist[XD_DIST_MANHATTAN](a, b, dst, na, nb, d, pw)
        elif kind == XD_DIST_CHEBYSHEV:
            _host_dist[XD_DIST_CHEBYSHEV](a, b, dst, na, nb, d, pw)
        elif kind == XD_DIST_MINKOWSKI:
            _host_dist[XD_DIST_MINKOWSKI](a, b, dst, na, nb, d, pw)
        elif kind == XD_DIST_COSINE:
            _host_dist[XD_DIST_COSINE](a, b, dst, na, nb, d, pw)
        else:
            raise Error("RuntimeError: x_decomp: unknown distance kind " + String(kind))

    @staticmethod
    def rand(dst: F32Ptr, count: Int, seed: UInt32, stream: UInt32, kind: Int) raises:
        def chunk(t: Int) {imm dst, imm count, imm seed, imm stream, imm kind}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):
                dst.unsafe_store(i, rand_cell(i, seed, stream, kind))

        xd_parallel(chunk, (count + EW_CHUNK - 1) // EW_CHUNK, 32 * count)

    @staticmethod
    def lu(a: F32Ptr, piv: I32Ptr, info: F32Ptr, n: Int) raises:
        # TOMBSTONE: MOJOLEARN_IDN_LU_NB128 (DELETE-slower: grid g50ebe26a5 lu-solve synthetic NV L40S 352.1 -> 541.4 ms, AMD MI325X
        # 331.3 -> 697.0 ms, avg 1.80x) deleted 2026-10-11 by lane/grid-act-16; code recoverable at 885c23dc7.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_NB128.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: MOJOLEARN_IDN_LU_DELAYED_UPDATE (loser: noise, lu-factor NV 1.02x / AMD 1.01x, bits changed) deleted 2026-10-11 by aaf94d8a9; code recoverable at aaf94d8a9^.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_DELAYED_UPDATE.patch
        lu_host(a, piv, info, n)

    @staticmethod
    def trisolve(lu: F32Ptr, idx: F32Ptr, src: F32Ptr, dst: F32Ptr, n: Int, nrhs: Int, trans: Int) raises:
        var tmp = List[Float32](unsafe_uninit_length=max(n * nrhs, 1))
        trisolve_serial(lu, idx, src, dst, F32Ptr(unsafe_from_address=Int(tmp.unsafe_ptr())), n, nrhs, trans)
        _ = tmp^

    @staticmethod
    def knn_select(dmat: F32Ptr, dist: F32Ptr, idx: F32Ptr, n: Int, m: Int, k: Int, exclude_self: Int) raises:
        def row(t: Int) {imm dmat, imm dist, imm idx, imm m, imm k, imm exclude_self}:
            knn_select_row(dmat, dist, idx, t, m, k, exclude_self)

        xd_parallel(row, n, 8 * n * m)

    @staticmethod
    def lu_solve(lu: F32Ptr, piv: I32Ptr, b: F32Ptr, n: Int, nrhs: Int, trans: Int = 0) raises:
        lu_solve_rl(lu, piv, b, n, nrhs, trans)

    @staticmethod
    def chol(a: F32Ptr, info: F32Ptr, n: Int) raises:
        chol_serial(a, n, info)

    # TOMBSTONE: MOJOLEARN_IDN_MCD_CHOL (LOSER on quality, ab1 2026-11-18) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e. (HostExec.chol_inv)

    @staticmethod
    def eigh(a: F32Ptr, w: F32Ptr, v: F32Ptr, n: Int, uplo: Int) raises:
        if n < 1 or n > 46340:
            _ = host_eigh(List[Float32](), n)  # refuses the size, by name
        var m = List[Float32](capacity=n * n)
        for i in range(n * n):
            m.append(a.unsafe_load(i))
        # numpy's UPLO: `sym_from_triangle_cell`, the device kernel's body, cell by cell
        var mp = F32Ptr(unsafe_from_address=Int(m.unsafe_ptr()))
        for t in range(n * n):
            sym_from_triangle_cell(mp, n, t, uplo)
        # lane n9-decomp-eigh-families (2026-11-09): the executor op's host
        # twin (x_decomp/eigh_ops_host.mojo `eigh_op_sym_host`), the route
        # `DevExec.eigh` takes (`DevExec.eigh_into`): the IDENTICAL
        # tridiagonal solve from n = TD_MIN_N on a copy, the Jacobi on a
        # refusal or below. The same words as the inline route it replaces.
        if eigh_op_sym_host(F32Ptr(unsafe_from_address=Int(m.unsafe_ptr())), w, v, n) != 0:
            raise Error(_eigh_unconverged(n))
        _ = m^

    @staticmethod
    def eigh_batch(a: F32Ptr, w: F32Ptr, v: F32Ptr, batch: Int, n: Int) raises:
        """`eigh_op_dense_host` (x_decomp/eigh_ops_host.mojo): the problems
        of x_decomp/rr_batch.mojo in parallel over the host pool, each
        `host_eigh_rr_sorted`'s words (lane n9-decomp-eigh-families: was a
        serial loop over the problems)."""
        if batch <= 0:
            return
        var bad = eigh_op_dense_host(a, w, v, batch, n)
        if bad != 0:
            raise Error(
                "eigh_batch: " + String(bad) + " of " + String(batch) + " problems (n = " + String(n)
                + ") did not converge in " + String(RR_EIGH_SWEEPS) + " sweeps. An unconverged"
                " decomposition is not returned as if it were one; check the input for NaN or infinity and"
                " rescale columns of very different size."
            )

    @staticmethod
    def lle_apply(wb: F32Ptr, idx: F32Ptr, emb: F32Ptr, dst: F32Ptr, nq: Int, nf: Int, nn: Int, nc: Int) raises:
        def row(i: Int) {imm wb, imm idx, imm emb, imm dst, imm nn, imm nc}:
            for c in range(nc):
                lle_apply_cell(wb, idx, emb, dst, i, c, nn, nc)

        xd_parallel(row, nq, 2 * nq * nc * nn)

    @staticmethod
    def lle_local(
        x: F32Ptr, idx: F32Ptr, bmat: F32Ptr, method: Int, n: Int, d: Int, nn: Int, nc: Int, tol: Float32
    ) raises:
        """DevExec.lle_local's cells, one index at a time (the same words);
        `bmat` arrives zeroed (the caller's zeros)."""
        var nn2 = n * nn * nn
        var g = List[Float32](length=max(nn2, 1), fill=Float32(0.0))
        var pg = F32Ptr(unsafe_from_address=Int(g.unsafe_ptr()))
        var mu = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
        var pmu = F32Ptr(unsafe_from_address=Int(mu.unsafe_ptr()))
        var cen = x if method == 2 else pmu
        if method != 2:
            def mean(t: Int) {imm x, imm idx, imm pmu, imm d, imm nn}:
                lle_mean_cell(x, idx, pmu, t // d, t % d, d, nn)

            # THE WORK OF THESE EIGHT SPLITS (lane w944a; they stated none, so a model of a few rows forked the pool at
            # each): scalar operations read from the cells' loops (x_decomp/lle_local.mojo), for the one grain rule
            xd_parallel(mean, n * d, 2 * n * d * nn)  # a coordinate: its nn neighbours added

        def gram(i: Int) {imm x, imm idx, imm cen, imm pg, imm d, imm nn}:
            for a in range(nn):
                for b in range(nn):
                    lle_gram_cell(x, idx, cen, pg, i, a, b, d, nn)

        xd_parallel(gram, n, 4 * n * nn * nn * d)  # a row: nn x nn cells, each a centred product over d features
        var w = List[Float32](length=max(n * nn, 1), fill=Float32(0.0))
        var v = List[Float32](length=max(nn2, 1), fill=Float32(0.0))
        var pw = F32Ptr(unsafe_from_address=Int(w.unsafe_ptr()))
        var pv = F32Ptr(unsafe_from_address=Int(v.unsafe_ptr()))
        HostExec.eigh_batch(pg, pw, pv, n, nn)
        if method == 0:
            def ltsa(i: Int) {imm pv, imm idx, imm bmat, imm n, imm nn, imm nc}:
                for a in range(nn):
                    for b in range(nn):
                        ltsa_cell(pv, idx, bmat, i, a, b, n, nn, nc)

            xd_parallel(ltsa, n, 4 * n * nn * nn * (nc + 1))  # a row: nn x nn cells, each a sum over nc components
        elif method == 1:
            var ncy = hessian_ncy(nc)
            var ncol = nn - 1 - nc
            var extra = ncol - nc * (nc + 1) // 2
            var q = List[Float32](length=max(n * nn * ncy, 1), fill=Float32(0.0))
            var pq = F32Ptr(unsafe_from_address=Int(q.unsafe_ptr()))

            def hq(i: Int) {imm pv, imm pq, imm nn, imm nc}:
                hessian_q_cell(pv, pq, i, nn, nc)

            xd_parallel(hq, n, 4 * n * nn * ncy * (ncy + 2))  # a row: ncy columns of nn words, each made orthogonal twice to those before
            var vc = List[Float32](length=max(nn2, 1), fill=Float32(0.0))
            var pvc = F32Ptr(unsafe_from_address=Int(vc.unsafe_ptr()))
            if extra > 0:
                var cm = List[Float32](length=max(nn2, 1), fill=Float32(0.0))
                var pc = F32Ptr(unsafe_from_address=Int(cm.unsafe_ptr()))

                def comp(i: Int) {imm pq, imm pc, imm nn, imm nc}:
                    for a in range(nn):
                        for b in range(nn):
                            hessian_comp_cell(pq, pc, i, a, b, nn, nc)

                xd_parallel(comp, n, 2 * n * nn * nn * ncy)  # a row: nn x nn cells, each a sum over ncy columns
                var w2 = List[Float32](length=max(n * nn, 1), fill=Float32(0.0))
                HostExec.eigh_batch(pc, F32Ptr(unsafe_from_address=Int(w2.unsafe_ptr())), pvc, n, nn)
                _ = cm^
                _ = w2^

            def hs(i: Int) {imm pq, imm pvc, imm idx, imm bmat, imm n, imm nn, imm nc, imm tol, imm ncol}:
                for c in range(ncol):
                    hessian_cell(pq, pvc, idx, bmat, i, c, n, nn, nc, tol)

            xd_parallel(hs, n, 16 * n * ncol * nn)  # a row: ncol columns, each nn weights formed twice (summed, then divided)
            _ = q^
            _ = vc^
        else:
            var nev = min(d, nn)
            var wr = List[Float32](length=max(n * nn, 1), fill=Float32(0.0))
            var rho = List[Float32](length=max(n, 1), fill=Float32(0.0))
            var scr = List[Float32](length=max(3 * n * nn, 1), fill=Float32(0.0))
            var pwr = F32Ptr(unsafe_from_address=Int(wr.unsafe_ptr()))
            var prho = F32Ptr(unsafe_from_address=Int(rho.unsafe_ptr()))
            var pscr = F32Ptr(unsafe_from_address=Int(scr.unsafe_ptr()))

            def mw(i: Int) {imm pw, imm pv, imm pwr, imm prho, imm pscr, imm nn, imm nev, imm nc}:
                mlle_weights_cell(pw, pv, pwr, prho, pscr, i, nn, nev, nc)

            xd_parallel(mw, n, 4 * n * nn * nn)  # a row: two passes over its nn x nn vectors
            # the device's radix-sort keys, sorted (exact: the same order)
            var keys = List[UInt64](capacity=n)
            for i in range(n):
                keys.append((UInt64(mlle_key(rho[i])) << 32) | UInt64(i))
            sort(keys)
            var srt = List[Float32](length=max(n, 1), fill=Float32(0.0))
            for i in range(n):
                srt[i] = mlle_unkey(UInt32(keys[i] >> 32))
            var eta = mlle_eta(F32Ptr(unsafe_from_address=Int(srt.unsafe_ptr())), n)

            def mr(i: Int) {imm pw, imm pv, imm pwr, imm idx, imm bmat, imm pscr, imm eta, imm n, imm nn, imm nev, imm tol}:
                mlle_rows_cell(pw, pv, pwr, idx, bmat, pscr, eta, i, n, nn, nev, tol)

            xd_parallel(mr, n, 2 * n * nn * nn * nn)  # a row: up to nn kept vectors, each against nn words and the kept ones
            _ = wr^
            _ = rho^
            _ = scr^
            _ = srt^
        _ = g^
        _ = mu^
        _ = w^
        _ = v^

    @staticmethod
    def cd_rows(w: F32Ptr, hht: F32Ptr, xht: F32Ptr, perm: I32Ptr, viol: F32Ptr, n: Int, k: Int) raises:
        def row(i: Int) {imm w, imm hht, imm xht, imm perm, imm viol, imm k}:
            viol.unsafe_store(i, cd_row(w, hht, xht, perm, i, k))

        xd_parallel(row, n, n * k * (k + 1))  # per row: k coordinates, each a k-long gradient and its update

    @staticmethod
    def orth(a: F32Ptr, m: Int, l: Int) raises:
        comptime if RSVD_IDN_TSQR_ORTHO:
            if orth_tsqr_shape_ok(m, l):
                HostExec._orth_tsqr(a, m, l)
                return
        var none = List[Float32](length=1, fill=Float32(1))
        HostExec._orth_passes(a, m, l, F32Ptr(unsafe_from_address=Int(none.unsafe_ptr())), False)
        _ = none^

    @staticmethod
    def _orth_tsqr(a: F32Ptr, m: Int, l: Int) raises:
        """RSVD_IDN_TSQR_ORTHO's host column (x_decomp/tsqr_core.mojo): the
        TSQR's host replay of `_orth_tsqr_device`: factor (a copied into the
        kept state), the rank guard on R, the selection C = diag(R[j, j] != 0),
        then Q C written over `a`. The factorization is this call's own
        (`ts_factor_host_owned`), never the process slot: concurrent fits
        freed each other's through it (lane r3-small, 2026-11-22)."""
        var r = List[Float32](length=l * l, fill=Float32(0))
        var pr = F32Ptr(unsafe_from_address=Int(r.unsafe_ptr()))
        var state = _TsHost()
        ts_factor_host_owned(state, a, a, pr, m, l, 0)
        orth_rank_guard(pr, l)
        var c = List[Float32](length=l * l, fill=Float32(0))
        for j in range(l):
            if pr.unsafe_load(j * l + j) != Float32(0):
                c[j * l + j] = Float32(1)
        ts_apply_host_owned(state, F32Ptr(unsafe_from_address=Int(c.unsafe_ptr())), a, m, l, l)
        _ = r^
        _ = c^
        _ = state^

    @staticmethod
    def orth_diag(a: F32Ptr, m: Int, l: Int, diag: F32Ptr) raises:
        """`orth`, and `diag` (l floats) the product of the two passes'
        guarded R diagonals (`orth_diag_cell`; the device's
        `orth_on_device_diag`)."""
        for j in range(l):
            diag.unsafe_store(j, Float32(1))
        HostExec._orth_passes(a, m, l, diag, True)

    @staticmethod
    def _orth_passes(a: F32Ptr, m: Int, l: Int, diag: F32Ptr, with_diag: Bool) raises:
        # TOMBSTONE: MOJOLEARN_IDN_SVD_TALL_LEAN (noise) deleted 2026-10-11 by f4b8fa942; code recoverable at f4b8fa942^.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_SVD_TALL_LEAN.patch
        for _ in range(2):
            var w = List[Float32](capacity=m * l)
            for t in range(m * l):
                w.append(a.unsafe_load(t))
            var r = HostExec._qr_r(F32Ptr(unsafe_from_address=Int(w.unsafe_ptr())), m, l)
            var pr = F32Ptr(unsafe_from_address=Int(r.unsafe_ptr()))
            orth_rank_guard(pr, l)
            if with_diag:
                for j in range(l):
                    orth_diag_cell(pr, diag, j, l)
            var pw = F32Ptr(unsafe_from_address=Int(w.unsafe_ptr()))

            def row(i: Int) {imm pw, imm pr, imm a, imm l}:
                trsm_row(pw, pr, a, i, l)

            xd_parallel(row, m, m * l * l)
            _ = r^
            _ = w^

    @staticmethod
    def svd(a: F32Ptr, m: Int, n: Int, s: F32Ptr, v: F32Ptr) raises:
        """PCA(svd_solver='full')'s tall route: Householder QR of a (m x n,
        m >= n), then the one-sided Jacobi SVD of R. Unordered values, V in
        columns: the host replay of DevExec.svd, with its power-of-two
        range scale (x_decomp/eigh_scale.mojo) on a copy of A and s
        unscaled after the solve."""
        # TWO SVD BODIES, THE REASON (audit w530-t13a): linalg.svdvals keeps its own values-only cyclic Jacobi (no V)
        # beside this round-robin one; x_decomp/linalg_public.mojo `host_svdvals` states why both stay until the owed
        # A/B (docs/apple-fast/EXPERIMENTS.md `MOJOLEARN_XD_FAST_SVDVALS_RR_BODY`) decides
        svd_host(a, m, n, s, v)

    @staticmethod
    def lasso_rows(
        g: F32Ptr, q: F32Ptr, w: F32Ptr, h: F32Ptr, its: F32Ptr, n: Int, k: Int, alpha: Float32,
        max_iter: Int, tol: Float32, positive: Bool,
    ) raises:
        def row(i: Int) {imm g, imm q, imm w, imm h, imm its, imm k, imm alpha, imm max_iter, imm tol, imm positive}:
            its.unsafe_store(i, lasso_row(g, q, w, h, i, k, alpha, max_iter, tol, positive))

        xd_parallel(row, n, 16 * n * k * (k + 1))

    @staticmethod
    def lu_aux(
        lu: F32Ptr, piv: I32Ptr, pm: F32Ptr, im: F32Ptr, diag: F32Ptr, stats: F32Ptr, n: Int, clamp: Int
    ) raises:
        var v = SIMD[DType.float32, 4](0.0, 0.0, 0.0, 0.0)
        for i in range(n):
            var p = lu_perm_src(piv, i)
            pm.unsafe_store(i, Float32(p))
            im.unsafe_store(p, Float32(i))
            v = lu_aux_join(v, lu_aux_val(lu, piv, i, n))
        for c in range(4):
            stats.unsafe_store(c, v[c])
        for i in range(n):
            lu_aux_clamp(lu, diag, v[0], i, n, clamp != 0)

    @staticmethod
    def lars_rows(g: F32Ptr, q: F32Ptr, w: F32Ptr, na: F32Ptr, n: Int, k: Int, m: Int, nnz: Int) raises:
        var sl = List[Float32](length=max(n * (k * k + LARS_ROW_EXTRA * k), 1), fill=Float32(0))
        var s = F32Ptr(unsafe_from_address=Int(sl.unsafe_ptr()))

        def row(i: Int) {imm g, imm q, imm w, imm s, imm na, imm k, imm m, imm nnz}:
            na.unsafe_store(i, lars_row(g, q, w, s, i, k, m, nnz))

        xd_parallel(row, n, n * nnz * (2 * m + k * k))
        _ = sl^

    @staticmethod
    def omp_rows(g: F32Ptr, q: F32Ptr, w: F32Ptr, s: F32Ptr, na: F32Ptr, n: Int, k: Int, nnz: Int) raises:
        def row(i: Int) {imm g, imm q, imm w, imm s, imm na, imm k, imm nnz}:
            na.unsafe_store(i, omp_row(g, q, w, s, i, k, nnz))

        xd_parallel(row, n, n * nnz * (2 * k + nnz * nnz))

    @staticmethod
    def rand_gamma(dst: F32Ptr, count: Int, seed: UInt32, stream: UInt32, shape: Float32) raises:
        def chunk(t: Int) {imm dst, imm count, imm seed, imm stream, imm shape}:
            for i in range(t * EW_CHUNK, min(count, (t + 1) * EW_CHUNK)):
                dst.unsafe_store(i, gamma_cell(i, seed, stream, shape))

        xd_parallel(chunk, (count + EW_CHUNK - 1) // EW_CHUNK, 128 * count)

    @staticmethod
    def lda_rows(
        x: F32Ptr, ew: F32Ptr, d: F32Ptr, e: F32Ptr, s: F32Ptr, its: F32Ptr, n: Int, k: Int, v: Int,
        prior: Float32, max_iter: Int, tol: Float32,
    ) raises:
        # lda_doc_row's statements, the folds' lanes across words then topics
        # (x_decomp/host_lda.mojo); s (the cell's scratch) is not needed
        var ewt = lda_pack_t(ew, k, v)
        var pt = F32Ptr(unsafe_from_address=Int(ewt.unsafe_ptr()))

        def row(i: Int) {imm x, imm ew, imm pt, imm d, imm e, imm its, imm k, imm v, imm prior, imm max_iter, imm tol}:
            its.unsafe_store(i, lda_doc_row_host(x, ew, pt, d, e, i, k, v, prior, max_iter, tol))

        xd_parallel(row, n, 32 * n * k * (v + 32))
        _ = ewt^

    @staticmethod
    def dijkstra_rows(w: F32Ptr, dist: F32Ptr, reached: F32Ptr, n: Int) raises:
        # lane w530-t7: the one shortest-path body (x_decomp/graph_cells.mojo `sp_row`, the device kernel's own; the
        # heap copy of x_decomp/host_graph.mojo is deleted): the arcs (the undirected weight once per arc) built by
        # node tasks, their offsets by one running sum over the node counts, then one task per source row, each with
        # its own heap and position scratch (n ints each, as the old heap row's)
        var cnt = List[Int32](length=n if n > 0 else 1, fill=Int32(0))
        var pc = I32Ptr(unsafe_from_address=Int(cnt.unsafe_ptr()))

        def count(u: Int) {imm w, imm n, imm pc}:
            arc_count_row(u, w, n, pc)

        xd_parallel(count, n, n * n)
        var rp = List[Int32](length=n + 1, fill=Int32(0))
        for u in range(n):  # the offsets: a running sum (serial by nature, n integer adds)
            rp[u + 1] = rp[u] + cnt[u]
        var ne = Int(rp[n])
        var adj = List[Int32](length=ne if ne > 0 else 1, fill=Int32(0))
        var wt = List[Float32](length=ne if ne > 0 else 1, fill=Float32(0))
        var prp = I32Ptr(unsafe_from_address=Int(rp.unsafe_ptr()))
        var padj = I32Ptr(unsafe_from_address=Int(adj.unsafe_ptr()))
        var pwt = F32Ptr(unsafe_from_address=Int(wt.unsafe_ptr()))

        def fill(u: Int) {imm w, imm n, imm prp, imm padj, imm pwt}:
            arc_fill_row(u, w, n, prp, padj, pwt)

        xd_parallel(fill, n, n * n)

        def row(i: Int) {imm prp, imm padj, imm pwt, imm dist, imm reached, imm n}:
            var heap = List[Int32](length=n, fill=Int32(0))
            var pos = List[Int32](length=n, fill=Int32(0))
            var ph = I32Ptr(unsafe_from_address=Int(heap.unsafe_ptr()))
            var pp = I32Ptr(unsafe_from_address=Int(pos.unsafe_ptr()))
            reached.unsafe_store(i, Float32(sp_row[False, False](
                prp, padj, pwt, dist, ph, ph, ph, pp, ph, i, 0, i * n, 0, 0, n, Float32(-1), Float32(0))))
            _ = heap^
            _ = pos^

        xd_parallel(row, n, 32 * n * n)
        _ = cnt^
        _ = rp^
        _ = adj^
        _ = wt^

    @staticmethod
    def barycenter_rows(
        x: F32Ptr, y: F32Ptr, nbr: F32Ptr, wt: F32Ptr, flags: F32Ptr, n: Int, ny: Int, d: Int, k: Int, reg: Float32
    ) raises:
        var s = List[Float32](length=n * (k * k + k * d) if n > 0 else 1, fill=Float32(0))
        var ps = F32Ptr(unsafe_from_address=Int(s.unsafe_ptr()))
        def row(i: Int) {imm x, imm y, imm nbr, imm wt, imm flags, imm ps, imm d, imm k, imm reg}:
            flags.unsafe_store(i, barycenter_row(x, y, nbr, wt, ps, i, d, k, reg))

        xd_parallel(row, n, 2 * n * k * k * (d + k))
        _ = s^

    @staticmethod
    def als_rows(c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, flags: F32Ptr, n: Int, m: Int, f: Int, reg: Float32) raises:
        var s = List[Float32](length=n * (f * f + f) if n > 0 else 1, fill=Float32(0))
        var ps = F32Ptr(unsafe_from_address=Int(s.unsafe_ptr()))
        var none = I32Ptr(unsafe_from_address=Int(0))  # (a dense row reads no list)

        def row(u: Int) {imm c, imm y, imm yty, imm x, imm flags, imm ps, imm none, imm m, imm f, imm reg}:
            flags.unsafe_store(u, als_row[ALS_STORED](c, y, yty, x, ps, none, none, u, u, m, f, reg, Float32(0)))

        xd_parallel(row, n, 2 * n * f * f * (m + f))
        _ = s^

    @staticmethod
    def absmax_sign(a: F32Ptr, dst: F32Ptr, n: Int, d: Int, by_col: Bool) raises:
        def one(t: Int) {imm a, imm dst, imm n, imm d, imm by_col}:
            dst.unsafe_store(t, absmax_sign_cell(a, t, n, d, by_col))

        xd_parallel(one, d if by_col else n, 2 * n * d)

    @staticmethod
    def geqrf(a: F32Ptr, tau: F32Ptr, m: Int, n: Int) raises:
        """The sliced order's host replay (x_decomp/qr_sliced_host.mojo)."""
        qs_geqrf_host(a, tau, m, n)

    @staticmethod
    def orgqr(h: F32Ptr, tau: F32Ptr, q: F32Ptr, m: Int, n: Int, kk: Int, qc: Int) raises:
        qs_orgqr_host(h, tau, q, m, n, kk, qc)

    @staticmethod
    def als_cg_rows(c: F32Ptr, y: F32Ptr, yty: F32Ptr, x: F32Ptr, steps: F32Ptr, n: Int, m: Int, f: Int, reg: Float32, cg: Int) raises:
        var s = List[Float32](length=n * 3 * f if n * f > 0 else 1, fill=Float32(0))
        var ps = F32Ptr(unsafe_from_address=Int(s.unsafe_ptr()))
        var none = I32Ptr(unsafe_from_address=Int(0))  # (a dense row reads no list)

        def row(u: Int) {imm c, imm y, imm yty, imm x, imm steps, imm ps, imm none, imm m, imm f, imm reg, imm cg}:
            steps.unsafe_store(u, als_cg_row[ALS_STORED](c, y, yty, x, ps, none, none, u, u, m, f, reg, Float32(0), cg))

        xd_parallel(row, n, 2 * n * f * (m + f) * (cg + 1))  # (each row writes its own row of x and its own scratch)
        _ = s^

    @staticmethod
    def qr_r(a: F32Ptr, m: Int, n: Int, r: F32Ptr) raises:
        var got = HostExec._qr_r(a, m, n)
        for t in range(n * n):
            r.unsafe_store(t, got[t])

    @staticmethod
    def tsqr_factor(a: F32Ptr, b: F32Ptr, r: F32Ptr, m: Int, d: Int, nrhs: Int, keep: Bool) raises -> Int:
        """The blocked TSQR's host replay (x_decomp/tsqr_host.mojo)."""
        if Int(a) < 0:
            # THE FOLD X WORD (core/fold_x_device.mojo, lane vdf-scope-linear3)
            # names a device slot: the host column reads host X only.
            raise Error("x_decomp: the host column reads no device fold X word")
        return ts_factor_host(a, b, r, m, d, nrhs, keep)

    @staticmethod
    def tsqr_apply(handle: Int, c: F32Ptr, q: F32Ptr, m: Int, n: Int, k: Int) raises:
        if k == 0:
            ts_release_host(handle)
            return
        ts_apply_host(handle, c, q, m, n, k)

    @staticmethod
    def ols_tsqr_factor(
        a: F32Ptr, b: F32Ptr, r: F32Ptr, mu: F32Ptr, ymean: MutPointer[UInt64, MutAnyOrigin], m: Int, d: Int
    ) raises:
        """The host column of DevExec.ols_tsqr_factor: the same items
        (glm/host/center_host.mojo), then the TSQR's host replay. X and y
        are tested finite here as the device entry tests the words it
        uploads (the door defers them to this entry; one wording)."""
        if Int(a) < 0:
            # THE FOLD X WORD (core/fold_x_device.mojo) names a device slot: the
            # host column reads host X only (glm/linear_member.mojo sends it on GPU routes).
            raise Error("x_decomp: the host column reads no device fold X word")
        if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(a)), m * d):
            raise Error("mojolearn: X contains NaN or infinity")
        if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(b)), m):
            raise Error("mojolearn: y contains NaN or infinity")
        var sums = List[UInt64](length=d + 1, fill=UInt64(0))
        var sp = Int(sums.unsafe_ptr())
        col_sums_on_cpu(Int(a), sp, m, d)
        col_sums_on_cpu(Int(b), sp + 8 * d, m, 1)
        var mf = List[Float32](length=d + 1, fill=Float32(0.0))
        for j in range(d + 1):
            var mean = bitcast[DType.float64](sums[j]) / Float64(m)
            mf[j] = mean.cast[DType.float32]()
            if j < d:
                mu.unsafe_store(j, mf[j])
            else:
                ymean.unsafe_store(0, bitcast[DType.uint64](mean))
        var ca = List[Float32](length=m * d, fill=Float32(0.0))
        var cb = List[Float32](length=m, fill=Float32(0.0))
        var mp = Int(mf.unsafe_ptr())
        center_on_cpu(Int(a), mp, Int(ca.unsafe_ptr()), m, d)
        center_on_cpu(Int(b), mp + 4 * d, Int(cb.unsafe_ptr()), m, 1)
        ts_factor_host(
            F32Ptr(unsafe_from_address=Int(ca.unsafe_ptr())), F32Ptr(unsafe_from_address=Int(cb.unsafe_ptr())),
            r, m, d, 1, False,
        )
        _ = sums^
        _ = mf^
        _ = ca^
        _ = cb^

    # TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch

    @staticmethod
    def lu_gesv(a: F32Ptr, b: F32Ptr, info: F32Ptr, n: Int, nrhs: Int) raises:
        lu_gesv_host(a, b, info, n, nrhs)

    @staticmethod
    def vendor() -> String:
        return String("cpu")


def lu_host[W: DType](a: QrWords[W], piv: I32Ptr, info: F32Ptr, n: Int):
    """`HostExec.lu`'s body over the word W (lane S10ea, 2027-01-02): lu_serial's statements; each step's row eliminations are tasks of LU_ROWS
    rows, of float32 words SIMD across the row (x_decomp/host_simd.mojo lu_rows), of binary64 ones a word at a time, the same statements."""
    info.unsafe_store(0, Float32(0))
    for k in range(n):
        var p = k
        var best = uabs(uflush(a.unsafe_load(k * n + k)))
        for i in range(k + 1, n):
            var v = uabs(uflush(a.unsafe_load(i * n + k)))
            if ugt(v, best):
                best = v
                p = i
        piv.unsafe_store(k, Int32(p))
        if p != k:
            for j in range(n):
                var t = a.unsafe_load(k * n + j)
                a.unsafe_store(k * n + j, a.unsafe_load(p * n + j))
                a.unsafe_store(p * n + j, t)
        var d = uflush(a.unsafe_load(k * n + k))
        if ueq(d, unum[W, 0.0]()):
            if info.unsafe_load(0) == Float32(0):
                info.unsafe_store(0, Float32(k + 1))
            continue
        var rows = n - k - 1

        def elim(t: Int) {imm a, imm n, imm k, imm d, imm rows}:
            var lo = k + 1 + t * LU_ROWS
            var hi = k + 1 + min(rows, (t + 1) * LU_ROWS)
            comptime if W == DType.float32:
                lu_rows(F32Ptr(unsafe_from_address=Int(a)), n, k, rebind[Float32](d), lo, hi)
            else:
                for i in range(lo, hi):  # parallel: this task's rows
                    var l = div0(a.unsafe_load(i * n + k), d)
                    a.unsafe_store(i * n + k, l)
                    for j in range(k + 1, n):
                        a.unsafe_store(i * n + j, lu_take(l, uflush(a.unsafe_load(k * n + j)), uflush(a.unsafe_load(i * n + j))))

        xd_parallel(elim, (rows + LU_ROWS - 1) // LU_ROWS, rows * (n - k))
    lu_finish_host(a, n * n)


def lu_gesv_host[W: DType](a: QrWords[W], b: QrWords[W], info: F32Ptr, n: Int, nrhs: Int):
    """`HostExec.lu_gesv`'s body over the word W: b (n x nrhs) becomes A^-1 b, a is only read."""
    if n <= 0 or nrhs <= 0:
        return
    var f = List[Scalar[W]](unsafe_uninit_length=n * n)
    for t in range(n * n):
        f[t] = a.unsafe_load(t)
    var pv = List[Int32](length=n, fill=Int32(0))
    var fp = QrWords[W](unsafe_from_address=Int(f.unsafe_ptr()))
    var pp = I32Ptr(unsafe_from_address=Int(pv.unsafe_ptr()))
    lu_host(fp, pp, info, n)
    lu_solve_rl(fp, pp, b, n, nrhs, 0)
    _ = f^
    _ = pv^


def svd_host[W: DType](a: QrWords[W], m: Int, n: Int, s: QrWords[W], v: QrWords[W]) raises:
    """`HostExec.svd`'s body over the word W (lane S10e, 2027-01-02). The QR is each width's own, as on the device
    (x_decomp/device.mojo `_svd_rounds`): of float32 words the slices of x_decomp/host_qr.mojo, whose lanes are theirs; of binary64
    ones the sliced QR (x_decomp/qr_sliced_host.mojo), its R above the diagonal of the factored matrix."""
    var zero = unum[W, 0.0]()
    var ac = List[Scalar[W]](length=max(m * n, 1), fill=zero)
    for i in range(m * n):
        ac[i] = a.unsafe_load(i)
    var pac = QrWords[W](unsafe_from_address=Int(ac.unsafe_ptr()))
    var fac = host_es_scale_ptr(pac, m * n)
    var rt = List[Scalar[W]](length=max(n * n, 1), fill=zero)
    var vt = List[Scalar[W]](length=max(n * n, 1), fill=zero)
    comptime if W == DType.float32:
        var r = HostExec._qr_r(rebind[F32Ptr](pac), m, n)
        for i in range(n):
            for j in range(n):
                rt[j * n + i] = rebind[Scalar[W]](r[i * n + j])
    else:
        var tau = List[Scalar[W]](length=max(n, 1), fill=zero)
        qs_geqrf_host(pac, QrWords[W](unsafe_from_address=Int(tau.unsafe_ptr())), m, n)
        _ = tau^  # written through its address by the factorization
        for i in range(n):
            for j in range(i, n):
                rt[j * n + i] = pac.unsafe_load(i * n + j)
    # the device's round-robin rounds (x_decomp/rr_svd.mojo)
    var got = host_rr_svd(
        QrWords[W](unsafe_from_address=Int(rt.unsafe_ptr())), QrWords[W](unsafe_from_address=Int(vt.unsafe_ptr())), s, n,
        X_DECOMP_SVD_SWEEPS, unum[W, X_DECOMP_SVD_TOL if W == DType.float32 else X_DECOMP_SVD_TOL_64](),
    )
    _ = rt^  # read and written through their addresses above (Mojo frees a List at its last named use)
    if not got[0]:
        raise Error("x_decomp svd: the round-robin one-sided Jacobi did not converge")
    host_es_unscale_ptr(s, n, fac)
    _ = ac^
    for i in range(n):
        for j in range(n):
            v.unsafe_store(i * n + j, vt[j * n + i])


def _eigh_unconverged(n: Int) -> String:
    """The DEVIATION 590 refusal `host_eigh_rr_sorted` raised by name."""
    return (
        "eigh: the round-robin Jacobi did not converge in " + String(RR_EIGH_SWEEPS)
        + " sweeps at n = " + String(n) + ". An unconverged decomposition is not returned"
        " as if it were one; check the input for NaN or infinity and rescale columns of very different size."
    )
