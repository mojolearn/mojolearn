"""The CPU column of `x_neighbors/iter_device.mojo`: the same loop over the
same items. HOST ONLY."""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from x_neighbors.svgp_ff import matmul_tn_acc_ff_item, svgp_ff_solve
from x_neighbors.svgp_b32_gate import (
    IDN_SVGP_B_FP32_GATED, svgp_b32_sigma_item, svgp_b32_chol_item, svgp_b32_trusted,
)
from gemm.host.gemm_oracle import gemm_oracle
from gemm.contract import OP_TN as _SVGP_OP_TN
from std.memory import bitcast, unsafe_memcpy

from x_neighbors.cc_sparse import cc_iterate_sparse, cc_iterate_csr
from x_neighbors.nan_cells import nan_cells_host
from core.host_lanes import host_row_tasks
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from x_neighbors.fit_loop_words import xn_loop_words_store
from core.host_parallel import host_parallelize
from x_neighbors.items import (
    FP, IP, absdiff_sum_item, matmul_item, lp_clamp_item, ls_clamp_item,
    nc_stats_item,
)

from x_neighbors.host_ops import op_knn_impute_cells, op_knn_sq, op_pcs, xn_host_status
from x_neighbors.host_ops import op_unary as _host_unary, op_p2m_sign_label as _host_sign_label
from x_neighbors.host_ops import op_p2m_relabel as _host_relabel, op_p2m_iota as _host_iota
from x_neighbors.host_ops import (
    op_absdiff_sum as _host_absdiff_sum, op_lp_clamp as _host_lp_clamp, op_ls_clamp as _host_ls_clamp,
)
from x_neighbors.items import (
    kernel_item, rowsum_item, scale_div_item, kpca_center_item, unary_item, svgp_var_item,
    U_IDENTITY,
)
from kernel_methods.kernel_cells import PK_RBF  # lane w530-t4: the one pairwise kernel body's kind code
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work


def op_lp_iterate(
    g: Int, ld: Int, ystatic: Int, unlabeled: Int, info: Int,
    n: Int, c: Int, max_iter: Int, variant: Int, tol_hi: Int, tol_lo: Int,
    alpha: Float32,
) raises:
    var tol = bitcast[DType.float64]((UInt64(tol_hi) << UInt64(32)) | UInt64(tol_lo))
    # TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm: raw affinity graph with resident row normalization; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 35bdee28db.
    # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
    var clamp_variant = variant % 2
    var nc = n * c
    var pg = FP(unsafe_from_address=g)
    var pys = FP(unsafe_from_address=ystatic)
    var punl = IP(unsafe_from_address=unlabeled)
    var a = List[Float32](length=nc if nc > 0 else 1, fill=Float32(0))
    var b = List[Float32](length=nc if nc > 0 else 1, fill=Float32(0))
    var nxt = List[Float32](length=nc if nc > 0 else 1, fill=Float32(0))
    var s = List[Float32](length=1, fill=Float32(0))
    var pld = FP(unsafe_from_address=ld)
    for i in range(nc):
        a[i] = pld.unsafe_load(i)
    var cur = FP(unsafe_from_address=Int(a.unsafe_ptr()))
    var prev = FP(unsafe_from_address=Int(b.unsafe_ptr()))
    var pn = FP(unsafe_from_address=Int(nxt.unsafe_ptr()))
    var ps = FP(unsafe_from_address=Int(s.unsafe_ptr()))
    var n_iter = 0
    var converged = False
    var loop_start = fit_loop_start()
    for it in range(max_iter):
        n_iter = it
        absdiff_sum_item(0, cur, prev, ps, nc)
        if Float64(ps.unsafe_load(0)) < tol:
            converged = True
            break
        for t in range(nc):
            matmul_item(t, pg, cur, pn, n, n, c)
        if clamp_variant == 0:
            for t in range(n):
                lp_clamp_item(t, pn, pys, punl, prev, n, c)
        else:
            for t in range(nc):
                ls_clamp_item(t, pn, pys, prev, nc, alpha)
        var tmp = cur
        cur = prev
        prev = tmp
    if not converged:
        n_iter += 1
    var loop = fit_loop_stop(loop_start, n_iter)
    for i in range(nc):
        pld.unsafe_store(i, cur.unsafe_load(i))
    var inf = IP(unsafe_from_address=info)
    inf.unsafe_store(0, Int32(n_iter))
    inf.unsafe_store(1, Int32(1 if converged else 0))
    xn_loop_words_store(info, loop)
    _ = a^
    _ = b^
    _ = nxt^
    _ = s^



def op_pr_iterate_sparse(
    a: Int, x: Int, p: Int, dw: Int, info: Int,
    n: Int, max_iter: Int, thr_hi: Int, thr_lo: Int, binary: Int, alpha: Float32, history: Int = 0,
) raises:
    """`op_pr_iterate` over the column lists of the dense adjacency: the
    host column of the device's items in the same order
    (x_neighbors/graph_par.mojo `pr_drive`, lane hr-graph). `history`:
    store_history's FitHistory (lane w530-t11b)."""
    from x_neighbors.graph_host import pr_iterate_cpu

    var thr = bitcast[DType.float64]((UInt64(thr_hi) << UInt64(32)) | UInt64(thr_lo))
    pr_iterate_cpu(a, x, p, dw, info, n, max_iter, thr, binary, alpha, history)

def op_nan_cells(x: Int, cells: Int, colmiss: Int, info: Int, n: Int, d: Int) raises:
    """lane/neural-pass71: the NaN cells of x (n x d): flat indices
    ascending into `cells`, the NaN count per column, the total in info[0].
    The host pass on every column (x_neighbors/nan_cells.mojo)."""
    nan_cells_host(FP(unsafe_from_address=x), IP(unsafe_from_address=cells),
                   IP(unsafe_from_address=colmiss), IP(unsafe_from_address=info), n, d)


def _cc_identity_relabel_host(lab: Int, info: Int, n: Int, rounds_run: Bool) raises:
    """The connected-components contract both columns share (lane vdf-misc2,
    2026-11-24): `rounds_run` False writes the identity start labels at
    `lab`; True relabels the min-label fixed point at `lab` in place, the
    components numbered in order of first appearance (`op_p2m_relabel`, the
    words the device's root-rank relabel writes) with info[1] = the number
    of components + 1. Before, the driver ran p2m_iota and p2m_relabel as
    separate operations around the rounds."""
    var lp = IP(unsafe_from_address=lab)
    if not rounds_run:
        _host_iota(lab, n, 1)
        return
    var dst = List[Int32](length=max(n, 1), fill=Int32(0))
    var rinfo = List[Int32](length=2, fill=Int32(0))
    _host_relabel(lab, Int(dst.unsafe_ptr()), Int(rinfo.unsafe_ptr()), n)
    if rinfo[1] != 0:
        raise Error("RuntimeError: connected_components: a component label fell outside [0, n)")
    if n > 0:
        unsafe_memcpy(dest=lp, src=dst.unsafe_ptr(), count=n)
    IP(unsafe_from_address=info).unsafe_store(1, rinfo[0] + Int32(1))


def op_cc_iterate_csr(indptr: Int, indices: Int, lab: Int, info: Int, n: Int, nnz: Int) raises:
    """lane/neural-pass69: `op_cc_iterate` from a CSR adjacency (indptr n + 1,
    indices nnz): the host walk of x_neighbors/cc_sparse.mojo on every
    column, no dense matrix. From the identity labels; out, the relabelled
    components and info[1] = their count + 1 (`_cc_identity_relabel_host`)."""
    _cc_identity_relabel_host(lab, info, n, False)
    cc_iterate_csr(IP(unsafe_from_address=indptr), IP(unsafe_from_address=indices),
                   IP(unsafe_from_address=lab), IP(unsafe_from_address=info), n, nnz)
    _cc_identity_relabel_host(lab, info, n, True)


def op_cc_iterate(a: Int, lab: Int, info: Int, n: Int, scope_block: Int) raises:
    """connected_components' min-label rounds as the sparse walk of
    x_neighbors/cc_sparse.mojo (lane neural-pass22): the same rounds over the
    graph's edges, the same labels and round count; x_neighbors/checks/graph_check.mojo
    holds it and the device's `op_cc_iterate` to the oracle's min-label rounds.
    From the identity labels; out, the relabelled components and info[1] =
    their count + 1 (`_cc_identity_relabel_host`). `scope_block` is the
    device image's `resident()` scope word (x_neighbors/iter_device.mojo);
    the host column reads A where it is and keeps nothing resident."""
    _ = scope_block
    _cc_identity_relabel_host(lab, info, n, False)
    cc_iterate_sparse(FP(unsafe_from_address=a), IP(unsafe_from_address=lab), IP(unsafe_from_address=info), n)
    _cc_identity_relabel_host(lab, info, n, True)


# TOMBSTONE: cc_iterate_dense (the dense rounds of cc_step_item, a reference for the deleted
# cc_sparse_check; no caller) deleted 2026-11-23 by lane/verify-gaps; recoverable at aecad68fb8.


def op_pcs_resident(
    x: Int, hidx: Int, hbit: Int, res: Int,
    n: Int, d_in: Int, nf: Int, nc: Int, degree: Int, gamma: Float32, coef0: Float32,
) raises:
    """The CPU column: `pcs_item` itself (the GPU's split runs its statements),
    one item per row over host tasks (host_ops.op_pcs: each row's scratch is its
    own slice, so the split moves no bit; lane dead-ops, 2026-12-02: was a
    one-thread row loop)."""
    op_pcs(x, hidx, hbit, res, n, d_in, nf, nc, degree, gamma, coef0)


def op_knn_sq_tiled(
    x: Int, y: Int, dist: Int, idx: Int, n: Int, m: Int, d: Int, k: Int, exclude_self: Int,
    status: Int = 0,
) raises:
    """The CPU column: `knn_sq_item` itself, one item per query row over host
    tasks (host_ops.op_knn_sq; rows are independent, so the split moves no bit;
    lane dead-ops, 2026-12-02: was a one-thread row loop). `status`: x's
    finite status word, `xn_host_status`."""
    op_knn_sq(x, y, dist, idx, n, m, d, k, exclude_self, status)


def op_knn_impute_tiled(
    cells: Int, x: Int, fx: Int, res: Int,
    n: Int, m: Int, d: Int, k: Int, weights: Int, nc: Int,
) raises:
    """The CPU column: `knn_impute_cells` (the item per missing cell)."""
    op_knn_impute_cells(cells, x, fx, res, n, m, d, k, weights, nc)


# ============================================================================
# FUSED KERNEL CHAINS, THE CPU COLUMN (lane/py-dn-kern, 2026-09-28): the
# items of `x_neighbors/iter_device.mojo`'s fused drivers in the same order
# over the same row tiles. Independent cells are split over host tasks
# (each cell written by one task), so the bits do not depend on the task
# count.
# ============================================================================

comptime XN_FUSED_CELLS = 1 << 24
#: `kind` of `kpca_transform` when q IS the precomputed kernel (d == nf)
comptime XN_PRECOMPUTED_KIND = 100


def _tile_rows(n: Int, width: Int) -> Int:
    var t = XN_FUSED_CELLS // max(width, 1)
    return max(1, min(n, t))


def _cells[F: def(Int) -> None](ref f: F, count: Int, work: Int = 0):
    """f(t) for t in [0, count), cut into host tasks by count only. Every
    cell writes only its own output, so the task count moves no bit. `work`
    is the call's scalar element operations; below the grain floor
    (`core/host_predict_threads.mojo::HOST_MIN_TASK_WORK`, lane
    perf-host-grain) the cells run on the calling thread; 0 = unknown."""
    if count <= 0:
        return
    var tasks = host_predict_task_count_work(count, work)
    var part = host_predict_chunk(count, tasks)

    def _task(k: Int) {imm f, imm part, imm count}:
        var lo = k * part
        var hi = min(lo + part, count)
        for t in range(lo, hi):
            f(t)

    if tasks <= 1:
        _task(0)
    else:
        host_parallelize(_task, tasks)


def _kernel_rows(q: FP, y: FP, k: FP, rows: Int, m: Int, d: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32):
    def f(t: Int) {imm q, imm y, imm k, imm rows, imm m, imm d, imm kind, imm degree, imm gamma, imm coef0}:
        kernel_item(t, q, y, k, rows, m, d, kind, gamma, coef0, degree)
    _cells(f, rows * m, rows * m * d)


def _matmul_rows(a: FP, b: FP, res: FP, n: Int, k: Int, m: Int):
    def f(t: Int) {imm a, imm b, imm res, imm n, imm k, imm m}:
        matmul_item(t, a, b, res, n, k, m)
    _cells(f, n * m, n * m * k)


def op_kpca_transform(
    q: Int, fitx: Int, fit_cols: Int, fit_all: Int, alphas: Int, res: Int,
    nq: Int, nf: Int, d: Int, c: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32, s: Float32,
) raises:
    var pre = kind == XN_PRECOMPUTED_KIND
    var tr = _tile_rows(nq, nf)
    var kb = List[Float32](length=1 if pre else tr * nf, fill=Float32(0))
    var kcb = List[Float32](length=max(tr * nf, 1), fill=Float32(0))
    var rsb = List[Float32](length=tr, fill=Float32(0))
    var prb = List[Float32](length=tr, fill=Float32(0))
    var kp = FP(unsafe_from_address=Int(kb.unsafe_ptr()))
    var kcp = FP(unsafe_from_address=Int(kcb.unsafe_ptr()))
    var rsp = FP(unsafe_from_address=Int(rsb.unsafe_ptr()))
    var prp = FP(unsafe_from_address=Int(prb.unsafe_ptr()))
    var colp = FP(unsafe_from_address=fit_cols)
    var allp = FP(unsafe_from_address=fit_all)
    var r0 = 0
    while r0 < nq:
        var rows = min(tr, nq - r0)
        var K = FP(unsafe_from_address=q).unsafe_offset(r0 * d)
        if not pre:
            _kernel_rows(K, FP(unsafe_from_address=fitx), kp, rows, nf, d, kind, degree, gamma, coef0)
            K = kp
        var Kc = K

        def rsum(t: Int) {imm Kc, imm rsp, imm rows, imm nf}:
            rowsum_item(t, Kc, rsp, rows, nf)
        _cells(rsum, rows, rows * nf)
        for t in range(rows):
            scale_div_item(t, rsp, prp, rows, s)

        def cen(t: Int) {imm Kc, imm colp, imm prp, imm allp, imm kcp, imm rows, imm nf}:
            kpca_center_item(t, Kc, colp, prp, allp, kcp, rows, nf)
        _cells(cen, rows * nf, 2 * rows * nf)
        _matmul_rows(kcp, FP(unsafe_from_address=alphas), FP(unsafe_from_address=res).unsafe_offset(r0 * c), rows, nf, c)
        r0 += rows
    _ = kb^
    _ = kcb^
    _ = rsb^
    _ = prb^


def op_kernel_matmul(
    q: Int, y: Int, w: Int, res: Int,
    n: Int, m: Int, d: Int, c: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32,
) raises:
    var tr = _tile_rows(n, m)
    var kb = List[Float32](length=max(tr * m, 1), fill=Float32(0))
    var kp = FP(unsafe_from_address=Int(kb.unsafe_ptr()))
    var r0 = 0
    while r0 < n:
        var rows = min(tr, n - r0)
        _kernel_rows(FP(unsafe_from_address=q).unsafe_offset(r0 * d), FP(unsafe_from_address=y), kp, rows, m, d, kind, degree,
                     gamma, coef0)
        _matmul_rows(kp, FP(unsafe_from_address=w), FP(unsafe_from_address=res).unsafe_offset(r0 * c), rows, m, c)
        r0 += rows
    _ = kb^


def op_ocsvm_labels(
    q: Int, y: Int, w: Int, lab: Int,
    n: Int, m: Int, d: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32,
    scale: Float32, shift: Float32, mode: Int, thr: Float32,
) raises:
    """The device op's chain on the host column: `op_kernel_matmul` (c = 1)
    into a score vector, then the host `op_unary` (U_IDENTITY) and
    `op_p2m_sign_label` over it: the three host ops the caller ran one by
    one, in the same order, so the same bits."""
    var sb = List[Float32](length=max(n, 1), fill=Float32(0))
    var db = List[Float32](length=max(n, 1), fill=Float32(0))
    var sp = Int(sb.unsafe_ptr())
    var dp = Int(db.unsafe_ptr())
    op_kernel_matmul(q, y, w, sp, n, m, d, 1, kind, degree, gamma, coef0)
    if n > 0:
        _host_unary(sp, dp, n, U_IDENTITY, scale, shift)
        _host_sign_label(dp, lab, n, mode, thr)
    _ = sb^
    _ = db^


def _scaled_rbf_rows(q: FP, z: FP, kp: FP, ksp: FP, rows: Int, m: Int, d: Int, gamma: Float32, variance: Float32):
    _kernel_rows(q, z, kp, rows, m, d, PK_RBF, 0, gamma, Float32(0))

    def f(t: Int) {imm kp, imm ksp, imm rows, imm m, imm variance}:
        unary_item(t, kp, ksp, rows * m, U_IDENTITY, variance, Float32(0))
    _cells(f, rows * m, 2 * rows * m)


def op_svgp_fit_ff(
    x: Int, z: Int, y: Int, alpha: Int, cmat: Int, qmu: Int, qsqrt: Int, info: Int, n: Int, m: Int, d: Int,
    gamma: Float32, variance: Float32, noise: Float32, jitter: Float32, kdiag: Float32,
) raises:
    """The device op's chain on the host: Kuu, the float-float statistics
    over the same tiles, cells and order, then the same solve items."""
    var mm = m * m
    var tr = max(_tile_rows(n, m), m)
    var kb = List[Float32](length=max(tr * m, 1), fill=Float32(0))
    var ksb = List[Float32](length=max(tr * m, 1), fill=Float32(0))
    var kuub = List[Float32](length=max(mm, 1), fill=Float32(0))
    var bhb = List[Float32](length=max(mm, 1), fill=Float32(0))
    var blb = List[Float32](length=max(mm, 1), fill=Float32(0))
    var vhb = List[Float32](length=max(m, 1), fill=Float32(0))
    var vlb = List[Float32](length=max(m, 1), fill=Float32(0))
    var kp = FP(unsafe_from_address=Int(kb.unsafe_ptr()))
    var ksp = FP(unsafe_from_address=Int(ksb.unsafe_ptr()))
    var kuup = FP(unsafe_from_address=Int(kuub.unsafe_ptr()))
    var bhp = FP(unsafe_from_address=Int(bhb.unsafe_ptr()))
    var blp = FP(unsafe_from_address=Int(blb.unsafe_ptr()))
    var vhp = FP(unsafe_from_address=Int(vhb.unsafe_ptr()))
    var vlp = FP(unsafe_from_address=Int(vlb.unsafe_ptr()))
    var zp = FP(unsafe_from_address=z)
    if mm > 0:
        _scaled_rbf_rows(zp, zp, kp, kuup, m, m, d, gamma, variance)
    var tile = _tile_rows(n, m)
    comptime if IDN_SVGP_B_FP32_GATED:
        # MOJOLEARN_IDN_SVGP_B_FP32_GATED (x_neighbors/svgp_b32_gate.mojo):
        # the device op's order: whole Kfu, b in float-float per tile, B32 by
        # the GEMM contract's oracle, the float32 gate, then float-float B
        # only on a rejected fit.
        var kf = List[Float32](length=max(n * m, 1), fill=Float32(0))
        var kfp = FP(unsafe_from_address=Int(kf.unsafe_ptr()))
        var g0 = 0
        while g0 < n:
            var grows = min(tile, n - g0)
            _scaled_rbf_rows(FP(unsafe_from_address=x).unsafe_offset(g0 * d), zp, kp, kfp.unsafe_offset(g0 * m), grows, m, d, gamma, variance)
            var gyp = FP(unsafe_from_address=y).unsafe_offset(g0)
            for t in range(m):
                matmul_tn_acc_ff_item(t, kfp.unsafe_offset(g0 * m), gyp, vhp, vlp, grows, m, 1)
            g0 += grows
        var trusted = False
        var b32 = List[Float32](length=max(mm, 1), fill=Float32(0))
        if mm > 0 and n > 0:
            b32 = gemm_oracle(kf, kf, _SVGP_OP_TN, m, m, n)
            var ga = List[Float32](length=mm, fill=Float32(0))
            var gd = List[Float32](length=m, fill=Float32(0))
            var gi = List[Float32](length=1, fill=Float32(0))
            var gap = FP(unsafe_from_address=Int(ga.unsafe_ptr()))
            var gdp = FP(unsafe_from_address=Int(gd.unsafe_ptr()))
            var gip = FP(unsafe_from_address=Int(gi.unsafe_ptr()))
            var b32p = FP(unsafe_from_address=Int(b32.unsafe_ptr()))
            for t in range(mm):
                svgp_b32_sigma_item(t, kuup, b32p, gap, gdp, m, noise, jitter)
            for j in range(m):
                for i in range(j, m):
                    svgp_b32_chol_item(i, gap, gdp, gip, j, m)
            trusted = svgp_b32_trusted(gap, gdp, gip, m)
            _ = ga^
            _ = gd^
            _ = gi^
        if trusted:
            for t in range(mm):
                bhb[t] = b32[t]
                blb[t] = Float32(0)
        else:
            g0 = 0
            while g0 < n:
                var grows = min(tile, n - g0)
                var kt = kfp.unsafe_offset(g0 * m)

                def gb(t: Int) {imm kt, imm bhp, imm blp, imm grows, imm m}:
                    matmul_tn_acc_ff_item(t, kt, kt, bhp, blp, grows, m, m)
                _cells(gb, mm, mm * grows)
                g0 += grows
        _ = kf^
        _ = b32^
    var r0 = n if IDN_SVGP_B_FP32_GATED else 0
    while r0 < n:
        var rows = min(tile, n - r0)
        _scaled_rbf_rows(FP(unsafe_from_address=x).unsafe_offset(r0 * d), zp, kp, ksp, rows, m, d, gamma, variance)
        var yp = FP(unsafe_from_address=y).unsafe_offset(r0)

        def bb(t: Int) {imm ksp, imm bhp, imm blp, imm rows, imm m}:
            matmul_tn_acc_ff_item(t, ksp, ksp, bhp, blp, rows, m, m)
        _cells(bb, mm, mm * rows)
        for t in range(m):
            matmul_tn_acc_ff_item(t, ksp, yp, vhp, vlp, rows, m, 1)
        r0 += rows
    svgp_ff_solve(kuup, bhp, blp, vhp, vlp, FP(unsafe_from_address=y),
                  FP(unsafe_from_address=alpha), FP(unsafe_from_address=cmat), FP(unsafe_from_address=qmu),
                  FP(unsafe_from_address=qsqrt), FP(unsafe_from_address=info), m, n, noise, jitter, kdiag)
    _ = kb^
    _ = ksb^
    _ = kuub^
    _ = bhb^
    _ = blb^
    _ = vhb^
    _ = vlb^


def op_svgp_predict(
    q: Int, z: Int, alpha: Int, cmat: Int, mean: Int, var_: Int,
    n: Int, m: Int, d: Int, gamma: Float32, variance: Float32, kdiag: Float32,
) raises:
    var tr = _tile_rows(n, m)
    var kb = List[Float32](length=max(tr * m, 1), fill=Float32(0))
    var ksb = List[Float32](length=max(tr * m, 1), fill=Float32(0))
    var kp = FP(unsafe_from_address=Int(kb.unsafe_ptr()))
    var ksp = FP(unsafe_from_address=Int(ksb.unsafe_ptr()))
    var cp = FP(unsafe_from_address=cmat)
    var r0 = 0
    while r0 < n:
        var rows = min(tr, n - r0)
        _scaled_rbf_rows(FP(unsafe_from_address=q).unsafe_offset(r0 * d), FP(unsafe_from_address=z), kp, ksp, rows, m, d, gamma,
                         variance)
        _matmul_rows(ksp, FP(unsafe_from_address=alpha), FP(unsafe_from_address=mean).unsafe_offset(r0), rows, m, 1)
        var vp = FP(unsafe_from_address=var_).unsafe_offset(r0)

        def vv(t: Int) {imm ksp, imm cp, imm vp, imm rows, imm m, imm kdiag}:
            svgp_var_item(t, ksp, cp, vp, rows, m, kdiag)
        _cells(vv, rows, rows * m * m)
        r0 += rows
    _ = kb^
    _ = ksb^


from x_neighbors.lp_knn import (
    lp_knn_finite, lp_knn_graph_admit, lp_knn_graph_refuse, lp_knn_product_item, lp_knn_row_item, lp_knn_scale_item,
)
from core.host_column import host_items as _host_items


def op_lp_knn_graph(idx: Int, cols: Int, vals: Int, n: Int, m: Int, k: Int, variant: Int) raises:
    """The compact graph's two steps, one item a row, across the cores."""
    lp_knn_graph_admit(n, m, variant)
    var counted = List[Int32](length=max(m, 1) if variant == 1 else 1, fill=Int32(0))
    var flag = List[Int32](length=1, fill=Int32(0))
    var p_idx = IP(unsafe_from_address=idx)
    var p_cols = IP(unsafe_from_address=cols)
    var p_vals = FP(unsafe_from_address=vals)
    var p_deg = IP(unsafe_from_address=Int(counted.unsafe_ptr()))
    var p_flag = IP(unsafe_from_address=Int(flag.unsafe_ptr()))

    def _row(t: Int) {imm p_idx, imm p_cols, imm p_vals, imm p_deg, imm p_flag, imm m, imm k, imm variant}:
        lp_knn_row_item(t, p_idx, p_cols, p_vals, p_deg, p_flag, m, k, variant)
    _host_items(_row, n, n * k * k)
    lp_knn_graph_refuse(p_flag.unsafe_load(0))
    if variant == 1:
        def _scale(t: Int) {imm p_cols, imm p_vals, imm p_deg, imm k}:
            lp_knn_scale_item(t, p_cols, p_vals, p_deg, k)
        _host_items(_scale, n, n * k)
    _ = len(counted) + len(flag)  # read through their addresses above


def op_lp_knn_product(cols: Int, vals: Int, x: Int, res: Int, n: Int, m: Int, k: Int, c: Int) raises:
    var px = FP(unsafe_from_address=x)
    var p_cols = IP(unsafe_from_address=cols)
    var p_vals = FP(unsafe_from_address=vals)
    var p_res = FP(unsafe_from_address=res)
    var finite = lp_knn_finite(px, m * c)

    def _cell(t: Int) {imm p_cols, imm p_vals, imm px, imm p_res, imm n, imm m, imm k, imm c, imm finite}:
        lp_knn_product_item(t, p_cols, p_vals, px, p_res, n, m, k, c, finite)
    _host_items(_cell, n * c, n * c * (k if finite else m))


from x_neighbors.items import XN_NC_IDN_CHUNKED, XN_NC_CHUNK_ROWS, _add as _nc_add, _sub as _nc_sub
from checks.numerics import (
    ftz as _nc_ftz, identical_div as _nc_div, identical_sqrt as _nc_sqrt, identical_mul_add as _nc_fma,
)


def _nc_stats_chunked(f: Int, x: FP, lab: IP, cent: FP, std: FP, dsc: FP, n: Int, d: Int, n_classes: Int):
    """Feature f's statistics in the device's chunked order (lane/fam-neighbors,
    XN_NC_IDN_CHUNKED; x_neighbors/iter_device.mojo `nc_means_part_kernel`,
    `nc_means_red_kernel`, `nc_std_part_kernel`, `nc_std_red_kernel`): every
    chain's rows ascending inside a chunk of XN_NC_CHUNK_ROWS, then the chunk
    partials ascending."""
    var nch = (n + XN_NC_CHUNK_ROWS - 1) // XN_NC_CHUNK_ROWS
    for g in range(n_classes + 1):
        var a = Float32(0)
        var m = Float32(0)
        for ch in range(nch):
            var lo = ch * XN_NC_CHUNK_ROWS
            var hi = min(n, lo + XN_NC_CHUNK_ROWS)
            var pa = Float32(0)
            var pc = 0
            for i in range(lo, hi):
                if g >= n_classes or Int(lab.unsafe_load(i)) == g:
                    pa = _nc_add(pa, x.unsafe_load(i * d + f))
                    pc += 1
            a = _nc_add(a, pa)
            m = _nc_add(m, Float32(pc))
        if g < n_classes:
            if m > 0:
                cent.unsafe_store(g * d + f, _nc_ftz(_nc_div(a, m)))
            else:
                cent.unsafe_store(g * d + f, Float32(0))
        else:
            dsc.unsafe_store(f, _nc_ftz(_nc_div(a, Float32(n))))
    var ss = Float32(0)
    for ch in range(nch):
        var lo = ch * XN_NC_CHUNK_ROWS
        var hi = min(n, lo + XN_NC_CHUNK_ROWS)
        var ps = Float32(0)
        for i in range(lo, hi):
            var df = _nc_sub(x.unsafe_load(i * d + f), cent.unsafe_load(Int(lab.unsafe_load(i)) * d + f))
            ps = _nc_ftz(_nc_fma(df, df, ps))
        ss = _nc_add(ss, ps)
    var dof = n - n_classes
    if dof > 0:
        std.unsafe_store(f, _nc_ftz(_nc_sqrt(_nc_ftz(_nc_div(ss, Float32(dof))))))
    else:
        std.unsafe_store(f, Float32(0))


def op_nc_stats(x: Int, lab: Int, nk: Int, cent: Int, std: Int, dsc: Int, n: Int, d: Int, n_classes: Int,
                status: Int = 0) raises:
    """nc_stats_item over the features (what the generated op ran); the
    device's chunked fold when XN_NC_IDN_CHUNKED and n > XN_NC_CHUNK_ROWS."""
    if not xn_host_status(x, n * d, status):
        return
    var xp = FP(unsafe_from_address=x)
    var lp = IP(unsafe_from_address=lab)
    var kp = FP(unsafe_from_address=nk)
    var cp = FP(unsafe_from_address=cent)
    var sp = FP(unsafe_from_address=std)
    var dp = FP(unsafe_from_address=dsc)
    var chunked = False
    comptime if XN_NC_IDN_CHUNKED:
        chunked = n > XN_NC_CHUNK_ROWS
    for t in range(d):
        if chunked:
            _nc_stats_chunked(t, xp, lp, cp, sp, dp, n, d, n_classes)
        else:
            nc_stats_item(t, xp, lp, kp, cp, sp, dp, n, d, n_classes)


def op_lp_iterate_knn(
    cols: Int, vals: Int, ld: Int, ystatic: Int, unlabeled: Int, info: Int,
    n: Int, k: Int, c: Int, max_iter: Int, variant: Int, tol_hi: Int, tol_lo: Int, alpha: Float32,
) raises:
    """The CPU column of the resident kNN-graph loop: the loop the binding
    door ran on a host binary (bindings/neighbors_semi_native_door.mojo `_lp_fit`,
    one `xn_*` crossing per op per iteration), now inside one call. Each
    iteration runs the same host ops in the same order with the same words:
    `op_absdiff_sum` (the part / fin fold items), the float64 compare of
    that float32 sum with float(tol), `op_lp_knn_product`, then
    `op_lp_clamp` / `op_ls_clamp`, so the
    distributions, n_iter_ and the stop are the same bits as the door's
    loop. Lane ne3-g-svc-gp-neighbors (row N303): before, this column
    folded the stopping sum with the serial `absdiff_sum_item`, which is
    not the door's fold."""
    var tol = bitcast[DType.float64]((UInt64(tol_hi) << UInt64(32)) | UInt64(tol_lo))
    var nc = n * c
    var cur = List[Float32](length=nc if nc > 0 else 1, fill=Float32(0))
    var prev = List[Float32](length=nc if nc > 0 else 1, fill=Float32(0))
    var nxt = List[Float32](length=nc if nc > 0 else 1, fill=Float32(0))
    var hs = List[Float32](length=1, fill=Float32(0))
    var a_cur = Int(cur.unsafe_ptr())
    var a_prev = Int(prev.unsafe_ptr())
    var a_nxt = Int(nxt.unsafe_ptr())
    var a_hs = Int(hs.unsafe_ptr())
    if nc > 0:
        unsafe_memcpy(dest=FP(unsafe_from_address=a_cur), src=FP(unsafe_from_address=ld), count=nc)
    var n_iter = 0
    var converged = False
    var loop_start = fit_loop_start()
    for it in range(max_iter):  # driver-loop: over propagation iterations (each depends on the last)
        n_iter = it
        _host_absdiff_sum(a_cur, a_prev, a_hs, nc)
        if Float64(FP(unsafe_from_address=a_hs).unsafe_load(0)) < tol:
            converged = True
            break
        if nc > 0:
            unsafe_memcpy(dest=FP(unsafe_from_address=a_prev), src=FP(unsafe_from_address=a_cur), count=nc)
        op_lp_knn_product(cols, vals, a_cur, a_nxt, n, n, k, c)
        if variant == 0:
            _host_lp_clamp(a_nxt, ystatic, unlabeled, a_cur, n, c)
        else:
            _host_ls_clamp(a_nxt, ystatic, a_cur, nc, alpha)
    if not converged:
        n_iter += 1
    var loop = fit_loop_stop(loop_start, n_iter)
    if nc > 0:
        unsafe_memcpy(dest=FP(unsafe_from_address=ld), src=FP(unsafe_from_address=a_cur), count=nc)
    var inf = IP(unsafe_from_address=info)
    inf.unsafe_store(0, Int32(n_iter))
    inf.unsafe_store(1, Int32(1 if converged else 0))
    xn_loop_words_store(info, loop)
    _ = cur^
    _ = prev^
    _ = nxt^
    _ = hs^


# TOMBSTONE: x_neighbors_lp_fast_resident (dead export: always 1, the resident kNN-graph loop is the only path) deleted 2026-11-09 by lane/n3b-sgd-on-program-fit; code recoverable at 5b5490960d.
# Restore: git apply -3 experiments/removed/N3B_SGD_HOST_EPOCH_LOOPS.patch
