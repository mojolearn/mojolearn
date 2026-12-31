# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The GPU column of the neighbors family's typed entry: the names of its operations' bodies and the published entry.
# The requests are read in native_descriptor_ops.mojo, on both columns; native_descriptor_host.mojo is the CPU twin.
from core.native_descriptor_abi import NativeDescriptorError
from core.device_work_lock import DeviceWorkHold, device_work_entry, device_work_entry_root0
from x_neighbors.fp_dev import fp_on_plan_device
from x_neighbors.native_descriptor_aux_device import xn_aux_execute
from x_neighbors.native_descriptor_ops import XnColumn, xn_native_body
from x_neighbors.device_ops import (
    op_absdiff_sum, op_achi2, op_col_degree, op_colsum, op_graph_symmetry, op_kernel, op_knn_drop_self, op_knn_impute, op_knn_select,
    op_kpca_alpha_scale, op_kpca_center, op_l1dist, op_lof_lrd, op_lof_score, op_log_softmax, op_lp_clamp, op_ls_clamp,
    op_ls_laplacian_deg, op_matmul, op_nc_decision, op_nc_med_std, op_nc_median, op_nc_shrink, op_nc_shrink_d,
    op_nc_std, op_p2m_class_counts, op_p2m_const_cols, op_p2m_fill, op_p2m_iota, op_p2m_lp_labels, op_p2m_mask_value,
    op_p2m_nan_indicator, op_p2m_relabel, op_p2m_row_sort, op_p2m_sign_label, op_p2m_transpose, op_p2m_transpose_i,
    op_p2m_zero_cols, op_pos_compact, op_row_all_zero, op_row_argmax, op_row_normalize, op_rowsum, op_scale_div,
    op_skew_transform, op_softmax, op_softmax64, op_sqdist, op_svgp_var, op_take_cols, op_take_rows, op_unary,
    op_variance,
)
from x_neighbors.iter_device import (
    op_cc_iterate, op_cc_iterate_csr, op_kernel_matmul, op_knn_impute_tiled, op_knn_sq_tiled, op_kpca_transform,
    op_lp_iterate, op_lp_iterate_knn, op_lp_knn_graph, op_lp_knn_product, op_nan_cells, op_nc_stats, op_pcs_resident,
    op_pr_iterate_sparse, op_svgp_fit_ff, op_svgp_predict,
)
from x_neighbors.ocsvm_dev import op_ocsvm
from x_neighbors.graph_dev import op_louvain, op_pr_csr, op_louvain_csr
from x_neighbors.pool_dev import op_pool_cols


struct _Column(XnColumn):
    """The GPU's bodies of native_descriptor_ops.mojo's operations."""

    @staticmethod
    @always_inline
    def sqdist(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int, status: Int) raises:
        op_sqdist(x, y, res, n, m, d, status)

    @staticmethod
    @always_inline
    def l1dist(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int) raises:
        op_l1dist(x, y, res, n, m, d)

    @staticmethod
    @always_inline
    def kernel(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int, kind: Int, gamma: Float32, coef0: Float32,
               degree: Int, status: Int) raises:
        op_kernel(x, y, res, n, m, d, kind, gamma, coef0, degree, status)

    @staticmethod
    @always_inline
    def matmul(a: Int, b: Int, res: Int, n: Int, k: Int, m: Int) raises:
        op_matmul(a, b, res, n, k, m)

    @staticmethod
    @always_inline
    def rowsum(a: Int, res: Int, n: Int, m: Int) raises:
        op_rowsum(a, res, n, m)

    @staticmethod
    @always_inline
    def colsum(a: Int, res: Int, n: Int, m: Int) raises:
        op_colsum(a, res, n, m)

    @staticmethod
    @always_inline
    def unary(x: Int, res: Int, count: Int, op: Int, a: Float32, b: Float32) raises:
        op_unary(x, res, count, op, a, b)

    @staticmethod
    @always_inline
    def knn_select(dmat: Int, dist: Int, idx: Int, n: Int, m: Int, k: Int, exclude_self: Int) raises:
        op_knn_select(dmat, dist, idx, n, m, k, exclude_self)

    @staticmethod
    @always_inline
    def take_rows(src: Int, rows: Int, res: Int, n_out: Int, d: Int, n_src: Int) raises:
        op_take_rows(src, rows, res, n_out, d, n_src)

    @staticmethod
    @always_inline
    def take_cols(src: Int, cols: Int, res: Int, n: Int, src_c: Int, c: Int) raises:
        op_take_cols(src, cols, res, n, src_c, c)

    @staticmethod
    @always_inline
    def variance(x: Int, res: Int, count: Int) raises:
        op_variance(x, res, count)

    @staticmethod
    @always_inline
    def lof_lrd(dist: Int, idx: Int, fit_dist: Int, lrd: Int, k: Int, n: Int, n_fit: Int) raises:
        op_lof_lrd(dist, idx, fit_dist, lrd, k, n, n_fit)

    @staticmethod
    @always_inline
    def lof_score(idx: Int, fit_lrd: Int, lrd: Int, score: Int, k: Int, n: Int, n_fit: Int) raises:
        op_lof_score(idx, fit_lrd, lrd, score, k, n, n_fit)

    @staticmethod
    @always_inline
    def kpca_center(k: Int, fit_cols: Int, pred_rows: Int, fit_all: Int, res: Int, n: Int, m: Int) raises:
        op_kpca_center(k, fit_cols, pred_rows, fit_all, res, n, m)

    @staticmethod
    @always_inline
    def scale_div(x: Int, res: Int, count: Int, s: Float32) raises:
        op_scale_div(x, res, count, s)

    @staticmethod
    @always_inline
    def kpca_alpha_scale(v: Int, w: Int, res: Int, n: Int, c: Int, divide: Int) raises:
        op_kpca_alpha_scale(v, w, res, n, c, divide)

    @staticmethod
    @always_inline
    def nc_std(x: Int, lab: Int, cent: Int, std: Int, n: Int, d: Int, n_classes: Int, status: Int) raises:
        op_nc_std(x, lab, cent, std, n, d, n_classes, status)

    @staticmethod
    @always_inline
    def nc_shrink_d(dsc: Int, cent: Int, nk: Int, std: Int, res: Int, devs: Int, n: Int, d: Int, n_classes: Int,
                    do_shrink: Int, med: Float32, shrink: Float32) raises:
        op_nc_shrink_d(dsc, cent, nk, std, res, devs, n, d, n_classes, do_shrink, med, shrink)

    @staticmethod
    @always_inline
    def nc_shrink(x: Int, cent: Int, nk: Int, std: Int, res: Int, devs: Int, n: Int, d: Int, n_classes: Int,
                  do_shrink: Int, med: Float32, shrink: Float32) raises:
        op_nc_shrink(x, cent, nk, std, res, devs, n, d, n_classes, do_shrink, med, shrink)

    @staticmethod
    @always_inline
    def nc_decision(q: Int, cent: Int, std: Int, prior: Int, res: Int, n: Int, d: Int, n_classes: Int,
                    status: Int) raises:
        op_nc_decision(q, cent, std, prior, res, n, d, n_classes, status)

    @staticmethod
    @always_inline
    def softmax(x: Int, res: Int, n: Int, c: Int) raises:
        op_softmax(x, res, n, c)

    @staticmethod
    @always_inline
    def softmax64(x: Int, res: Int, n: Int, c: Int) raises:
        op_softmax64(x, res, n, c)

    @staticmethod
    @always_inline
    def log_softmax(x: Int, res: Int, n: Int, c: Int) raises:
        op_log_softmax(x, res, n, c)

    @staticmethod
    @always_inline
    def achi2(x: Int, res: Int, n: Int, d: Int, steps: Int, interval: Float32) raises:
        op_achi2(x, res, n, d, steps, interval)

    @staticmethod
    @always_inline
    def skew_transform(lx: Int, w: Int, off: Int, res: Int, n: Int, d: Int, nc: Int) raises:
        op_skew_transform(lx, w, off, res, n, d, nc)

    @staticmethod
    @always_inline
    def absdiff_sum(a: Int, b: Int, res: Int, count: Int) raises:
        op_absdiff_sum(a, b, res, count)

    @staticmethod
    @always_inline
    def row_normalize(a: Int, res: Int, n: Int, m: Int) raises:
        op_row_normalize(a, res, n, m)

    @staticmethod
    @always_inline
    def lp_clamp(ld: Int, ystatic: Int, unlabeled: Int, res: Int, n: Int, c: Int) raises:
        op_lp_clamp(ld, ystatic, unlabeled, res, n, c)

    @staticmethod
    @always_inline
    def ls_clamp(ld: Int, ystatic: Int, res: Int, count: Int, alpha: Float32) raises:
        op_ls_clamp(ld, ystatic, res, count, alpha)

    @staticmethod
    @always_inline
    def knn_impute(x: Int, fx: Int, res: Int, n: Int, m: Int, d: Int, k: Int, weights: Int) raises:
        op_knn_impute(x, fx, res, n, m, d, k, weights)

    @staticmethod
    @always_inline
    def col_degree(a: Int, res: Int, n: Int) raises:
        op_col_degree(a, res, n)

    @staticmethod
    @always_inline
    def ls_laplacian_deg(a: Int, deg: Int, res: Int, n: Int) raises:
        op_ls_laplacian_deg(a, deg, res, n)

    @staticmethod
    @always_inline
    def row_all_zero(a: Int, res: Int, n: Int, m: Int) raises:
        op_row_all_zero(a, res, n, m)

    @staticmethod
    @always_inline
    def graph_symmetry(a: Int, flags: Int, n: Int) raises:
        op_graph_symmetry(a, flags, n)

    @staticmethod
    @always_inline
    def svgp_var(ksu: Int, cmat: Int, res: Int, n: Int, m: Int, kdiag: Float32) raises:
        op_svgp_var(ksu, cmat, res, n, m, kdiag)

    @staticmethod
    @always_inline
    def nc_median(x: Int, lab: Int, start: Int, cent: Int, n: Int, d: Int, n_classes: Int, p: Int,
                  n_steps: Int) raises:
        op_nc_median(x, lab, start, cent, n, d, n_classes, p, n_steps)

    @staticmethod
    @always_inline
    def row_argmax(a: Int, res: Int, n: Int, m: Int) raises:
        op_row_argmax(a, res, n, m)

    @staticmethod
    @always_inline
    def nc_med_std(std: Int, res: Int, d: Int, p: Int, n_steps: Int) raises:
        op_nc_med_std(std, res, d, p, n_steps)

    @staticmethod
    @always_inline
    def pos_compact(w: Int, rows: Int, vals: Int, info: Int, n: Int) raises:
        op_pos_compact(w, rows, vals, info, n)

    @staticmethod
    @always_inline
    def p2m_mask_value(x: Int, res: Int, count: Int, want: Float32) raises:
        op_p2m_mask_value(x, res, count, want)

    @staticmethod
    @always_inline
    def p2m_zero_cols(x: Int, flags: Int, res: Int, n: Int, d: Int) raises:
        op_p2m_zero_cols(x, flags, res, n, d)

    @staticmethod
    @always_inline
    def p2m_nan_indicator(src: Int, cur: Int, cols: Int, res: Int, n: Int, d: Int, c: Int, q: Int) raises:
        op_p2m_nan_indicator(src, cur, cols, res, n, d, c, q)

    @staticmethod
    @always_inline
    def p2m_sign_label(x: Int, res: Int, count: Int, mode: Int, thr: Float32) raises:
        op_p2m_sign_label(x, res, count, mode, thr)

    @staticmethod
    @always_inline
    def p2m_relabel(lab: Int, res: Int, info: Int, n: Int) raises:
        op_p2m_relabel(lab, res, info, n)

    @staticmethod
    @always_inline
    def p2m_class_counts(lab: Int, nk: Int, info: Int, n: Int, n_classes: Int) raises:
        op_p2m_class_counts(lab, nk, info, n, n_classes)

    @staticmethod
    @always_inline
    def p2m_const_cols(x: Int, flag: Int, n: Int, d: Int) raises:
        op_p2m_const_cols(x, flag, n, d)

    @staticmethod
    @always_inline
    def p2m_lp_labels(codes: Int, ld: Int, ys: Int, unl: Int, n: Int, c: Int, skip: Int, a: Float32) raises:
        op_p2m_lp_labels(codes, ld, ys, unl, n, c, skip, a)

    @staticmethod
    @always_inline
    def p2m_fill(res: Int, count: Int, value: Float32) raises:
        op_p2m_fill(res, count, value)

    @staticmethod
    @always_inline
    def p2m_iota(res: Int, count: Int, step: Int) raises:
        op_p2m_iota(res, count, step)

    @staticmethod
    @always_inline
    def p2m_transpose(src: Int, res: Int, r: Int, c: Int) raises:
        op_p2m_transpose(src, res, r, c)

    @staticmethod
    @always_inline
    def p2m_transpose_i(src: Int, res: Int, r: Int, c: Int) raises:
        op_p2m_transpose_i(src, res, r, c)

    @staticmethod
    @always_inline
    def p2m_row_sort(indptr: Int, cols: Int, dists: Int, out_cols: Int, out_d: Int, nq: Int, nnz: Int, p: Int,
                     n_steps: Int) raises:
        op_p2m_row_sort(indptr, cols, dists, out_cols, out_d, nq, nnz, p, n_steps)

    @staticmethod
    @always_inline
    def nc_stats(x: Int, lab: Int, nk: Int, cent: Int, std: Int, dsc: Int, n: Int, d: Int, n_classes: Int,
                 status: Int) raises:
        op_nc_stats(x, lab, nk, cent, std, dsc, n, d, n_classes, status)

    @staticmethod
    @always_inline
    def lp_knn_graph(idx: Int, cols: Int, vals: Int, n: Int, m: Int, k: Int, variant: Int) raises:
        op_lp_knn_graph(idx, cols, vals, n, m, k, variant)

    @staticmethod
    @always_inline
    def lp_knn_product(cols: Int, vals: Int, x: Int, res: Int, n: Int, m: Int, k: Int, c: Int) raises:
        op_lp_knn_product(cols, vals, x, res, n, m, k, c)

    @staticmethod
    @always_inline
    def lp_iterate(g: Int, ld: Int, ystatic: Int, unlabeled: Int, info: Int, n: Int, c: Int, max_iter: Int,
                   variant: Int, tol_hi: Int, tol_lo: Int, alpha: Float32) raises:
        op_lp_iterate(g, ld, ystatic, unlabeled, info, n, c, max_iter, variant, tol_hi, tol_lo, alpha)

    @staticmethod
    @always_inline
    def pr_iterate_sparse(a: Int, x: Int, p: Int, dw: Int, info: Int, n: Int, max_iter: Int, thr_hi: Int, thr_lo: Int,
                          binary: Int, alpha: Float32, history: Int) raises:
        op_pr_iterate_sparse(a, x, p, dw, info, n, max_iter, thr_hi, thr_lo, binary, alpha, history)

    @staticmethod
    @always_inline
    def pcs_resident(x: Int, hidx: Int, hbit: Int, res: Int, n: Int, d_in: Int, nf: Int, nc: Int, degree: Int,
                     gamma: Float32, coef0: Float32) raises:
        op_pcs_resident(x, hidx, hbit, res, n, d_in, nf, nc, degree, gamma, coef0)

    @staticmethod
    @always_inline
    def knn_sq_tiled(x: Int, y: Int, dist: Int, idx: Int, n: Int, m: Int, d: Int, k: Int, exclude_self: Int,
                     status: Int) raises:
        op_knn_sq_tiled(x, y, dist, idx, n, m, d, k, exclude_self, status)

    @staticmethod
    @always_inline
    def knn_impute_tiled(cells: Int, x: Int, fx: Int, res: Int, n: Int, m: Int, d: Int, k: Int, weights: Int,
                         nc: Int) raises:
        op_knn_impute_tiled(cells, x, fx, res, n, m, d, k, weights, nc)

    @staticmethod
    @always_inline
    def cc_iterate(a: Int, lab: Int, info: Int, n: Int, scope_block: Int) raises:
        op_cc_iterate(a, lab, info, n, scope_block)

    @staticmethod
    @always_inline
    def cc_iterate_csr(indptr: Int, indices: Int, lab: Int, info: Int, n: Int, nnz: Int) raises:
        op_cc_iterate_csr(indptr, indices, lab, info, n, nnz)

    @staticmethod
    @always_inline
    def nan_cells(x: Int, cells: Int, colmiss: Int, info: Int, n: Int, d: Int, colmiss_only: Int) raises:
        op_nan_cells(x, cells, colmiss, info, n, d, colmiss_only)

    @staticmethod
    @always_inline
    def kpca_transform(q: Int, fitx: Int, fit_cols: Int, fit_all: Int, alphas: Int, res: Int, nq: Int, nf: Int, d: Int,
                       c: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32, s: Float32) raises:
        op_kpca_transform(q, fitx, fit_cols, fit_all, alphas, res, nq, nf, d, c, kind, degree, gamma, coef0, s)

    @staticmethod
    @always_inline
    def kernel_matmul(q: Int, y: Int, w: Int, res: Int, n: Int, m: Int, d: Int, c: Int, kind: Int, degree: Int,
                      gamma: Float32, coef0: Float32) raises:
        op_kernel_matmul(q, y, w, res, n, m, d, c, kind, degree, gamma, coef0)

    @staticmethod
    @always_inline
    def svgp_fit_ff(x: Int, z: Int, y: Int, alpha: Int, cmat: Int, qmu: Int, qsqrt: Int, info: Int, n: Int, m: Int,
                    d: Int, gamma: Float32, variance: Float32, noise: Float32, jitter: Float32,
                    kdiag: Float32) raises:
        op_svgp_fit_ff(x, z, y, alpha, cmat, qmu, qsqrt, info, n, m, d, gamma, variance, noise, jitter, kdiag)

    @staticmethod
    @always_inline
    def svgp_predict(q: Int, z: Int, alpha: Int, cmat: Int, mean: Int, var_: Int, n: Int, m: Int, d: Int,
                     gamma: Float32, variance: Float32, kdiag: Float32) raises:
        op_svgp_predict(q, z, alpha, cmat, mean, var_, n, m, d, gamma, variance, kdiag)

    @staticmethod
    @always_inline
    def lp_iterate_knn(cols: Int, vals: Int, ld: Int, ystatic: Int, unlabeled: Int, info: Int, n: Int, k: Int, c: Int,
                       max_iter: Int, variant: Int, tol_hi: Int, tol_lo: Int, alpha: Float32) raises:
        op_lp_iterate_knn(cols, vals, ld, ystatic, unlabeled, info, n, k, c, max_iter, variant, tol_hi, tol_lo, alpha)

    @staticmethod
    @always_inline
    def ocsvm(q: Int, cv: Int, alpha: Int, info: Int, iters: Int, n: Int, eps: Float32, max_iter: Int) raises:
        op_ocsvm(q, cv, alpha, info, iters, n, eps, max_iter)

    @staticmethod
    @always_inline
    def louvain(a: Int, labels: Int, info: Int, n: Int, max_level: Int, resolution: Float32, threshold: Float32,
                history: Int) raises:
        op_louvain(a, labels, info, n, max_level, resolution, threshold, history)

    @staticmethod
    @always_inline
    def pr_csr(indptr: Int, indices: Int, vals: Int, x: Int, p: Int, dw: Int, info: Int, n: Int, nnz: Int,
               has_vals: Int, max_iter: Int, thr_hi: Int, thr_lo: Int, binary: Int, x_uniform: Int, p_uniform: Int,
               dw_uniform: Int, alpha: Float32, history: Int) raises:
        op_pr_csr(indptr, indices, vals, x, p, dw, info, n, nnz, has_vals, max_iter, thr_hi, thr_lo, binary, x_uniform,
                  p_uniform, dw_uniform, alpha, history)

    @staticmethod
    @always_inline
    def louvain_csr(indptr: Int, indices: Int, vals: Int, labels: Int, info: Int, n: Int, nnz: Int, has_vals: Int,
                    max_level: Int, resolution: Float32, threshold: Float32, history: Int, asym: Int) raises:
        op_louvain_csr(indptr, indices, vals, labels, info, n, nnz, has_vals, max_level, resolution, threshold,
                       history, asym)

    @staticmethod
    @always_inline
    def pool_cols(src: Int, order: Int, starts: Int, res: Int, n: Int, d: Int, k: Int, func: Int) raises:
        op_pool_cols(src, order, starts, res, n, d, k, func)

    @staticmethod
    @always_inline
    def knn_drop_self(ids: Int, dist: Int, res_ids: Int, res_dist: Int, n: Int, k: Int) raises:
        op_knn_drop_self(ids, dist, res_ids, res_dist, n, k)

    @staticmethod
    @always_inline
    def aux(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
        return xn_aux_execute(op, a, p, f)


def xn_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (audit-device-lock, core/device_work_lock.mojo): the published GPU entry (the
    x_neighbors member's route and the C library's) holds the device's lock around its body, for every adapter;
    the body touches no Python. The lock of device 0, where this family's context is, or for a fingerprint operation of host
    words the one of the device it runs on (lane w1142: x_neighbors/fp_dev.mojo WHERE THEY RUN), so that the blocks of a
    search over several devices do not wait for one another. Two compares a call."""
    var hold = DeviceWorkHold(device_work_entry() if fp_on_plan_device(op, aa, na) else device_work_entry_root0())
    var status = xn_native_body[_Column](op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status
