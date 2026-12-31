# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The neighbors family's typed operations: one request read, refused and handed to its operation the same way on both
columns (lane w1078, 2026-12-28, row C11: native_descriptor_device.mojo and native_descriptor_host.mojo each held the
98 readers and the dispatch). A column names its operations once, as an `XnColumn` whose methods are inlined; the choice
is made at compile time, so an operation costs what it cost. The words are read in the order of the call's arguments: addresses, sizes, scalars.
No device import, no state."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from checks.numerics import GLOBAL_NUMERIC_MODE
from x_neighbors.descriptor_words import xn_schema, xn_min_ints
from x_neighbors.proba64_nc import NC_PROBA64


trait XnColumn:
    """One column's bodies of the operations (device_ops.mojo and its siblings, or host_ops.mojo and its)."""

    @staticmethod
    def sqdist(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int, status: Int) raises:
        ...

    @staticmethod
    def l1dist(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int) raises:
        ...

    @staticmethod
    def kernel(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int, kind: Int, gamma: Float32, coef0: Float32,
               degree: Int, status: Int) raises:
        ...

    @staticmethod
    def matmul(a: Int, b: Int, res: Int, n: Int, k: Int, m: Int) raises:
        ...

    @staticmethod
    def rowsum(a: Int, res: Int, n: Int, m: Int) raises:
        ...

    @staticmethod
    def colsum(a: Int, res: Int, n: Int, m: Int) raises:
        ...

    @staticmethod
    def unary(x: Int, res: Int, count: Int, op: Int, a: Float32, b: Float32) raises:
        ...

    @staticmethod
    def knn_select(dmat: Int, dist: Int, idx: Int, n: Int, m: Int, k: Int, exclude_self: Int) raises:
        ...

    @staticmethod
    def take_rows(src: Int, rows: Int, res: Int, n_out: Int, d: Int, n_src: Int) raises:
        ...

    @staticmethod
    def take_cols(src: Int, cols: Int, res: Int, n: Int, src_c: Int, c: Int) raises:
        ...

    @staticmethod
    def variance(x: Int, res: Int, count: Int) raises:
        ...

    @staticmethod
    def lof_lrd(dist: Int, idx: Int, fit_dist: Int, lrd: Int, k: Int, n: Int, n_fit: Int) raises:
        ...

    @staticmethod
    def lof_score(idx: Int, fit_lrd: Int, lrd: Int, score: Int, k: Int, n: Int, n_fit: Int) raises:
        ...

    @staticmethod
    def kpca_center(k: Int, fit_cols: Int, pred_rows: Int, fit_all: Int, res: Int, n: Int, m: Int) raises:
        ...

    @staticmethod
    def scale_div(x: Int, res: Int, count: Int, s: Float32) raises:
        ...

    @staticmethod
    def kpca_alpha_scale(v: Int, w: Int, res: Int, n: Int, c: Int, divide: Int) raises:
        ...

    @staticmethod
    def nc_std(x: Int, lab: Int, cent: Int, std: Int, n: Int, d: Int, n_classes: Int, status: Int) raises:
        ...

    @staticmethod
    def nc_shrink_d(dsc: Int, cent: Int, nk: Int, std: Int, res: Int, devs: Int, n: Int, d: Int, n_classes: Int,
                    do_shrink: Int, med: Float32, shrink: Float32) raises:
        ...

    @staticmethod
    def nc_shrink(x: Int, cent: Int, nk: Int, std: Int, res: Int, devs: Int, n: Int, d: Int, n_classes: Int,
                  do_shrink: Int, med: Float32, shrink: Float32) raises:
        ...

    @staticmethod
    def nc_decision(q: Int, cent: Int, std: Int, prior: Int, res: Int, n: Int, d: Int, n_classes: Int,
                    status: Int) raises:
        ...

    @staticmethod
    def softmax(x: Int, res: Int, n: Int, c: Int) raises:
        ...

    @staticmethod
    def softmax64(x: Int, res: Int, n: Int, c: Int) raises:
        ...

    @staticmethod
    def log_softmax(x: Int, res: Int, n: Int, c: Int) raises:
        ...

    @staticmethod
    def achi2(x: Int, res: Int, n: Int, d: Int, steps: Int, interval: Float32) raises:
        ...

    @staticmethod
    def skew_transform(lx: Int, w: Int, off: Int, res: Int, n: Int, d: Int, nc: Int) raises:
        ...

    @staticmethod
    def absdiff_sum(a: Int, b: Int, res: Int, count: Int) raises:
        ...

    @staticmethod
    def row_normalize(a: Int, res: Int, n: Int, m: Int) raises:
        ...

    @staticmethod
    def lp_clamp(ld: Int, ystatic: Int, unlabeled: Int, res: Int, n: Int, c: Int) raises:
        ...

    @staticmethod
    def ls_clamp(ld: Int, ystatic: Int, res: Int, count: Int, alpha: Float32) raises:
        ...

    @staticmethod
    def knn_impute(x: Int, fx: Int, res: Int, n: Int, m: Int, d: Int, k: Int, weights: Int) raises:
        ...

    @staticmethod
    def col_degree(a: Int, res: Int, n: Int) raises:
        ...

    @staticmethod
    def ls_laplacian_deg(a: Int, deg: Int, res: Int, n: Int) raises:
        ...

    @staticmethod
    def row_all_zero(a: Int, res: Int, n: Int, m: Int) raises:
        ...

    @staticmethod
    def graph_symmetry(a: Int, flags: Int, n: Int) raises:
        ...

    @staticmethod
    def svgp_var(ksu: Int, cmat: Int, res: Int, n: Int, m: Int, kdiag: Float32) raises:
        ...

    @staticmethod
    def nc_median(x: Int, lab: Int, start: Int, cent: Int, n: Int, d: Int, n_classes: Int, p: Int,
                  n_steps: Int) raises:
        ...

    @staticmethod
    def row_argmax(a: Int, res: Int, n: Int, m: Int) raises:
        ...

    @staticmethod
    def nc_med_std(std: Int, res: Int, d: Int, p: Int, n_steps: Int) raises:
        ...

    @staticmethod
    def pos_compact(w: Int, rows: Int, vals: Int, info: Int, n: Int) raises:
        ...

    @staticmethod
    def p2m_mask_value(x: Int, res: Int, count: Int, want: Float32) raises:
        ...

    @staticmethod
    def p2m_zero_cols(x: Int, flags: Int, res: Int, n: Int, d: Int) raises:
        ...

    @staticmethod
    def p2m_nan_indicator(src: Int, cur: Int, cols: Int, res: Int, n: Int, d: Int, c: Int, q: Int) raises:
        ...

    @staticmethod
    def p2m_sign_label(x: Int, res: Int, count: Int, mode: Int, thr: Float32) raises:
        ...

    @staticmethod
    def p2m_relabel(lab: Int, res: Int, info: Int, n: Int) raises:
        ...

    @staticmethod
    def p2m_class_counts(lab: Int, nk: Int, info: Int, n: Int, n_classes: Int) raises:
        ...

    @staticmethod
    def p2m_const_cols(x: Int, flag: Int, n: Int, d: Int) raises:
        ...

    @staticmethod
    def p2m_lp_labels(codes: Int, ld: Int, ys: Int, unl: Int, n: Int, c: Int, skip: Int, a: Float32) raises:
        ...

    @staticmethod
    def p2m_fill(res: Int, count: Int, value: Float32) raises:
        ...

    @staticmethod
    def p2m_iota(res: Int, count: Int, step: Int) raises:
        ...

    @staticmethod
    def p2m_transpose(src: Int, res: Int, r: Int, c: Int) raises:
        ...

    @staticmethod
    def p2m_transpose_i(src: Int, res: Int, r: Int, c: Int) raises:
        ...

    @staticmethod
    def p2m_row_sort(indptr: Int, cols: Int, dists: Int, out_cols: Int, out_d: Int, nq: Int, nnz: Int, p: Int,
                     n_steps: Int) raises:
        ...

    @staticmethod
    def nc_stats(x: Int, lab: Int, nk: Int, cent: Int, std: Int, dsc: Int, n: Int, d: Int, n_classes: Int,
                 status: Int) raises:
        ...

    @staticmethod
    def lp_knn_graph(idx: Int, cols: Int, vals: Int, n: Int, m: Int, k: Int, variant: Int) raises:
        ...

    @staticmethod
    def lp_knn_product(cols: Int, vals: Int, x: Int, res: Int, n: Int, m: Int, k: Int, c: Int) raises:
        ...

    @staticmethod
    def lp_iterate(g: Int, ld: Int, ystatic: Int, unlabeled: Int, info: Int, n: Int, c: Int, max_iter: Int,
                   variant: Int, tol_hi: Int, tol_lo: Int, alpha: Float32) raises:
        ...

    @staticmethod
    def pr_iterate_sparse(a: Int, x: Int, p: Int, dw: Int, info: Int, n: Int, max_iter: Int, thr_hi: Int, thr_lo: Int,
                          binary: Int, alpha: Float32, history: Int) raises:
        ...

    @staticmethod
    def pcs_resident(x: Int, hidx: Int, hbit: Int, res: Int, n: Int, d_in: Int, nf: Int, nc: Int, degree: Int,
                     gamma: Float32, coef0: Float32) raises:
        ...

    @staticmethod
    def knn_sq_tiled(x: Int, y: Int, dist: Int, idx: Int, n: Int, m: Int, d: Int, k: Int, exclude_self: Int,
                     status: Int) raises:
        ...

    @staticmethod
    def knn_impute_tiled(cells: Int, x: Int, fx: Int, res: Int, n: Int, m: Int, d: Int, k: Int, weights: Int,
                         nc: Int) raises:
        ...

    @staticmethod
    def cc_iterate(a: Int, lab: Int, info: Int, n: Int, scope_block: Int) raises:
        ...

    @staticmethod
    def cc_iterate_csr(indptr: Int, indices: Int, lab: Int, info: Int, n: Int, nnz: Int) raises:
        ...

    @staticmethod
    def nan_cells(x: Int, cells: Int, colmiss: Int, info: Int, n: Int, d: Int, colmiss_only: Int) raises:
        """`colmiss_only` 1: the caller reads only the columns' counts, so a column may leave the cells unwritten."""
        ...

    @staticmethod
    def kpca_transform(q: Int, fitx: Int, fit_cols: Int, fit_all: Int, alphas: Int, res: Int, nq: Int, nf: Int, d: Int,
                       c: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32, s: Float32) raises:
        ...

    @staticmethod
    def kernel_matmul(q: Int, y: Int, w: Int, res: Int, n: Int, m: Int, d: Int, c: Int, kind: Int, degree: Int,
                      gamma: Float32, coef0: Float32) raises:
        ...

    @staticmethod
    def svgp_fit_ff(x: Int, z: Int, y: Int, alpha: Int, cmat: Int, qmu: Int, qsqrt: Int, info: Int, n: Int, m: Int,
                    d: Int, gamma: Float32, variance: Float32, noise: Float32, jitter: Float32,
                    kdiag: Float32) raises:
        ...

    @staticmethod
    def svgp_predict(q: Int, z: Int, alpha: Int, cmat: Int, mean: Int, var_: Int, n: Int, m: Int, d: Int,
                     gamma: Float32, variance: Float32, kdiag: Float32) raises:
        ...

    @staticmethod
    def lp_iterate_knn(cols: Int, vals: Int, ld: Int, ystatic: Int, unlabeled: Int, info: Int, n: Int, k: Int, c: Int,
                       max_iter: Int, variant: Int, tol_hi: Int, tol_lo: Int, alpha: Float32) raises:
        ...

    @staticmethod
    def ocsvm(q: Int, cv: Int, alpha: Int, info: Int, iters: Int, n: Int, eps: Float32, max_iter: Int) raises:
        ...

    @staticmethod
    def louvain(a: Int, labels: Int, info: Int, n: Int, max_level: Int, resolution: Float32, threshold: Float32,
                history: Int) raises:
        ...

    @staticmethod
    def pr_csr(indptr: Int, indices: Int, vals: Int, x: Int, p: Int, dw: Int, info: Int, n: Int, nnz: Int,
               has_vals: Int, max_iter: Int, thr_hi: Int, thr_lo: Int, binary: Int, x_uniform: Int, p_uniform: Int,
               dw_uniform: Int, alpha: Float32, history: Int) raises:
        ...

    @staticmethod
    def louvain_csr(indptr: Int, indices: Int, vals: Int, labels: Int, info: Int, n: Int, nnz: Int, has_vals: Int,
                    max_level: Int, resolution: Float32, threshold: Float32, history: Int, asym: Int) raises:
        ...

    @staticmethod
    def pool_cols(src: Int, order: Int, starts: Int, res: Int, n: Int, d: Int, k: Int, func: Int) raises:
        ...

    @staticmethod
    def knn_drop_self(ids: Int, dist: Int, res_ids: Int, res_dist: Int, n: Int, k: Int) raises:
        ...

    @staticmethod
    def aux(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
        """The auxiliary operation `op` (native_descriptor_aux_device.mojo, native_descriptor_aux_host.mojo)."""
        ...


def _a(v: List[Int], k: Int) raises -> Int:
    var x = v[k]
    if x == 0:
        raise Error("x_neighbors: null buffer address")
    return x


def _n(v: List[Int], k: Int) raises -> Int:
    var x = v[k]
    if x < 0:
        raise Error("x_neighbors: a negative size was passed")
    return x


def _o(v: List[Int], k: Int) raises -> Int:
    """An optional size word: 0 when the request ends before it."""
    return _n(v, k) if len(v) > k else 0


def _w(v: List[Int], k: Int) -> Int:
    """An optional word taken as it is (an address, a flag set): 0 when the request ends before it."""
    return v[k] if len(v) > k else 0


def _f(v: List[Float64], k: Int) raises -> Float32:
    return Float32(v[k])


def xn_operation[O: XnColumn](op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation `op` (descriptor_schema.mojo's numbers) on its addresses `a`, whole words `p` and scalars `f`."""
    if op == 0:
        O.sqdist(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2), _o(p, 3))
        return 0
    if op == 1:
        O.l1dist(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 2:
        O.kernel(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3), _f(f, 0), _f(f, 1), _n(p, 4),
                 _o(p, 5))
        return 0
    if op == 3:
        O.matmul(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 4:
        O.rowsum(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 5:
        O.colsum(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 6:
        O.unary(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1), _f(f, 0), _f(f, 1))
        return 0
    if op == 7:
        O.knn_select(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3))
        return 0
    if op == 8:
        O.take_rows(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 9:
        O.take_cols(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 10:
        O.variance(_a(a, 0), _a(a, 1), _n(p, 0))
        return 0
    if op == 11:
        O.lof_lrd(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 12:
        O.lof_score(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 13:
        O.kpca_center(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _n(p, 0), _n(p, 1))
        return 0
    if op == 14:
        O.scale_div(_a(a, 0), _a(a, 1), _n(p, 0), _f(f, 0))
        return 0
    if op == 15:
        O.kpca_alpha_scale(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 16:
        O.nc_std(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _o(p, 3))
        return 0
    if op == 17:
        O.nc_shrink_d(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _a(a, 5), _n(p, 0), _n(p, 1), _n(p, 2),
                      _n(p, 3), _f(f, 0), _f(f, 1))
        return 0
    if op == 18:
        O.nc_shrink(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _a(a, 5), _n(p, 0), _n(p, 1), _n(p, 2),
                    _n(p, 3), _f(f, 0), _f(f, 1))
        return 0
    if op == 19:
        O.nc_decision(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _n(p, 0), _n(p, 1), _n(p, 2), _o(p, 3))
        return 0
    if op == 20:
        O.softmax(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 21:
        # NearestCentroid.predict_proba as float64: registered only under NC_PROBA64 (`fast`)
        comptime if not NC_PROBA64:
            raise Error("AttributeError: xn_softmax64 is not exported by this binding")
        O.softmax64(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 22:
        O.log_softmax(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 23:
        O.achi2(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1), _n(p, 2), _f(f, 0))
        return 0
    if op == 24:
        O.skew_transform(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 25:
        O.absdiff_sum(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0))
        return 0
    if op == 26:
        O.row_normalize(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 27:
        O.lp_clamp(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1))
        return 0
    if op == 28:
        O.ls_clamp(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _f(f, 0))
        return 0
    if op == 29:
        O.knn_impute(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3), _n(p, 4))
        return 0
    if op == 30:
        O.col_degree(_a(a, 0), _a(a, 1), _n(p, 0))
        return 0
    if op == 31:
        O.ls_laplacian_deg(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0))
        return 0
    if op == 32:
        O.row_all_zero(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 33:
        O.graph_symmetry(_a(a, 0), _a(a, 1), _n(p, 0))
        return 0
    if op == 34:
        O.svgp_var(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _f(f, 0))
        return 0
    if op == 35:
        O.nc_median(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3), _n(p, 4))
        return 0
    if op == 36:
        O.row_argmax(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 37:
        O.nc_med_std(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1), _n(p, 2))
        return 0
    if op == 38:
        O.pos_compact(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0))
        return 0
    if op == 39:
        O.p2m_mask_value(_a(a, 0), _a(a, 1), _n(p, 0), _f(f, 0))
        return 0
    if op == 40:
        O.p2m_zero_cols(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1))
        return 0
    if op == 41:
        O.p2m_nan_indicator(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3))
        return 0
    if op == 42:
        O.p2m_sign_label(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1), _f(f, 0))
        return 0
    if op == 43:
        O.p2m_relabel(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0))
        return 0
    if op == 44:
        O.p2m_class_counts(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1))
        return 0
    if op == 45:
        O.p2m_const_cols(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 46:
        O.p2m_lp_labels(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _f(f, 0))
        return 0
    if op == 47:
        O.p2m_fill(_a(a, 0), _n(p, 0), _f(f, 0))
        return 0
    if op == 48:
        O.p2m_iota(_a(a, 0), _n(p, 0), _n(p, 1) if len(p) > 1 else 1)
        return 0
    if op == 49:
        O.p2m_transpose(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 50:
        O.p2m_transpose_i(_a(a, 0), _a(a, 1), _n(p, 0), _n(p, 1))
        return 0
    if op == 51:
        O.p2m_row_sort(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3))
        return 0
    if op == 52:
        O.nc_stats(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _a(a, 5), _n(p, 0), _n(p, 1), _n(p, 2), _o(p, 3))
        return 0
    if op == 53:
        O.lp_knn_graph(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3))
        return 0
    if op == 54:
        O.lp_knn_product(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3))
        return 0
    if op == 55:
        O.lp_iterate(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3),
                     _n(p, 4), _n(p, 5), _f(f, 0))
        return 0
    if op == 56:
        # the last word: store_history's FitHistory, optional
        O.pr_iterate_sparse(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3),
                            _n(p, 4), _f(f, 0), _w(p, 5))
        return 0
    if op == 57:
        O.pcs_resident(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3), _n(p, 4),
                       _f(f, 0), _f(f, 1))
        return 0
    if op == 58:
        O.knn_sq_tiled(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3), _n(p, 4),
                       _o(p, 5))
        return 0
    if op == 59:
        O.knn_impute_tiled(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3), _n(p, 4),
                           _n(p, 5))
        return 0
    if op == 60:
        O.cc_iterate(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _o(p, 1))
        return 0
    if op == 61:
        O.cc_iterate_csr(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1))
        return 0
    if op == 62:
        O.nan_cells(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _o(p, 2))
        return 0
    if op == 63:
        O.kpca_transform(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _a(a, 5), _n(p, 0), _n(p, 1), _n(p, 2),
                         _n(p, 3), _n(p, 4), _n(p, 5), _f(f, 0), _f(f, 1), _f(f, 2))
        return 0
    if op == 64:
        O.kernel_matmul(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3), _n(p, 4),
                        _n(p, 5), _f(f, 0), _f(f, 1))
        return 0
    if op == 65:
        O.svgp_fit_ff(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _a(a, 5), _a(a, 6), _a(a, 7), _n(p, 0),
                      _n(p, 1), _n(p, 2), _f(f, 0), _f(f, 1), _f(f, 2), _f(f, 3), _f(f, 4))
        return 0
    if op == 66:
        O.svgp_predict(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _a(a, 5), _n(p, 0), _n(p, 1), _n(p, 2),
                       _f(f, 0), _f(f, 1), _f(f, 2))
        return 0
    if op == 67:
        O.lp_iterate_knn(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _a(a, 5), _n(p, 0), _n(p, 1), _n(p, 2),
                         _n(p, 3), _n(p, 4), _n(p, 5), _n(p, 6), _f(f, 0))
        return 0
    if op == 68:
        O.ocsvm(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _n(p, 0), _f(f, 0), _n(p, 1))
        return 0
    if op == 69:
        # the last word: store_history's FitHistory, optional
        O.louvain(_a(a, 0), _a(a, 1), _a(a, 2), _n(p, 0), _n(p, 1), _f(f, 0), _f(f, 1), _w(p, 2))
        return 0
    if op == 70:
        # the last word: store_history's FitHistory, optional
        O.pr_csr(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _a(a, 5), _a(a, 6), _n(p, 0), _n(p, 1), _n(p, 2),
                 _n(p, 3), _n(p, 4), _n(p, 5), _n(p, 6), _n(p, 7), _n(p, 8), _n(p, 9), _f(f, 0), _w(p, 10))
        return 0
    if op == 71:
        # the last words, both optional: store_history's FitHistory and the asymmetric adjacency's word
        # (graph_par.mojo LD_ASYM_*: none refuses)
        O.louvain_csr(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _a(a, 4), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3),
                      _f(f, 0), _f(f, 1), _w(p, 4), _w(p, 5))
        return 0
    if op == 72:
        return Int(GLOBAL_NUMERIC_MODE)
    if op >= 73 and op <= 103:
        return O.aux(op - 73, a, p, f)
    if op == 104:
        O.pool_cols(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1), _n(p, 2), _n(p, 3))
        return 0
    if op == 105:
        O.knn_drop_self(_a(a, 0), _a(a, 1), _a(a, 2), _a(a, 3), _n(p, 0), _n(p, 1))
        return 0
    raise Error("x_neighbors native ABI: unknown operation")


def xn_native_body[O: XnColumn](op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                context: Int, sink: NativeDescriptorError) -> Int:
    """One call of the typed entry: the request's spans checked against the operation's schema, the operation run, its
    answer written; an error reaches the caller through `sink`. Touches no Python."""
    try:
        var shape = xn_schema(op)
        if na != shape[0] or np < xn_min_ints(op) or np > shape[1] or nf != shape[2]:
            raise Error("x_neighbors native ABI: descriptor span differs from the named operation")
        if result == 0 or (nf > 0 and ff == 0):
            raise Error("x_neighbors native ABI: null result or scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # small-loop(the fixed scalar count of the named operation)
            f.append(fp[unsafe_offset=i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = xn_operation[O](op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
