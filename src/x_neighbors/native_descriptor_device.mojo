# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Hand-maintained (its generator was deleted 2026-12-03): the packed wrappers' scalar admission and native
# owner calls; native_descriptor_host.mojo is the CPU column's twin (tools/test_x_neighbors_provider.py).
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from x_neighbors.descriptor_schema import XN_ABI_NAME
from x_neighbors.descriptor_words import xn_schema, xn_min_ints
from x_neighbors.native_descriptor_aux_device import xn_aux_execute
from checks.numerics import GLOBAL_NUMERIC_MODE
from x_neighbors.device_ops import op_softmax64
from x_neighbors.proba64_nc import NC_PROBA64
from x_neighbors.device_ops import op_sqdist, op_nan_sqdist, op_l1dist, op_kernel, op_matmul, op_rowsum, op_colsum, op_unary, op_knn_select, op_take_rows, op_take_cols, op_variance, op_lof_lrd, op_lof_score, op_kpca_center, op_scale_div, op_svd_flip, op_kpca_alpha_scale, op_nc_std, op_nc_shrink_d, op_nc_shrink, op_nc_decision, op_softmax, op_log_softmax, op_achi2, op_skew_weights, op_skew_transform, op_absdiff_sum, op_row_normalize, op_lp_clamp, op_ls_clamp, op_knn_impute, op_col_degree, op_ls_laplacian_deg, op_row_all_zero, op_graph_symmetry, op_svgp_var, op_nc_median, op_row_argmax, op_nc_med_std, op_pos_compact, op_p2m_mask_value, op_p2m_zero_cols, op_p2m_nan_indicator, op_p2m_sign_label, op_p2m_relabel, op_p2m_class_counts, op_p2m_const_cols, op_p2m_lp_labels, op_p2m_fill, op_p2m_iota, op_p2m_transpose, op_p2m_transpose_i, op_p2m_row_sort
from x_neighbors.iter_device import op_nc_stats, op_lp_knn_graph, op_lp_knn_product, op_lp_iterate, op_pr_iterate_sparse, op_pcs_resident, op_knn_sq_tiled, op_knn_impute_tiled, op_cc_iterate, op_cc_iterate_csr, op_nan_cells, op_kpca_transform, op_kernel_matmul, op_svgp_fit_ff, op_svgp_predict, op_lp_iterate_knn
from x_neighbors.ocsvm_dev import op_ocsvm
from x_neighbors.graph_dev import op_louvain, op_pr_csr, op_louvain_csr
from x_neighbors.pool_dev import op_pool_cols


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


def _f(v: List[Float64], k: Int) raises -> Float32:
    return Float32(v[k])


def xn_native_sqdist(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_y = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_status = _n(i_, 3) if len(i_) > 3 else 0
    op_sqdist(v_x, v_y, v_res, v_n, v_m, v_d, v_status)
    return 0


def xn_native_l1dist(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_y = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    op_l1dist(v_x, v_y, v_res, v_n, v_m, v_d)
    return 0


def xn_native_kernel(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_y = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_kind = _n(i_, 3)
    var v_gamma = _f(f_, 0)
    var v_coef0 = _f(f_, 1)
    var v_degree = _n(i_, 4)
    var v_status = _n(i_, 5) if len(i_) > 5 else 0
    op_kernel(v_x, v_y, v_res, v_n, v_m, v_d, v_kind, v_gamma, v_coef0, v_degree, v_status)
    return 0


def xn_native_matmul(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_b = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_k = _n(i_, 1)
    var v_m = _n(i_, 2)
    op_matmul(v_a, v_b, v_res, v_n, v_k, v_m)
    return 0


def xn_native_rowsum(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    op_rowsum(v_a, v_res, v_n, v_m)
    return 0


def xn_native_colsum(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    op_colsum(v_a, v_res, v_n, v_m)
    return 0


def xn_native_unary(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_count = _n(i_, 0)
    var v_op = _n(i_, 1)
    var v_a = _f(f_, 0)
    var v_b = _f(f_, 1)
    op_unary(v_x, v_res, v_count, v_op, v_a, v_b)
    return 0


def xn_native_knn_select(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_dmat = _a(a_, 0)
    var v_dist = _a(a_, 1)
    var v_idx = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_k = _n(i_, 2)
    var v_exclude_self = _n(i_, 3)
    op_knn_select(v_dmat, v_dist, v_idx, v_n, v_m, v_k, v_exclude_self)
    return 0


def xn_native_take_rows(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_src = _a(a_, 0)
    var v_rows = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n_out = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_n_src = _n(i_, 2)
    op_take_rows(v_src, v_rows, v_res, v_n_out, v_d, v_n_src)
    return 0


def xn_native_take_cols(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_src = _a(a_, 0)
    var v_cols = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_src_c = _n(i_, 1)
    var v_c = _n(i_, 2)
    op_take_cols(v_src, v_cols, v_res, v_n, v_src_c, v_c)
    return 0


def xn_native_variance(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_count = _n(i_, 0)
    op_variance(v_x, v_res, v_count)
    return 0


def xn_native_lof_lrd(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_dist = _a(a_, 0)
    var v_idx = _a(a_, 1)
    var v_fit_dist = _a(a_, 2)
    var v_lrd = _a(a_, 3)
    var v_k = _n(i_, 0)
    var v_n = _n(i_, 1)
    var v_n_fit = _n(i_, 2)
    op_lof_lrd(v_dist, v_idx, v_fit_dist, v_lrd, v_k, v_n, v_n_fit)
    return 0


def xn_native_lof_score(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_idx = _a(a_, 0)
    var v_fit_lrd = _a(a_, 1)
    var v_lrd = _a(a_, 2)
    var v_score = _a(a_, 3)
    var v_k = _n(i_, 0)
    var v_n = _n(i_, 1)
    var v_n_fit = _n(i_, 2)
    op_lof_score(v_idx, v_fit_lrd, v_lrd, v_score, v_k, v_n, v_n_fit)
    return 0


def xn_native_kpca_center(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_k = _a(a_, 0)
    var v_fit_cols = _a(a_, 1)
    var v_pred_rows = _a(a_, 2)
    var v_fit_all = _a(a_, 3)
    var v_res = _a(a_, 4)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    op_kpca_center(v_k, v_fit_cols, v_pred_rows, v_fit_all, v_res, v_n, v_m)
    return 0


def xn_native_scale_div(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_count = _n(i_, 0)
    var v_s = _f(f_, 0)
    op_scale_div(v_x, v_res, v_count, v_s)
    return 0


def xn_native_kpca_alpha_scale(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_v = _a(a_, 0)
    var v_w = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_c = _n(i_, 1)
    var v_divide = _n(i_, 2)
    op_kpca_alpha_scale(v_v, v_w, v_res, v_n, v_c, v_divide)
    return 0


def xn_native_nc_std(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_lab = _a(a_, 1)
    var v_cent = _a(a_, 2)
    var v_std = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_n_classes = _n(i_, 2)
    var v_status = _n(i_, 3) if len(i_) > 3 else 0
    op_nc_std(v_x, v_lab, v_cent, v_std, v_n, v_d, v_n_classes, v_status)
    return 0


def xn_native_nc_shrink_d(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_dsc = _a(a_, 0)
    var v_cent = _a(a_, 1)
    var v_nk = _a(a_, 2)
    var v_std = _a(a_, 3)
    var v_res = _a(a_, 4)
    var v_devs = _a(a_, 5)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_n_classes = _n(i_, 2)
    var v_do_shrink = _n(i_, 3)
    var v_med = _f(f_, 0)
    var v_shrink = _f(f_, 1)
    op_nc_shrink_d(v_dsc, v_cent, v_nk, v_std, v_res, v_devs, v_n, v_d, v_n_classes, v_do_shrink, v_med, v_shrink)
    return 0


def xn_native_nc_shrink(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_cent = _a(a_, 1)
    var v_nk = _a(a_, 2)
    var v_std = _a(a_, 3)
    var v_res = _a(a_, 4)
    var v_devs = _a(a_, 5)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_n_classes = _n(i_, 2)
    var v_do_shrink = _n(i_, 3)
    var v_med = _f(f_, 0)
    var v_shrink = _f(f_, 1)
    op_nc_shrink(v_x, v_cent, v_nk, v_std, v_res, v_devs, v_n, v_d, v_n_classes, v_do_shrink, v_med, v_shrink)
    return 0


def xn_native_nc_decision(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_q = _a(a_, 0)
    var v_cent = _a(a_, 1)
    var v_std = _a(a_, 2)
    var v_prior = _a(a_, 3)
    var v_res = _a(a_, 4)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_n_classes = _n(i_, 2)
    var v_status = _n(i_, 3) if len(i_) > 3 else 0
    op_nc_decision(v_q, v_cent, v_std, v_prior, v_res, v_n, v_d, v_n_classes, v_status)
    return 0


def xn_native_softmax(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_c = _n(i_, 1)
    op_softmax(v_x, v_res, v_n, v_c)
    return 0


def xn_native_softmax64(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    """Lane apple-fast-q-clf: registered only under NC_PROBA64 (FAST);
    NearestCentroid.predict_proba as float64."""
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_c = _n(i_, 1)
    op_softmax64(v_x, v_res, v_n, v_c)
    return 0


def xn_native_log_softmax(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_c = _n(i_, 1)
    op_log_softmax(v_x, v_res, v_n, v_c)
    return 0


def xn_native_achi2(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_steps = _n(i_, 2)
    var v_interval = _f(f_, 0)
    op_achi2(v_x, v_res, v_n, v_d, v_steps, v_interval)
    return 0


def xn_native_skew_transform(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_lx = _a(a_, 0)
    var v_w = _a(a_, 1)
    var v_off = _a(a_, 2)
    var v_res = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_nc = _n(i_, 2)
    op_skew_transform(v_lx, v_w, v_off, v_res, v_n, v_d, v_nc)
    return 0


def xn_native_absdiff_sum(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_b = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_count = _n(i_, 0)
    op_absdiff_sum(v_a, v_b, v_res, v_count)
    return 0


def xn_native_row_normalize(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    op_row_normalize(v_a, v_res, v_n, v_m)
    return 0


def xn_native_lp_clamp(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_ld = _a(a_, 0)
    var v_ystatic = _a(a_, 1)
    var v_unlabeled = _a(a_, 2)
    var v_res = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_c = _n(i_, 1)
    op_lp_clamp(v_ld, v_ystatic, v_unlabeled, v_res, v_n, v_c)
    return 0


def xn_native_ls_clamp(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_ld = _a(a_, 0)
    var v_ystatic = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_count = _n(i_, 0)
    var v_alpha = _f(f_, 0)
    op_ls_clamp(v_ld, v_ystatic, v_res, v_count, v_alpha)
    return 0


def xn_native_knn_impute(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_fx = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_k = _n(i_, 3)
    var v_weights = _n(i_, 4)
    op_knn_impute(v_x, v_fx, v_res, v_n, v_m, v_d, v_k, v_weights)
    return 0


def xn_native_col_degree(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    op_col_degree(v_a, v_res, v_n)
    return 0


def xn_native_ls_laplacian_deg(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_deg = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    op_ls_laplacian_deg(v_a, v_deg, v_res, v_n)
    return 0


def xn_native_row_all_zero(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    op_row_all_zero(v_a, v_res, v_n, v_m)
    return 0


def xn_native_graph_symmetry(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_flags = _a(a_, 1)
    var v_n = _n(i_, 0)
    op_graph_symmetry(v_a, v_flags, v_n)
    return 0


def xn_native_svgp_var(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_ksu = _a(a_, 0)
    var v_cmat = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_kdiag = _f(f_, 0)
    op_svgp_var(v_ksu, v_cmat, v_res, v_n, v_m, v_kdiag)
    return 0


def xn_native_nc_median(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_lab = _a(a_, 1)
    var v_start = _a(a_, 2)
    var v_cent = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_n_classes = _n(i_, 2)
    var v_p = _n(i_, 3)
    var v_n_steps = _n(i_, 4)
    op_nc_median(v_x, v_lab, v_start, v_cent, v_n, v_d, v_n_classes, v_p, v_n_steps)
    return 0


def xn_native_row_argmax(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    op_row_argmax(v_a, v_res, v_n, v_m)
    return 0


def xn_native_nc_med_std(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_std = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_d = _n(i_, 0)
    var v_p = _n(i_, 1)
    var v_n_steps = _n(i_, 2)
    op_nc_med_std(v_std, v_res, v_d, v_p, v_n_steps)
    return 0


def xn_native_pos_compact(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_w = _a(a_, 0)
    var v_rows = _a(a_, 1)
    var v_vals = _a(a_, 2)
    var v_info = _a(a_, 3)
    var v_n = _n(i_, 0)
    op_pos_compact(v_w, v_rows, v_vals, v_info, v_n)
    return 0


def xn_native_p2m_mask_value(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_count = _n(i_, 0)
    var v_want = _f(f_, 0)
    op_p2m_mask_value(v_x, v_res, v_count, v_want)
    return 0


def xn_native_p2m_zero_cols(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_flags = _a(a_, 1)
    var v_res = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    op_p2m_zero_cols(v_x, v_flags, v_res, v_n, v_d)
    return 0


def xn_native_p2m_nan_indicator(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_src = _a(a_, 0)
    var v_cur = _a(a_, 1)
    var v_cols = _a(a_, 2)
    var v_res = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_c = _n(i_, 2)
    var v_q = _n(i_, 3)
    op_p2m_nan_indicator(v_src, v_cur, v_cols, v_res, v_n, v_d, v_c, v_q)
    return 0


def xn_native_p2m_sign_label(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_count = _n(i_, 0)
    var v_mode = _n(i_, 1)
    var v_thr = _f(f_, 0)
    op_p2m_sign_label(v_x, v_res, v_count, v_mode, v_thr)
    return 0


def xn_native_p2m_relabel(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_lab = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_info = _a(a_, 2)
    var v_n = _n(i_, 0)
    op_p2m_relabel(v_lab, v_res, v_info, v_n)
    return 0


def xn_native_p2m_class_counts(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_lab = _a(a_, 0)
    var v_nk = _a(a_, 1)
    var v_info = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_n_classes = _n(i_, 1)
    op_p2m_class_counts(v_lab, v_nk, v_info, v_n, v_n_classes)
    return 0


def xn_native_p2m_const_cols(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_flag = _a(a_, 1)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    op_p2m_const_cols(v_x, v_flag, v_n, v_d)
    return 0


def xn_native_p2m_lp_labels(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_codes = _a(a_, 0)
    var v_ld = _a(a_, 1)
    var v_ys = _a(a_, 2)
    var v_unl = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_c = _n(i_, 1)
    var v_skip = _n(i_, 2)
    var v_a = _f(f_, 0)
    op_p2m_lp_labels(v_codes, v_ld, v_ys, v_unl, v_n, v_c, v_skip, v_a)
    return 0


def xn_native_p2m_fill(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_res = _a(a_, 0)
    var v_count = _n(i_, 0)
    var v_value = _f(f_, 0)
    op_p2m_fill(v_res, v_count, v_value)
    return 0


def xn_native_p2m_iota(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_res = _a(a_, 0)
    var v_count = _n(i_, 0)
    op_p2m_iota(v_res, v_count)
    return 0


def xn_native_p2m_transpose(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_src = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_r = _n(i_, 0)
    var v_c = _n(i_, 1)
    op_p2m_transpose(v_src, v_res, v_r, v_c)
    return 0


def xn_native_p2m_transpose_i(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_src = _a(a_, 0)
    var v_res = _a(a_, 1)
    var v_r = _n(i_, 0)
    var v_c = _n(i_, 1)
    op_p2m_transpose_i(v_src, v_res, v_r, v_c)
    return 0


def xn_native_p2m_row_sort(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_indptr = _a(a_, 0)
    var v_cols = _a(a_, 1)
    var v_dists = _a(a_, 2)
    var v_out_cols = _a(a_, 3)
    var v_out_d = _a(a_, 4)
    var v_nq = _n(i_, 0)
    var v_nnz = _n(i_, 1)
    var v_p = _n(i_, 2)
    var v_n_steps = _n(i_, 3)
    op_p2m_row_sort(v_indptr, v_cols, v_dists, v_out_cols, v_out_d, v_nq, v_nnz, v_p, v_n_steps)
    return 0


def xn_native_nc_stats(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_lab = _a(a_, 1)
    var v_nk = _a(a_, 2)
    var v_cent = _a(a_, 3)
    var v_std = _a(a_, 4)
    var v_dsc = _a(a_, 5)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_n_classes = _n(i_, 2)
    var v_status = _n(i_, 3) if len(i_) > 3 else 0
    op_nc_stats(v_x, v_lab, v_nk, v_cent, v_std, v_dsc, v_n, v_d, v_n_classes, v_status)
    return 0


def xn_native_lp_knn_graph(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_idx = _a(a_, 0)
    var v_cols = _a(a_, 1)
    var v_vals = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_k = _n(i_, 2)
    var v_variant = _n(i_, 3)
    op_lp_knn_graph(v_idx, v_cols, v_vals, v_n, v_m, v_k, v_variant)
    return 0


def xn_native_lp_knn_product(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_cols = _a(a_, 0)
    var v_vals = _a(a_, 1)
    var v_x = _a(a_, 2)
    var v_res = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_k = _n(i_, 2)
    var v_c = _n(i_, 3)
    op_lp_knn_product(v_cols, v_vals, v_x, v_res, v_n, v_m, v_k, v_c)
    return 0


def xn_native_lp_iterate(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_g = _a(a_, 0)
    var v_ld = _a(a_, 1)
    var v_ystatic = _a(a_, 2)
    var v_unlabeled = _a(a_, 3)
    var v_info = _a(a_, 4)
    var v_n = _n(i_, 0)
    var v_c = _n(i_, 1)
    var v_max_iter = _n(i_, 2)
    var v_variant = _n(i_, 3)
    var v_tol_hi = _n(i_, 4)
    var v_tol_lo = _n(i_, 5)
    var v_alpha = _f(f_, 0)
    op_lp_iterate(v_g, v_ld, v_ystatic, v_unlabeled, v_info, v_n, v_c, v_max_iter, v_variant, v_tol_hi, v_tol_lo, v_alpha)
    return 0


def xn_native_pr_iterate_sparse(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_x = _a(a_, 1)
    var v_p = _a(a_, 2)
    var v_dw = _a(a_, 3)
    var v_info = _a(a_, 4)
    var v_n = _n(i_, 0)
    var v_max_iter = _n(i_, 1)
    var v_thr_hi = _n(i_, 2)
    var v_thr_lo = _n(i_, 3)
    var v_binary = _n(i_, 4)
    var v_alpha = _f(f_, 0)
    var v_history = i_[5] if len(i_) > 5 else 0  # store_history's FitHistory, optional (lane w530-t11b)
    op_pr_iterate_sparse(v_a, v_x, v_p, v_dw, v_info, v_n, v_max_iter, v_thr_hi, v_thr_lo, v_binary, v_alpha,
                         v_history)
    return 0


def xn_native_pcs_resident(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_hidx = _a(a_, 1)
    var v_hbit = _a(a_, 2)
    var v_res = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_d_in = _n(i_, 1)
    var v_nf = _n(i_, 2)
    var v_nc = _n(i_, 3)
    var v_degree = _n(i_, 4)
    var v_gamma = _f(f_, 0)
    var v_coef0 = _f(f_, 1)
    op_pcs_resident(v_x, v_hidx, v_hbit, v_res, v_n, v_d_in, v_nf, v_nc, v_degree, v_gamma, v_coef0)
    return 0


def xn_native_knn_sq_tiled(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_y = _a(a_, 1)
    var v_dist = _a(a_, 2)
    var v_idx = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_k = _n(i_, 3)
    var v_exclude_self = _n(i_, 4)
    var v_status = _n(i_, 5) if len(i_) > 5 else 0
    op_knn_sq_tiled(v_x, v_y, v_dist, v_idx, v_n, v_m, v_d, v_k, v_exclude_self, v_status)
    return 0


def xn_native_knn_impute_tiled(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_cells = _a(a_, 0)
    var v_x = _a(a_, 1)
    var v_fx = _a(a_, 2)
    var v_res = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_k = _n(i_, 3)
    var v_weights = _n(i_, 4)
    var v_nc = _n(i_, 5)
    op_knn_impute_tiled(v_cells, v_x, v_fx, v_res, v_n, v_m, v_d, v_k, v_weights, v_nc)
    return 0


def xn_native_cc_iterate(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_lab = _a(a_, 1)
    var v_info = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_scope = _n(i_, 1) if len(i_) > 1 else 0
    op_cc_iterate(v_a, v_lab, v_info, v_n, v_scope)
    return 0


def xn_native_cc_iterate_csr(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_indptr = _a(a_, 0)
    var v_indices = _a(a_, 1)
    var v_lab = _a(a_, 2)
    var v_info = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_nnz = _n(i_, 1)
    op_cc_iterate_csr(v_indptr, v_indices, v_lab, v_info, v_n, v_nnz)
    return 0


def xn_native_nan_cells(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_cells = _a(a_, 1)
    var v_colmiss = _a(a_, 2)
    var v_info = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_only = _n(i_, 2) if len(i_) > 2 else 0
    op_nan_cells(v_x, v_cells, v_colmiss, v_info, v_n, v_d, v_only)
    return 0


def xn_native_kpca_transform(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_q = _a(a_, 0)
    var v_fitx = _a(a_, 1)
    var v_fit_cols = _a(a_, 2)
    var v_fit_all = _a(a_, 3)
    var v_alphas = _a(a_, 4)
    var v_res = _a(a_, 5)
    var v_nq = _n(i_, 0)
    var v_nf = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_c = _n(i_, 3)
    var v_kind = _n(i_, 4)
    var v_degree = _n(i_, 5)
    var v_gamma = _f(f_, 0)
    var v_coef0 = _f(f_, 1)
    var v_s = _f(f_, 2)
    op_kpca_transform(v_q, v_fitx, v_fit_cols, v_fit_all, v_alphas, v_res, v_nq, v_nf, v_d, v_c, v_kind, v_degree, v_gamma, v_coef0, v_s)
    return 0


def xn_native_kernel_matmul(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_q = _a(a_, 0)
    var v_y = _a(a_, 1)
    var v_w = _a(a_, 2)
    var v_res = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_c = _n(i_, 3)
    var v_kind = _n(i_, 4)
    var v_degree = _n(i_, 5)
    var v_gamma = _f(f_, 0)
    var v_coef0 = _f(f_, 1)
    op_kernel_matmul(v_q, v_y, v_w, v_res, v_n, v_m, v_d, v_c, v_kind, v_degree, v_gamma, v_coef0)
    return 0


def xn_native_svgp_fit_ff(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_x = _a(a_, 0)
    var v_z = _a(a_, 1)
    var v_y = _a(a_, 2)
    var v_alpha = _a(a_, 3)
    var v_cmat = _a(a_, 4)
    var v_qmu = _a(a_, 5)
    var v_qsqrt = _a(a_, 6)
    var v_info = _a(a_, 7)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_gamma = _f(f_, 0)
    var v_variance = _f(f_, 1)
    var v_noise = _f(f_, 2)
    var v_jitter = _f(f_, 3)
    var v_kdiag = _f(f_, 4)
    op_svgp_fit_ff(v_x, v_z, v_y, v_alpha, v_cmat, v_qmu, v_qsqrt, v_info, v_n, v_m, v_d, v_gamma, v_variance, v_noise, v_jitter, v_kdiag)
    return 0


def xn_native_svgp_predict(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_q = _a(a_, 0)
    var v_z = _a(a_, 1)
    var v_alpha = _a(a_, 2)
    var v_cmat = _a(a_, 3)
    var v_mean = _a(a_, 4)
    var v_var_ = _a(a_, 5)
    var v_n = _n(i_, 0)
    var v_m = _n(i_, 1)
    var v_d = _n(i_, 2)
    var v_gamma = _f(f_, 0)
    var v_variance = _f(f_, 1)
    var v_kdiag = _f(f_, 2)
    op_svgp_predict(v_q, v_z, v_alpha, v_cmat, v_mean, v_var_, v_n, v_m, v_d, v_gamma, v_variance, v_kdiag)
    return 0


def xn_native_lp_iterate_knn(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_cols = _a(a_, 0)
    var v_vals = _a(a_, 1)
    var v_ld = _a(a_, 2)
    var v_ystatic = _a(a_, 3)
    var v_unlabeled = _a(a_, 4)
    var v_info = _a(a_, 5)
    var v_n = _n(i_, 0)
    var v_k = _n(i_, 1)
    var v_c = _n(i_, 2)
    var v_max_iter = _n(i_, 3)
    var v_variant = _n(i_, 4)
    var v_tol_hi = _n(i_, 5)
    var v_tol_lo = _n(i_, 6)
    var v_alpha = _f(f_, 0)
    op_lp_iterate_knn(v_cols, v_vals, v_ld, v_ystatic, v_unlabeled, v_info, v_n, v_k, v_c, v_max_iter, v_variant, v_tol_hi, v_tol_lo, v_alpha)
    return 0


def xn_native_ocsvm(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_q = _a(a_, 0)
    var v_cv = _a(a_, 1)
    var v_alpha = _a(a_, 2)
    var v_info = _a(a_, 3)
    var v_iters = _a(a_, 4)
    var v_n = _n(i_, 0)
    var v_eps = _f(f_, 0)
    var v_max_iter = _n(i_, 1)
    op_ocsvm(v_q, v_cv, v_alpha, v_info, v_iters, v_n, v_eps, v_max_iter)
    return 0


def xn_native_louvain(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_a = _a(a_, 0)
    var v_labels = _a(a_, 1)
    var v_info = _a(a_, 2)
    var v_n = _n(i_, 0)
    var v_max_level = _n(i_, 1)
    var v_resolution = _f(f_, 0)
    var v_threshold = _f(f_, 1)
    var v_history = i_[2] if len(i_) > 2 else 0  # store_history's FitHistory, optional (lane w530-t11b)
    op_louvain(v_a, v_labels, v_info, v_n, v_max_level, v_resolution, v_threshold, v_history)
    return 0


def xn_native_pr_csr(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_indptr = _a(a_, 0)
    var v_indices = _a(a_, 1)
    var v_vals = _a(a_, 2)
    var v_x = _a(a_, 3)
    var v_p = _a(a_, 4)
    var v_dw = _a(a_, 5)
    var v_info = _a(a_, 6)
    var v_n = _n(i_, 0)
    var v_nnz = _n(i_, 1)
    var v_has_vals = _n(i_, 2)
    var v_max_iter = _n(i_, 3)
    var v_thr_hi = _n(i_, 4)
    var v_thr_lo = _n(i_, 5)
    var v_binary = _n(i_, 6)
    var v_x_uniform = _n(i_, 7)
    var v_p_uniform = _n(i_, 8)
    var v_dw_uniform = _n(i_, 9)
    var v_alpha = _f(f_, 0)
    var v_history = i_[10] if len(i_) > 10 else 0  # store_history's FitHistory, optional (lane w530-t11b)
    op_pr_csr(v_indptr, v_indices, v_vals, v_x, v_p, v_dw, v_info, v_n, v_nnz, v_has_vals, v_max_iter, v_thr_hi, v_thr_lo, v_binary, v_x_uniform, v_p_uniform, v_dw_uniform, v_alpha, v_history)
    return 0


def xn_native_louvain_csr(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_indptr = _a(a_, 0)
    var v_indices = _a(a_, 1)
    var v_vals = _a(a_, 2)
    var v_labels = _a(a_, 3)
    var v_info = _a(a_, 4)
    var v_n = _n(i_, 0)
    var v_nnz = _n(i_, 1)
    var v_has_vals = _n(i_, 2)
    var v_max_level = _n(i_, 3)
    var v_resolution = _f(f_, 0)
    var v_threshold = _f(f_, 1)
    var v_history = i_[4] if len(i_) > 4 else 0  # store_history's FitHistory, optional (lane w530-t11b)
    var v_asym = i_[5] if len(i_) > 5 else 0  # the asymmetric-adjacency word (graph_par.LD_ASYM_*), optional: none refuses as before
    op_louvain_csr(v_indptr, v_indices, v_vals, v_labels, v_info, v_n, v_nnz, v_has_vals, v_max_level, v_resolution, v_threshold, v_history, v_asym)
    return 0


def xn_native_pool_cols(a_: List[Int], i_: List[Int], f_: List[Float64]) raises -> Int:
    var v_src = _a(a_, 0)
    var v_order = _a(a_, 1)
    var v_starts = _a(a_, 2)
    var v_res = _a(a_, 3)
    var v_n = _n(i_, 0)
    var v_d = _n(i_, 1)
    var v_k = _n(i_, 2)
    var v_func = _n(i_, 3)
    op_pool_cols(v_src, v_order, v_starts, v_res, v_n, v_d, v_k, v_func)
    return 0


def xn_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == 0:
        return xn_native_sqdist(a, p, f)
    if op == 1:
        return xn_native_l1dist(a, p, f)
    if op == 2:
        return xn_native_kernel(a, p, f)
    if op == 3:
        return xn_native_matmul(a, p, f)
    if op == 4:
        return xn_native_rowsum(a, p, f)
    if op == 5:
        return xn_native_colsum(a, p, f)
    if op == 6:
        return xn_native_unary(a, p, f)
    if op == 7:
        return xn_native_knn_select(a, p, f)
    if op == 8:
        return xn_native_take_rows(a, p, f)
    if op == 9:
        return xn_native_take_cols(a, p, f)
    if op == 10:
        return xn_native_variance(a, p, f)
    if op == 11:
        return xn_native_lof_lrd(a, p, f)
    if op == 12:
        return xn_native_lof_score(a, p, f)
    if op == 13:
        return xn_native_kpca_center(a, p, f)
    if op == 14:
        return xn_native_scale_div(a, p, f)
    if op == 15:
        return xn_native_kpca_alpha_scale(a, p, f)
    if op == 16:
        return xn_native_nc_std(a, p, f)
    if op == 17:
        return xn_native_nc_shrink_d(a, p, f)
    if op == 18:
        return xn_native_nc_shrink(a, p, f)
    if op == 19:
        return xn_native_nc_decision(a, p, f)
    if op == 20:
        return xn_native_softmax(a, p, f)
    if op == 21:
        comptime if not NC_PROBA64:
            raise Error("AttributeError: xn_softmax64 is not exported by this binding")
        return xn_native_softmax64(a, p, f)
    if op == 22:
        return xn_native_log_softmax(a, p, f)
    if op == 23:
        return xn_native_achi2(a, p, f)
    if op == 24:
        return xn_native_skew_transform(a, p, f)
    if op == 25:
        return xn_native_absdiff_sum(a, p, f)
    if op == 26:
        return xn_native_row_normalize(a, p, f)
    if op == 27:
        return xn_native_lp_clamp(a, p, f)
    if op == 28:
        return xn_native_ls_clamp(a, p, f)
    if op == 29:
        return xn_native_knn_impute(a, p, f)
    if op == 30:
        return xn_native_col_degree(a, p, f)
    if op == 31:
        return xn_native_ls_laplacian_deg(a, p, f)
    if op == 32:
        return xn_native_row_all_zero(a, p, f)
    if op == 33:
        return xn_native_graph_symmetry(a, p, f)
    if op == 34:
        return xn_native_svgp_var(a, p, f)
    if op == 35:
        return xn_native_nc_median(a, p, f)
    if op == 36:
        return xn_native_row_argmax(a, p, f)
    if op == 37:
        return xn_native_nc_med_std(a, p, f)
    if op == 38:
        return xn_native_pos_compact(a, p, f)
    if op == 39:
        return xn_native_p2m_mask_value(a, p, f)
    if op == 40:
        return xn_native_p2m_zero_cols(a, p, f)
    if op == 41:
        return xn_native_p2m_nan_indicator(a, p, f)
    if op == 42:
        return xn_native_p2m_sign_label(a, p, f)
    if op == 43:
        return xn_native_p2m_relabel(a, p, f)
    if op == 44:
        return xn_native_p2m_class_counts(a, p, f)
    if op == 45:
        return xn_native_p2m_const_cols(a, p, f)
    if op == 46:
        return xn_native_p2m_lp_labels(a, p, f)
    if op == 47:
        return xn_native_p2m_fill(a, p, f)
    if op == 48:
        return xn_native_p2m_iota(a, p, f)
    if op == 49:
        return xn_native_p2m_transpose(a, p, f)
    if op == 50:
        return xn_native_p2m_transpose_i(a, p, f)
    if op == 51:
        return xn_native_p2m_row_sort(a, p, f)
    if op == 52:
        return xn_native_nc_stats(a, p, f)
    if op == 53:
        return xn_native_lp_knn_graph(a, p, f)
    if op == 54:
        return xn_native_lp_knn_product(a, p, f)
    if op == 55:
        return xn_native_lp_iterate(a, p, f)
    if op == 56:
        return xn_native_pr_iterate_sparse(a, p, f)
    if op == 57:
        return xn_native_pcs_resident(a, p, f)
    if op == 58:
        return xn_native_knn_sq_tiled(a, p, f)
    if op == 59:
        return xn_native_knn_impute_tiled(a, p, f)
    if op == 60:
        return xn_native_cc_iterate(a, p, f)
    if op == 61:
        return xn_native_cc_iterate_csr(a, p, f)
    if op == 62:
        return xn_native_nan_cells(a, p, f)
    if op == 63:
        return xn_native_kpca_transform(a, p, f)
    if op == 64:
        return xn_native_kernel_matmul(a, p, f)
    if op == 65:
        return xn_native_svgp_fit_ff(a, p, f)
    if op == 66:
        return xn_native_svgp_predict(a, p, f)
    if op == 67:
        return xn_native_lp_iterate_knn(a, p, f)
    if op == 68:
        return xn_native_ocsvm(a, p, f)
    if op == 69:
        return xn_native_louvain(a, p, f)
    if op == 70:
        return xn_native_pr_csr(a, p, f)
    if op == 71:
        return xn_native_louvain_csr(a, p, f)
    if op == 72:
        return Int(GLOBAL_NUMERIC_MODE)
    if op == 73:
        return xn_aux_execute(0, a, p, f)
    if op == 74:
        return xn_aux_execute(1, a, p, f)
    if op == 75:
        return xn_aux_execute(2, a, p, f)
    if op == 76:
        return xn_aux_execute(3, a, p, f)
    if op == 77:
        return xn_aux_execute(4, a, p, f)
    if op == 78:
        return xn_aux_execute(5, a, p, f)
    if op == 79:
        return xn_aux_execute(6, a, p, f)
    if op == 80:
        return xn_aux_execute(7, a, p, f)
    if op == 81:
        return xn_aux_execute(8, a, p, f)
    if op == 82:
        return xn_aux_execute(9, a, p, f)
    if op == 83:
        return xn_aux_execute(10, a, p, f)
    if op == 84:
        return xn_aux_execute(11, a, p, f)
    if op == 85:
        return xn_aux_execute(12, a, p, f)
    if op == 86:
        return xn_aux_execute(13, a, p, f)
    if op == 87:
        return xn_aux_execute(14, a, p, f)
    if op == 88:
        return xn_aux_execute(15, a, p, f)
    if op == 89:
        return xn_aux_execute(16, a, p, f)
    if op == 90:
        return xn_aux_execute(17, a, p, f)
    if op == 91:
        return xn_aux_execute(18, a, p, f)
    if op == 92:
        return xn_aux_execute(19, a, p, f)
    if op == 93:
        return xn_aux_execute(20, a, p, f)
    if op == 94:
        return xn_aux_execute(21, a, p, f)
    if op == 95:
        return xn_aux_execute(22, a, p, f)
    if op == 96:
        return xn_aux_execute(23, a, p, f)
    if op == 97:
        return xn_aux_execute(24, a, p, f)
    if op == 98:
        return xn_aux_execute(25, a, p, f)
    if op == 99:
        return xn_aux_execute(26, a, p, f)
    if op == 100:
        return xn_aux_execute(27, a, p, f)
    if op == 101:
        return xn_aux_execute(28, a, p, f)
    if op == 102:
        return xn_aux_execute(29, a, p, f)
    if op == 103:
        return xn_aux_execute(30, a, p, f)
    if op == 104:
        return xn_native_pool_cols(a, p, f)
    raise Error("x_neighbors native ABI: unknown operation")


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def xn_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (audit-device-lock, core/device_work_lock.mojo): the published GPU entry (the
    x_neighbors member's route and the C library's) holds the device's lock around its body, for every adapter;
    the body touches no Python."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _xn_native_v1_body(op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _xn_native_v1_body(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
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
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = xn_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct XNeighborsNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(XN_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(xn_native_v1)

comptime XN_NATIVE_API = SharedSlot[XNeighborsNativeAPI, ("MojolearnXNeighborsNativeDeviceAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnXNeighborsNativeDeviceAPIFastV3")]
