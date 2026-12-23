# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Hand-maintained (its generator was deleted 2026-12-03). Operation ids are published: append-only. The
# packed ids follow the packed wrappers' order, then XN_MODE_OPERATION, then the auxiliary operations.
comptime XN_ABI_NAME = "mojolearn.x_neighbors.native.v1"
comptime XN_OPERATION_COUNT = 105
comptime XN_MODE_OPERATION = 72


def xn_operation_id(name: String) raises -> Int:
    if name == "sqdist":
        return 0
    if name == "l1dist":
        return 1
    if name == "kernel":
        return 2
    if name == "matmul":
        return 3
    if name == "rowsum":
        return 4
    if name == "colsum":
        return 5
    if name == "unary":
        return 6
    if name == "knn_select":
        return 7
    if name == "take_rows":
        return 8
    if name == "take_cols":
        return 9
    if name == "variance":
        return 10
    if name == "lof_lrd":
        return 11
    if name == "lof_score":
        return 12
    if name == "kpca_center":
        return 13
    if name == "scale_div":
        return 14
    if name == "kpca_alpha_scale":
        return 15
    if name == "nc_std":
        return 16
    if name == "nc_shrink_d":
        return 17
    if name == "nc_shrink":
        return 18
    if name == "nc_decision":
        return 19
    if name == "softmax":
        return 20
    if name == "softmax64":
        return 21
    if name == "log_softmax":
        return 22
    if name == "achi2":
        return 23
    if name == "skew_transform":
        return 24
    if name == "absdiff_sum":
        return 25
    if name == "row_normalize":
        return 26
    if name == "lp_clamp":
        return 27
    if name == "ls_clamp":
        return 28
    if name == "knn_impute":
        return 29
    if name == "col_degree":
        return 30
    if name == "ls_laplacian_deg":
        return 31
    if name == "row_all_zero":
        return 32
    if name == "graph_symmetry":
        return 33
    if name == "svgp_var":
        return 34
    if name == "nc_median":
        return 35
    if name == "row_argmax":
        return 36
    if name == "nc_med_std":
        return 37
    if name == "pos_compact":
        return 38
    if name == "p2m_mask_value":
        return 39
    if name == "p2m_zero_cols":
        return 40
    if name == "p2m_nan_indicator":
        return 41
    if name == "p2m_sign_label":
        return 42
    if name == "p2m_relabel":
        return 43
    if name == "p2m_class_counts":
        return 44
    if name == "p2m_const_cols":
        return 45
    if name == "p2m_lp_labels":
        return 46
    if name == "p2m_fill":
        return 47
    if name == "p2m_iota":
        return 48
    if name == "p2m_transpose":
        return 49
    if name == "p2m_transpose_i":
        return 50
    if name == "p2m_row_sort":
        return 51
    if name == "nc_stats":
        return 52
    if name == "lp_knn_graph":
        return 53
    if name == "lp_knn_product":
        return 54
    if name == "lp_iterate":
        return 55
    if name == "pr_iterate_sparse":
        return 56
    if name == "pcs_resident":
        return 57
    if name == "knn_sq_tiled":
        return 58
    if name == "knn_impute_tiled":
        return 59
    if name == "cc_iterate":
        return 60
    if name == "cc_iterate_csr":
        return 61
    if name == "nan_cells":
        return 62
    if name == "kpca_transform":
        return 63
    if name == "kernel_matmul":
        return 64
    if name == "svgp_fit_ff":
        return 65
    if name == "svgp_predict":
        return 66
    if name == "lp_iterate_knn":
        return 67
    if name == "ocsvm":
        return 68
    if name == "louvain":
        return 69
    if name == "pr_csr":
        return 70
    if name == "louvain_csr":
        return 71
    if name == "ocsvm_alpha_init":
        return 73
    if name == "unit_ff":
        return 74
    if name == "ocsvm_resident":
        return 75
    if name == "capabilities":
        return 76
    if name == "pcs_draw":
        return 77
    if name == "ocsvm_labels":
        return 78
    if name == "nc_labels":
        return 79
    if name == "nc_proba":
        return 80
    if name == "lp_dense_proba":
        return 81
    if name == "schi2_fit":
        return 82
    if name == "achi2_first_negative":
        return 83
    if name == "schi2_weights":
        return 84
    if name == "schi2_lazy_transform":
        return 85
    if name == "leiden":
        return 86
    if name == "leiden_csr":
        return 87
    if name == "snn":
        return 88
    if name == "paga":
        return 89
    if name == "paga_csr":
        return 90
    if name == "size_relabel":
        return 91
    if name == "fp_check":
        return 92
    if name == "fp_pairs":
        return 93
    if name == "fp_knn":
        return 94
    if name == "fp_radius_count":
        return 95
    if name == "fp_radius_emit":
        return 96
    if name == "spatial_graph":
        return 97
    if name == "phenograph_graph":
        return 98
    if name == "size_relabel_cut":
        return 99
    if name == "spatial_autocorr":
        return 100
    if name == "spatial_ripley":
        return 101
    if name == "spatial_nhood":
        return 102
    if name == "spatial_cooccur":
        return 103
    if name == "pool_cols":
        return 104
    raise Error("x_neighbors native ABI: unknown operation " + name)
