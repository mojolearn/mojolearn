#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GENERATES the neighbors lane's two drivers and two bindings from one op
table, so the GPU column and the CPU column run the SAME items over the SAME
address contract and cannot drift:

    x_neighbors/device_ops.mojo            upload, one GPU thread per item, download
    x_neighbors/host_ops.mojo              a host loop over the same items
    bindings/_mojolearn_x_neighbors.mojo   exports xn_<op>(addrs, ints, floats)
    bindings/_mojolearn_x_neighbors_host.mojo   the same exports + x_neighbors_host_*

Run `python3 x_neighbors/gen.py` after editing OPS; commit the output.

SOURCE OF TRUTH (lane fx-audit-fixes, 2026-11-18). host_ops.mojo is generated:
`host()` reproduces the checked-in file byte for byte (STATUS_OPS,
KERNEL_ONLY, HOST_AFTER, HOST_BEFORE_ITEMS and HOST_TAIL carry the edits that
had been made by hand), so `__main__` writes it; `python3 x_neighbors/gen.py
--check` fails when the file differs. device_ops.mojo, the two bindings and _surface_neighbors.py's
export list were edited by hand after their last generation (the status
slots de9a048ac7 / d59373ebbf with `xn_finite_behind`, the dead doors
removed by 96bf2ce898, the N324 / N327 fused queries) and `device()`,
`gpu_binding()` and `host_binding()` no longer reproduce them: those files
are the source of truth and are edited by hand until their generators are
reconciled; `__main__` does not write them.

An op is (name, module, item, count, params). Buffer params (fin, fout,
finout, iin, iout, iinout, fscr) come first in the item's signature after
`t`, then the scalars (int, float), each in table order. A buffer's size is a
Python-free expression over the scalars. `count` is the number of items (one
GPU thread each); "1" is a sequential solve.

A STAGED op (lane neural-pass141) gives a list of stages for `item` and None
for `count`: each stage is (item, count) or (item, count, loop). Every stage
item takes the op's whole signature (`t`, then a loop stage's `j`, then the
buffers and scalars); the GPU driver launches the stages in order over the
same device buffers (one launch per stage, `loop` launches with j = 0 ..
loop - 1 for a loop stage; launches on one stream are ordered, so a stage
reads what the stage before stored), and the host driver runs the same
stages' items in the same order. The blocked folds and the m x m solves are
staged ops: the device runs them at full width and the host column runs the
SAME items, so the two agree by construction."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OPS = [
    ("sqdist", "items", "sqdist_item", "n * m",
     [("x", "fin", "n * d"), ("y", "fin", "m * d"), ("res", "fout", "n * m"), ("n", "int"), ("m", "int"), ("d", "int")]),
    ("nan_sqdist", "items", "nan_sqdist_item", "n * m",
     [("x", "fin", "n * d"), ("y", "fin", "m * d"), ("res", "fout", "n * m"), ("n", "int"), ("m", "int"), ("d", "int")]),
    ("l1dist", "items", "l1dist_item", "n * m",
     [("x", "fin", "n * d"), ("y", "fin", "m * d"), ("res", "fout", "n * m"), ("n", "int"), ("m", "int"), ("d", "int")]),
    ("kernel", "items", "kernel_item", "n * m",
     [("x", "fin", "n * d"), ("y", "fin", "m * d"), ("res", "fout", "n * m"), ("n", "int"), ("m", "int"), ("d", "int"),
      ("kind", "int"), ("gamma", "float"), ("coef0", "float"), ("degree", "int")]),
    ("matmul", "items", "matmul_item", "n * m",
     [("a", "fin", "n * k"), ("b", "fin", "k * m"), ("res", "fout", "n * m"), ("n", "int"), ("k", "int"), ("m", "int")]),
    ("rowsum", "items", "rowsum_item", "n",
     [("a", "fin", "n * m"), ("res", "fout", "n"), ("n", "int"), ("m", "int")]),
    ("colsum", "items", "colsum_item", "m",
     [("a", "fin", "n * m"), ("res", "fout", "m"), ("n", "int"), ("m", "int")]),
    ("unary", "items", "unary_item", "count",
     [("x", "fin", "count"), ("res", "fout", "count"), ("count", "int"), ("op", "int"), ("a", "float"), ("b", "float")]),
    ("knn_select", "items", "knn_select_item", "n",
     [("dmat", "fin", "n * m"), ("dist", "fout", "n * k"), ("idx", "iout", "n * k"),
      ("n", "int"), ("m", "int"), ("k", "int"), ("exclude_self", "int")]),
    ("knn_sq", "items", "knn_sq_item", "n",
     [("x", "fin", "n * d"), ("y", "fin", "m * d"), ("dist", "fout", "n * k"), ("idx", "iout", "n * k"),
      ("n", "int"), ("m", "int"), ("d", "int"), ("k", "int"), ("exclude_self", "int")]),
    ("take_rows", "items", "take_rows_item", "n_out * d",
     [("src", "fin", "n_src * d"), ("rows", "iin", "n_out"), ("res", "fout", "n_out * d"),
      ("n_out", "int"), ("d", "int"), ("n_src", "int")]),
    ("take_cols", "items", "take_cols_item", "n * c",
     [("src", "fin", "n * src_c"), ("cols", "iin", "c"), ("res", "fout", "n * c"), ("n", "int"), ("src_c", "int"), ("c", "int")]),
    ("variance", "items",
     [("variance_part_item", "xn_fold_blocks(count)"), ("variance_mean_item", "1"),
      ("variance_ss_part_item", "xn_fold_blocks(count)"), ("variance_fin_item", "1")], None,
     [("x", "fin", "count"), ("res", "fout", "1"), ("part", "fscr", "xn_fold_blocks(count)"), ("count", "int")]),
    ("lof_lrd", "items", "lof_lrd_item", "n",
     [("dist", "fin", "n * k"), ("idx", "iin", "n * k"), ("fit_dist", "fin", "n_fit * k"), ("lrd", "fout", "n"),
      ("k", "int"), ("n", "int"), ("n_fit", "int")]),
    ("lof_score", "items", "lof_score_item", "n",
     [("idx", "iin", "n * k"), ("fit_lrd", "fin", "n_fit"), ("lrd", "fin", "n"), ("score", "fout", "n"),
      ("k", "int"), ("n", "int"), ("n_fit", "int")]),
    ("kpca_center", "items", "kpca_center_item", "n * m",
     [("k", "fin", "n * m"), ("fit_cols", "fin", "m"), ("pred_rows", "fin", "n"), ("fit_all", "fin", "1"),
      ("res", "fout", "n * m"), ("n", "int"), ("m", "int")]),
    ("scale_div", "items", "scale_div_item", "count",
     [("x", "fin", "count"), ("res", "fout", "count"), ("count", "int"), ("s", "float")]),
    ("svd_flip", "items", "svd_flip_item", "c",
     [("v", "finout", "n * c"), ("n", "int"), ("c", "int")]),
    ("kpca_alpha_scale", "items", "kpca_alpha_scale_item", "n * c",
     [("v", "fin", "n * c"), ("w", "fin", "c"), ("res", "fout", "n * c"), ("n", "int"), ("c", "int"), ("divide", "int")]),
    ("nc_std", "items", "nc_std_item", "d",
     [("x", "fin", "n * d"), ("lab", "iin", "n"), ("cent", "fin", "n_classes * d"), ("std", "fout", "d"),
      ("n", "int"), ("d", "int"), ("n_classes", "int")]),
    # lane/neural-pass95: group_mean + nc_std + the dataset centroid in ONE
    # op over the features (one upload of X); nc_shrink_d takes that centroid
    ("nc_shrink_d", "items", "nc_shrink_d_item", "n_classes * d",
     [("dsc", "fin", "d"), ("cent", "fin", "n_classes * d"), ("nk", "fin", "n_classes"), ("std", "fin", "d"),
      ("res", "fout", "n_classes * d"), ("devs", "fout", "n_classes * d"), ("n", "int"), ("d", "int"),
      ("n_classes", "int"), ("do_shrink", "int"),
      ("med", "float"), ("shrink", "float")]),
    ("nc_shrink", "items", "nc_shrink_item", "n_classes * d",
     [("x", "fin", "n * d"), ("cent", "fin", "n_classes * d"), ("nk", "fin", "n_classes"), ("std", "fin", "d"),
      ("res", "fout", "n_classes * d"), ("devs", "fout", "n_classes * d"), ("n", "int"), ("d", "int"),
      ("n_classes", "int"), ("do_shrink", "int"),
      ("med", "float"), ("shrink", "float")]),
    ("nc_decision", "items", "nc_decision_item", "n * n_classes",
     [("q", "fin", "n * d"), ("cent", "fin", "n_classes * d"), ("std", "fin", "d"), ("prior", "fin", "n_classes"),
      ("res", "fout", "n * n_classes"), ("n", "int"), ("d", "int"), ("n_classes", "int")]),
    ("softmax", "items", "softmax_item", "n",
     [("x", "fin", "n * c"), ("res", "fout", "n * c"), ("n", "int"), ("c", "int")]),
    ("log_softmax", "items", "log_softmax_item", "n",
     [("x", "fin", "n * c"), ("res", "fout", "n * c"), ("n", "int"), ("c", "int")]),
    ("pcs", "items", "pcs_item", "n",
     [("x", "fin", "n * d_in"), ("hidx", "iin", "degree * nf"), ("hbit", "iin", "degree * nf"), ("res", "fout", "n * nc"),
      ("scr", "fscr", "n * 2 * nc"), ("n", "int"), ("d_in", "int"), ("nf", "int"), ("nc", "int"), ("degree", "int"),
      ("gamma", "float"), ("coef0", "float")]),
    ("achi2", "items", "achi2_item", "n * d",
     [("x", "fin", "n * d"), ("res", "fout", "n * d * (2 * steps - 1)"), ("n", "int"), ("d", "int"), ("steps", "int"),
      ("interval", "float")]),
    ("skew_weights", "items", "skew_weights_item", "count",
     [("z", "fin", "count"), ("res", "fout", "count"), ("count", "int")]),
    ("skew_transform", "items", "skew_transform_item", "n * nc",
     [("lx", "fin", "n * d"), ("w", "fin", "d * nc"), ("off", "fin", "nc"), ("res", "fout", "n * nc"),
      ("n", "int"), ("d", "int"), ("nc", "int")]),
    ("absdiff_sum", "items", [("absdiff_part_item", "xn_fold_blocks(count)"), ("absdiff_fin_item", "1")], None,
     [("a", "fin", "count"), ("b", "fin", "count"), ("res", "fout", "1"), ("part", "fscr", "xn_fold_blocks(count)"),
      ("count", "int")]),
    ("row_normalize", "items", "row_normalize_item", "n",
     [("a", "fin", "n * m"), ("res", "fout", "n * m"), ("n", "int"), ("m", "int")]),
    ("lp_clamp", "items", "lp_clamp_item", "n",
     [("ld", "fin", "n * c"), ("ystatic", "fin", "n * c"), ("unlabeled", "iin", "n"), ("res", "fout", "n * c"),
      ("n", "int"), ("c", "int")]),
    ("ls_clamp", "items", "ls_clamp_item", "count",
     [("ld", "fin", "count"), ("ystatic", "fin", "count"), ("res", "fout", "count"), ("count", "int"), ("alpha", "float")]),
    # TOMBSTONE: the per-cell `ls_laplacian` op and `ls_laplacian_item` (degrees refolded per cell; no product
    # caller: LabelSpreading runs col_degree + ls_laplacian_deg) deleted 2026-12-02 by lane/dead-ops; recoverable at 784e476c5c.
    ("knn_impute", "items", "knn_impute_item", "n * d",
     [("x", "fin", "n * d"), ("fx", "fin", "m * d"), ("best_d", "fscr", "n * d * k"), ("best_i", "iscr", "n * d * k"),
      ("res", "fout", "n * d"), ("n", "int"), ("m", "int"), ("d", "int"), ("k", "int"), ("weights", "int")]),
    ("col_degree", "items", "col_degree_item", "n",
     [("a", "fin", "n * n"), ("res", "fout", "n"), ("n", "int")]),
    ("ls_laplacian_deg", "items", "ls_laplacian_deg_item", "n * n",
     [("a", "fin", "n * n"), ("deg", "fin", "n"), ("res", "fout", "n * n"), ("n", "int")]),
    ("row_all_zero", "items", "row_all_zero_item", "n",
     [("a", "iin", "n * m"), ("res", "iout", "n"), ("n", "int"), ("m", "int")]),
    ("pcs_sketch", "items", "pcs_sketch_item", "n * degree",
     [("x", "fin", "n * d_in"), ("hidx", "iin", "degree * nf"), ("hbit", "iin", "degree * nf"),
      ("sk", "fout", "n * degree * nc"), ("n", "int"), ("d_in", "int"), ("nf", "int"), ("nc", "int"),
      ("degree", "int"), ("gamma", "float"), ("coef0", "float")]),
    ("pcs_conv", "items", "pcs_conv_item", "n * nc",
     [("acc", "fin", "n * nc"), ("sk", "fin", "n * degree * nc"), ("res", "fout", "n * nc"), ("n", "int"),
      ("nc", "int"), ("degree", "int"), ("p", "int")]),
    ("pcs_copy0", "items", "pcs_copy0_item", "n * nc",
     [("sk", "fin", "n * degree * nc"), ("res", "fout", "n * nc"), ("n", "int"), ("nc", "int"), ("degree", "int")]),
    ("knn_impute_cells", "items", "knn_impute_cell_item", "nc",
     [("cells", "iin", "nc"), ("x", "fin", "n * d"), ("fx", "fin", "m * d"), ("best_d", "fscr", "n * d * k"),
      ("best_i", "iscr", "n * d * k"), ("res", "finout", "n * d"), ("n", "int"), ("m", "int"), ("d", "int"),
      ("k", "int"), ("weights", "int"), ("nc", "int")]),
    # TOMBSTONE: the dense pagerank_step and cc_step ops (check-only: graph_check was their one caller; the
    # product runs graph_par.pr_step_csr and iter_device/iter_host.op_cc_iterate, which the check now holds)
    # deleted 2026-11-23 by lane/verify-gaps; recoverable at aecad68fb8.
    ("graph_symmetry", "items", [("graph_symmetry_row_item", "n"), ("graph_symmetry_fin_item", "1")], None,
     [("a", "fin", "n * n"), ("flags", "iout", "2"), ("rf", "iscr", "2 * n"), ("n", "int")]),
    ("svgp_var", "items", "svgp_var_item", "n",
     [("ksu", "fin", "n * m"), ("cmat", "fin", "m * m"), ("res", "fout", "n"), ("n", "int"), ("m", "int"), ("kdiag", "float")]),
    # cpu-gpu-cleanup w2-pyglue: NearestCentroid's manhattan medians by a
    # segmented (bitonic) sort per feature, and OneClassSVM's positive-weight
    # rows by a blocked flag/scan compaction (x_neighbors/sort_items.mojo)
    ("nc_median", "sort_items",
     [("nc_median_init_item", "d * p"), ("nc_median_step_item", "d * (p // 2)", "n_steps"),
      ("nc_median_pick_item", "n_classes * d")], None,
     [("x", "fin", "n * d"), ("lab", "iin", "n"), ("start", "iin", "n_classes + 1"), ("cent", "fout", "n_classes * d"),
      ("perm", "iscr", "d * p"), ("n", "int"), ("d", "int"), ("n_classes", "int"), ("p", "int"), ("n_steps", "int")]),
    # lane apple-fast-purity: LabelPropagation / NearestCentroid's per-row
    # argmax and NearestCentroid's median within-class std on the device
    ("row_argmax", "items", "row_argmax_item", "n",
     [("a", "fin", "n * m"), ("res", "iout", "n"), ("n", "int"), ("m", "int")]),
    ("nc_med_std", "sort_items",
     [("nc_med_std_init_item", "p"), ("nc_med_std_step_item", "p // 2", "n_steps"),
      ("nc_med_std_pick_item", "1")], None,
     [("std", "fin", "d"), ("res", "fout", "2"), ("key", "fscr", "p"), ("d", "int"), ("p", "int"), ("n_steps", "int")]),
    ("pos_compact", "sort_items",
     [("pos_count_item", "xn_fold_blocks(n)"), ("pos_scan_item", "1"), ("pos_emit_item", "xn_fold_blocks(n)")], None,
     [("w", "fin", "n"), ("rows", "iout", "n"), ("vals", "fout", "n"), ("info", "iout", "1"),
      ("part", "iscr", "xn_fold_blocks(n)"), ("n", "int")]),
    # lane apple-fast-py2mojo-neighbors (2026-10-03): the Python data loops
    # of _expansion_neighbors.py / neighbors.py as items
    # (x_neighbors/py2mojo_items.mojo)
    ("p2m_mask_value", "py2mojo_items", "p2m_mask_value_item", "count",
     [("x", "fin", "count"), ("res", "fout", "count"), ("count", "int"), ("want", "float")]),
    ("p2m_zero_cols", "py2mojo_items", "p2m_zero_cols_item", "n * d",
     [("x", "fin", "n * d"), ("flags", "iin", "d"), ("res", "fout", "n * d"), ("n", "int"), ("d", "int")]),
    ("p2m_nan_indicator", "py2mojo_items", "p2m_nan_indicator_item", "n * (c + q)",
     [("src", "fin", "n * d"), ("cur", "fin", "n * c"), ("cols", "iin", "q"), ("res", "fout", "n * (c + q)"),
      ("n", "int"), ("d", "int"), ("c", "int"), ("q", "int")]),
    ("p2m_sign_label", "py2mojo_items", "p2m_sign_label_item", "count",
     [("x", "fin", "count"), ("res", "iout", "count"), ("count", "int"), ("mode", "int"), ("thr", "float")]),
    ("p2m_relabel", "py2mojo_items",
     [("p2m_relabel_init_item", "n"), ("p2m_relabel_first_item", "n"), ("p2m_relabel_count_item", "xn_fold_blocks(n)"),
      ("p2m_relabel_scan_item", "1"), ("p2m_relabel_emit_item", "xn_fold_blocks(n)"), ("p2m_relabel_map_item", "n")], None,
     [("lab", "iin", "n"), ("res", "iout", "n"), ("info", "iout", "2"), ("first", "iscr", "n"), ("rk", "iscr", "n"),
      ("part", "iscr", "xn_fold_blocks(n)"), ("n", "int")]),
    # lane pyglue-numeric: NearestCentroid's class counts (an int32 atomic
    # add per row: the same counts in any order) and the all-columns
    # constant test (sklearn's ptp == 0) without a Python pass over X
    ("p2m_class_counts", "py2mojo_items",
     [("p2m_ccount_zero_item", "n_classes"), ("p2m_ccount_add_item", "n"), ("p2m_ccount_emit_item", "n_classes")], None,
     [("lab", "iin", "n"), ("nk", "fout", "n_classes"), ("info", "iout", "1"), ("cnt", "iscr", "n_classes"),
      ("n", "int"), ("n_classes", "int")]),
    ("p2m_const_cols", "py2mojo_items",
     [("p2m_const_init_item", "1"), ("p2m_const_cmp_item", "n * d")], None,
     [("x", "fin", "n * d"), ("flag", "iout", "1"), ("n", "int"), ("d", "int")]),
    # lane pyglue-numeric: LabelPropagation / LabelSpreading's label rows (the
    # one-hot rows without the unlabeled marker's code, the spreading rows
    # scaled by 1 - alpha, the unlabeled flags) from the native codes
    ("p2m_lp_labels", "py2mojo_items", "p2m_lp_labels_item", "n * c",
     [("codes", "iin", "n"), ("ld", "fout", "n * c"), ("ys", "fout", "n * c"), ("unl", "iout", "n"),
      ("n", "int"), ("c", "int"), ("skip", "int"), ("a", "float")]),
    ("p2m_fill", "py2mojo_items", "p2m_fill_item", "count",
     [("res", "fout", "count"), ("count", "int"), ("value", "float")]),
    ("p2m_iota", "py2mojo_items", "p2m_iota_item", "count",
     [("res", "iout", "count"), ("count", "int")]),
    # TOMBSTONE: p2m_negate_kernel, p2m_negate_item (dead native code: no launch site, no caller) deleted 2026-11-18 by lane/fx-dead-small; code recoverable at 7c1aad6561.
    # Restore: git apply experiments/removed/p2m_negate.patch
    ("p2m_transpose", "py2mojo_items", "p2m_transpose_item", "r * c",
     [("src", "fin", "r * c"), ("res", "fout", "r * c"), ("r", "int"), ("c", "int")]),
    ("p2m_transpose_i", "py2mojo_items", "p2m_transpose_i_item", "r * c",
     [("src", "iin", "r * c"), ("res", "iout", "r * c"), ("r", "int"), ("c", "int")]),
    ("p2m_row_sort", "py2mojo_items",
     [("p2m_row_sort_init_item", "p"), ("p2m_row_sort_step_item", "p // 2", "n_steps"), ("p2m_row_sort_emit_item", "nnz")], None,
     [("indptr", "iin", "nq + 1"), ("cols", "iin", "nnz"), ("dists", "fin", "nnz"), ("out_cols", "iout", "nnz"),
      ("out_d", "fout", "nnz"), ("perm", "iscr", "p"), ("rowid", "iscr", "nnz"), ("nq", "int"), ("nnz", "int"),
      ("p", "int"), ("n_steps", "int")]),
]

#: Hand-written resident drivers (x_neighbors/iter_device.mojo on the GPU,
#: x_neighbors/iter_host.mojo on the CPU): loops of the items above that keep
#: their buffers on the device between steps. Exported like any op.
CUSTOM_OPS = [
    # lane/neural-pass95: group_mean + nc_std + the dataset centroid (one
    # upload of X); a custom op since the follow-up so the device stages
    # rows for every (class, feature) chain (MI325X taxi: 351 ms on 11
    # threads, main 177)
    ("nc_stats", [("x", "fin", "n * d"), ("lab", "iin", "n"), ("nk", "fin", "n_classes"), ("cent", "fout", "n_classes * d"),
     ("std", "fout", "d"), ("dsc", "fout", "d"), ("n", "int"), ("d", "int"), ("n_classes", "int")]),
    ("lp_knn_graph", [("idx", "iin", "n * k"), ("cols", "iout", "n * k"), ("vals", "fout", "n * k"),
     ("n", "int"), ("m", "int"), ("k", "int"), ("variant", "int")]),
    ("lp_knn_product", [("cols", "iin", "n * k"), ("vals", "fin", "n * k"), ("x", "fin", "m * c"), ("res", "fout", "n * c"),
     ("n", "int"), ("m", "int"), ("k", "int"), ("c", "int")]),
    ("lp_iterate",
     [("g", "fin", "n * n"), ("ld", "finout", "n * c"), ("ystatic", "fin", "n * c"), ("unlabeled", "iin", "n"),
      ("info", "iout", "4"), ("n", "int"), ("c", "int"), ("max_iter", "int"), ("variant", "int"),
      ("tol_hi", "int"), ("tol_lo", "int"), ("alpha", "float")]),
    ("pr_iterate",
     [("q", "fin", "n * n"), ("x", "finout", "n"), ("p", "fin", "n"), ("dw", "fin", "n"), ("dangling", "iin", "n"),
      ("info", "iout", "2"), ("n", "int"), ("max_iter", "int"), ("thr_hi", "int"), ("thr_lo", "int"),
      ("alpha", "float")]),
    # PageRank's power iteration over the column lists of the dense adjacency,
    # built and iterated on the device (lane hr-graph, x_neighbors/graph_par.mojo)
    ("pr_iterate_sparse",
     [("a", "fin", "n * n"), ("x", "finout", "n"), ("p", "fin", "n"), ("dw", "fin", "n"), ("info", "iout", "2"),
      ("n", "int"), ("max_iter", "int"), ("thr_hi", "int"), ("thr_lo", "int"), ("binary", "int"),
      ("alpha", "float")]),
    ("pcs_resident",
     [("x", "fin", "n * d_in"), ("hidx", "iin", "degree * nf"), ("hbit", "iin", "degree * nf"), ("res", "fout", "n * nc"),
      ("n", "int"), ("d_in", "int"), ("nf", "int"), ("nc", "int"), ("degree", "int"), ("gamma", "float"),
      ("coef0", "float")]),
    ("knn_sq_tiled",
     [("x", "fin", "n * d"), ("y", "fin", "m * d"), ("dist", "fout", "n * k"), ("idx", "iout", "n * k"),
      ("n", "int"), ("m", "int"), ("d", "int"), ("k", "int"), ("exclude_self", "int")]),
    ("knn_impute_tiled",
     [("cells", "iin", "nc"), ("x", "fin", "n * d"), ("fx", "fin", "m * d"), ("res", "finout", "n * d"),
      ("n", "int"), ("m", "int"), ("d", "int"), ("k", "int"), ("weights", "int"), ("nc", "int")]),
    ("cc_iterate",
     [("a", "fin", "n * n"), ("lab", "iinout", "n"), ("info", "iout", "1"), ("n", "int")]),
    # lane/neural-pass69 (2026-10-01): the same rounds from a CSR adjacency
    # (indptr n + 1, indices nnz, int32), no dense matrix anywhere
    ("cc_iterate_csr",
     [("indptr", "iin", "n + 1"), ("indices", "iin", "nnz"), ("lab", "iinout", "n"), ("info", "iout", "1"),
      ("n", "int"), ("nnz", "int")]),
    # lane/neural-pass71 (2026-10-01): the NaN cells of an n x d matrix in
    # one host pass (flat indices ascending, the NaN count per column, the
    # count): KNNImputer's mask without a Python walk of every cell
    ("nan_cells",
     [("x", "fin", "n * d"), ("cells", "iout", "n * d"), ("colmiss", "iout", "d"), ("info", "iout", "1"),
      ("n", "int"), ("d", "int")]),
    # lane/py-dn-kern (2026-09-28): the fused kernel chains (the kernel
    # matrix stays on the device, per row tile; only the output comes back)
    ("kpca_transform",
     [("q", "fin", "nq * d"), ("fitx", "fin", "nf * d"), ("fit_cols", "fin", "nf"), ("fit_all", "fin", "1"),
      ("alphas", "fin", "nf * c"), ("res", "fout", "nq * c"),
      ("nq", "int"), ("nf", "int"), ("d", "int"), ("c", "int"), ("kind", "int"), ("degree", "int"),
      ("gamma", "float"), ("coef0", "float"), ("s", "float")]),
    ("kernel_matmul",
     [("q", "fin", "n * d"), ("y", "fin", "m * d"), ("w", "fin", "m * c"), ("res", "fout", "n * c"),
      ("n", "int"), ("m", "int"), ("d", "int"), ("c", "int"), ("kind", "int"), ("degree", "int"),
      ("gamma", "float"), ("coef0", "float")]),
    # lane/neural-pass106 + lane/cgr-kernel: SVGP.fit in float-float
    # (x_neighbors/svgp_ff.mojo) as one resident chain: Kuu, B and b stay on
    # the device between the statistics and the solve
    ("svgp_fit_ff",
     [("x", "fin", "n * d"), ("z", "fin", "m * d"), ("y", "fin", "n"), ("alpha", "fout", "m"),
      ("cmat", "fout", "m * m"), ("qmu", "fout", "m"), ("qsqrt", "fout", "m * m"), ("info", "fout", "2"),
      ("n", "int"), ("m", "int"), ("d", "int"),
      ("gamma", "float"), ("variance", "float"), ("noise", "float"), ("jitter", "float"), ("kdiag", "float")]),
    ("svgp_predict",
     [("q", "fin", "n * d"), ("z", "fin", "m * d"), ("alpha", "fin", "m"), ("cmat", "fin", "m * m"),
      ("mean", "fout", "n"), ("var_", "fout", "n"),
      ("n", "int"), ("m", "int"), ("d", "int"), ("gamma", "float"), ("variance", "float"), ("kdiag", "float")]),
    # lane/apple-fast-neighbors2 (2026-10-02), FAST tier only: LabelPropagation
    # / LabelSpreading's fit loop over the compact kNN graph (cols, vals of
    # lp_knn_graph) resident on the device (MOJOLEARN_LP_FAST_RESIDENT=1)
    ("lp_iterate_knn",
     [("cols", "iin", "n * k"), ("vals", "fin", "n * k"), ("ld", "finout", "n * c"), ("ystatic", "fin", "n * c"),
      ("unlabeled", "iin", "n"), ("info", "iout", "4"), ("n", "int"), ("k", "int"), ("c", "int"), ("max_iter", "int"),
      ("variant", "int"), ("tol_hi", "int"), ("tol_lo", "int"), ("alpha", "float")]),
]

#: lane/neural-pass72: scratch ops whose item slices the scratch by its own
#: index (knn_impute: best_d + t * k; knn_impute_cells: per cell; pcs: scr
#: + t * 2 * nc), so the shared list is per-item storage and the items run
#: over host tasks like the scratch-free ones. svgp is one item.
PAR_SCRATCH_OK = {"knn_impute", "knn_impute_cells", "pcs"}
#: long serial folds (one item per feature): NearestCentroid's std (the
#: standalone group_mean op had no caller after the fused nc_stats fit and
#: was deleted by lane w3-cleanup). Its HOST driver keeps the
#: one-thread loop; its GPU driver always launches the items (the host
#: walk on GPU installs, `-D MOJOLEARN_XN_SERIAL_GPU` off, was removed in
#: cpu-gpu-cleanup c-xneighbors).
HOST_SERIAL = {"nc_std"}

#: lane/apple-fast-neighbors2 (2026-10-02): a FAST + Apple alternate for a
#: generated GPU driver, compiled only under its `-D <define>`
#: (tools/afc_ab_def.sh), default off: op -> (module, function, define).
#: The function takes op_<name>'s whole signature (no scratch) and replaces
#: the body; the host driver keeps the item, IDENTICAL compiles the driver
#: unchanged. (The svgp entry went with main's fused `svgp_fit_ff`, which
#: replaced the staged svgp op it swapped.)
FAST_ALT = {}

#: lane a8b-device-x-neighbors-rest (de9a048ac7, d59373ebbf): ops whose driver
#: takes the optional finite-test status slot, op -> (the tested buffer, its
#: word count). The host driver scans those words first (`xn_host_status`) and
#: returns at once when one is not finite. Added to the generator by lane
#: fx-audit-fixes (2026-11-18): the drivers had been edited by hand.
STATUS_OPS = {
    "sqdist": ("x", "n * d"), "kernel": ("x", "n * d"), "knn_sq": ("x", "n * d"),
    "nc_std": ("x", "n * d"), "nc_decision": ("q", "n * d"),
}
#: ops whose items keep their GPU kernels (x_neighbors/iter_device.mojo's
#: resident PolynomialCountSketch launches the pcs_* kernels) but have no op_*
#: driver: the drivers and exports were removed as dead doors (96bf2ce898).
KERNEL_ONLY = {"pcs_sketch", "pcs_conv", "pcs_copy0"}
#: ops whose drivers are internal callees only, with no binding export and no
#: native descriptor id (lane dead-ops, 2026-12-02: their one-op doors had no
#: product caller after MOJOLEARN_XN_OLD_ITEMS went): `knn_sq` is the GPU
#: fallback of iter_device.op_knn_sq_tiled and the host column of
#: iter_host.op_knn_sq_tiled; `knn_impute_cells` is the wide-d fallback and the
#: host column of op_knn_impute_tiled; `pcs` is the host column of
#: iter_host.op_pcs_resident.
NO_EXPORT = {"knn_sq", "knn_impute_cells", "pcs"}
#: of those, ops with no GPU driver (the device runs iter_device.op_pcs_resident's pcs_* kernels).
HOST_ONLY = {"pcs"}


HDR = "# SPDX-License-Identifier: Apache-2.0\n# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632\n"
GEN = "# GENERATED by x_neighbors/gen.py from its OPS table; edit the table, not this file.\n"


#: Ops with hand-written drivers (lane hr-graph, 2026-10-02): op -> (device
#: module, host module, params as CUSTOM_OPS), each module defining
#: `op_<name>`; the bindings import the two drivers (x_neighbors/graph_par.mojo:
#: the parallel items in a fixed order, run as threads on the device and in
#: order on the host).
OWN_DRIVERS = {
    # OneClassSVM's SMO (cpu-gpu-cleanup c-xneighbors): every iteration's
    # working-set scans and gradient update run over the grid
    # (x_neighbors/ocsvm_dev.mojo); the host column runs `ocsvm_smo_item`.
    "ocsvm": ("ocsvm_dev", "ocsvm_host",
              [("q", "fin", "n * n"), ("cv", "fin", "n"), ("alpha", "finout", "n"), ("info", "fout", "1"), ("iters", "iout", "1"),
               ("n", "int"), ("eps", "float"), ("max_iter", "int")]),
    "louvain": ("graph_dev", "graph_host",
                [("a", "fin", "n * n"), ("labels", "iout", "n"), ("info", "fout", "2"),
                 ("n", "int"), ("max_level", "int"), ("resolution", "float"), ("threshold", "float")]),
    # lane gap-graph (2026-10-08, plan gaps-2026-10-08 (git history) 5.1/5.2): the
    # CSR entries. `vals` is read only when has_vals (a length-1 dummy
    # otherwise); x / p / dw only when their uniform flag is 0.
    "pr_csr": ("graph_dev", "graph_host",
               [("indptr", "iin", "n + 1"), ("indices", "iin", "nnz"), ("vals", "fin", "nnz"), ("x", "finout", "n"),
                ("p", "fin", "n"), ("dw", "fin", "n"), ("info", "iout", "2"),
                ("n", "int"), ("nnz", "int"), ("has_vals", "int"), ("max_iter", "int"), ("thr_hi", "int"),
                ("thr_lo", "int"), ("binary", "int"), ("x_uniform", "int"), ("p_uniform", "int"),
                ("dw_uniform", "int"), ("alpha", "float")]),
    "louvain_csr": ("graph_dev", "graph_host",
                    [("indptr", "iin", "n + 1"), ("indices", "iin", "nnz"), ("vals", "fin", "nnz"),
                     ("labels", "iout", "n"), ("info", "fout", "2"),
                     ("n", "int"), ("nnz", "int"), ("has_vals", "int"), ("max_level", "int"),
                     ("resolution", "float"), ("threshold", "float")]),
}


def split(params):
    bufs = [p for p in params if p[1] not in ("int", "float")]
    scal = [p for p in params if p[1] in ("int", "float")]
    return bufs, scal


def stages(item, count):
    """An op's stages as (item, count, loop or None)."""
    if isinstance(item, str):
        return [(item, count, None)]
    return [(st[0], st[1], st[2] if len(st) > 2 else None) for st in item]


def imports(kind):
    mods = {"items": ["xn_fold_blocks"]}
    for name, mod, item, count, params in OPS:
        for it, _, _ in stages(item, count):
            mods.setdefault(mod, []).append(it)
    lines = []
    for mod, items in mods.items():
        # FP and IP once, from the first module (every item module defines the same two)
        lines.append(f"from x_neighbors.{mod} import {'' if lines else 'FP, IP, '}{', '.join(items)}")
    return "\n".join(lines) + "\n"


def is_int_buf(kind):
    return kind.startswith("i")


def device():
    s = [HDR, GEN, '"""The neighbors lane\'s GPU drivers (see x_neighbors/gen.py)."""\n',
         "from max.gpu import block_idx, block_dim, thread_idx\n",
         "from core.device_plan import DevicePlan\n",
         "from core.neural_context import process_ctx\n",
         "from max.gpu.host import DeviceBuffer, DeviceContext\n",
         "from std.sys.compile import is_defined\n",
         "from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, NUMERIC_FAST\n",
         "from core.accelerator_target import TARGET_HAS_APPLE_GPU\n",
         "from core.fold_x_device import fold_x_fill\n", imports("device"),
         """
comptime BLOCK = 128


comptime _CTX_NAME = "MojolearnXNeighborsContextIdenticalV4" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXNeighborsContextFastV4"


def xn_ctx() raises -> DeviceContext:
    # Native descriptor calls release the GIL. The shared owner synchronizes
    # first construction and publishes the process-lifetime context before
    # other callers read it. Root zero retains this family's device choice;
    # it does not consult a newly bound thread plan or create per-call contexts.
    var plan = DevicePlan("", 1, 0, List[Int](), False)
    return process_ctx[_CTX_NAME](plan)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(count: Int) -> Int:
    return (count + BLOCK - 1) // BLOCK if count > 0 else 1


def _buf(ctx: DeviceContext, addr: Int, count: Int, upload: Bool) raises -> DeviceBuffer[DType.float32]:
    # THE FOLD X WORD (core/fold_x_device.mojo; lane vdf-scope-cluster3): a NEGATIVE `addr` names a slot of the
    # x_prep store holding a model-selection fold's rows, taken on the device by the member
    # (core/member_fold_x.mojo); the upload is then one device-to-device copy of its first `count` words on this
    # stream, the same bytes as the host gather's upload. A host address is never negative.
    var buf = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
    if upload and count > 0:
        if addr < 0:
            fold_x_fill(ctx, buf, addr, count)
        else:
            ctx.enqueue_copy(dst_buf=buf, src_ptr=FP(unsafe_from_address=addr))
    return buf^


def _buf_i(ctx: DeviceContext, addr: Int, count: Int, upload: Bool) raises -> DeviceBuffer[DType.int32]:
    var buf = ctx.enqueue_create_buffer[DType.int32](count if count > 0 else 1)
    if upload and count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=IP(unsafe_from_address=addr))
    return buf^


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], addr: Int, count: Int) raises:
    # one device-to-host DMA of the result; no host-thread staging copy
    if count > 0:
        ctx.enqueue_copy(dst_ptr=FP(unsafe_from_address=addr), src_buf=buf)


def _down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], addr: Int, count: Int) raises:
    if count > 0:
        ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=addr), src_buf=buf)


@always_inline
def _f(addr: Int) -> FP:
    return FP(unsafe_from_address=addr)


@always_inline
def _i(addr: Int) -> IP:
    return IP(unsafe_from_address=addr)
"""]
    for name, mod, item, count, params in OPS:
        if name in HOST_ONLY:
            continue
        bufs, scal = split(params)
        kp = [f"{b[0]}: {'IP' if is_int_buf(b[1]) else 'FP'}" for b in bufs]
        kp += [f"{p[0]}_: {'Int64' if p[1] == 'int' else 'Float32'}" for p in scal]
        conv = "".join(f"    var {p[0]} = Int({p[0]}_)\n" if p[1] == "int" else f"    var {p[0]} = {p[0]}_\n" for p in scal)
        call = ", ".join(["t"] + [b[0] for b in bufs] + [p[0] for p in scal])
        if not isinstance(item, str):
            # a staged op: one kernel per stage
            for si, (it, ct, lp) in enumerate(stages(item, count)):
                skp = kp + (["lj_: Int64"] if lp else [])
                sconv = conv + ("    var lj = Int(lj_)\n" if lp else "")
                scall = ", ".join(["t"] + (["lj"] if lp else []) + [b[0] for b in bufs] + [p[0] for p in scal])
                s.append(f"\n\ndef {name}_k{si}({', '.join(skp)}):\n{sconv}    var t = _tid()\n    if t < {ct}:\n        {it}({scall})\n")
        else:
            s.append(f"\n\ndef {name}_kernel({', '.join(kp)}):\n{conv}    var t = _tid()\n    if t < {count}:\n        {item}({call})\n")
        if name in KERNEL_ONLY:
            continue
        # driver
        dp = [f"{b[0]}: Int" for b in bufs if b[1] not in ("fscr", "iscr")]
        dp += [f"{p[0]}: {'Int' if p[1] == 'int' else 'Float32'}" for p in scal]
        body = "    var ctx = xn_ctx()\n"
        if name in FAST_ALT:
            am, af, ad = FAST_ALT[name]
            al = ", ".join([b[0] for b in bufs if b[1] not in ("fscr", "iscr")] + [p[0] for p in scal])
            body = (f"    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and is_defined[\"{ad}\"]():\n"
                    f"        from x_neighbors.{am} import {af}\n"
                    f"        {af}({al})\n        return\n" + body)
        for b in bufs:
            up = "True" if b[1] in ("fin", "finout", "iin", "iinout") else "False"
            addr = "0" if b[1] in ("fscr", "iscr") else b[0]
            fn = "_buf_i" if is_int_buf(b[1]) else "_buf"
            body += f"    var d_{b[0]} = {fn}(ctx, {addr}, {b[2]}, {up})\n"
        args = [f"d_{b[0]}.unsafe_ptr()" for b in bufs] + [f"Int64({p[0]})" if p[1] == "int" else p[0] for p in scal]
        if not isinstance(item, str):
            for si, (it, ct, lp) in enumerate(stages(item, count)):
                launch = (f"ctx.enqueue_function[{name}_k{si}](\n        {', '.join(args + (['Int64(lj)'] if lp else []))},\n"
                          f"        grid_dim=_grid({ct}), block_dim=(BLOCK if {ct} > 1 else 1),\n    )\n")
                if lp:
                    body += f"    for lj in range({lp}):\n        " + launch.replace("\n    ", "\n        ")
                else:
                    body += "    " + launch
        else:
            body += f"    ctx.enqueue_function[{name}_kernel](\n        {', '.join(args)},\n        grid_dim=_grid({count}), block_dim=(BLOCK if {count} > 1 else 1),\n    )\n"
        for b in bufs:
            if b[1] in ("fout", "finout", "iout", "iinout"):
                fn = "_down_i" if is_int_buf(b[1]) else "_down"
                body += f"    {fn}(ctx, d_{b[0]}, {b[0]}, {b[2]})\n"
        body += "    ctx.synchronize()\n"
        for b in bufs:
            body += f"    _ = d_{b[0]}^\n"
        body += "    _ = ctx^\n"
        s.append(f"\n\ndef op_{name}({', '.join(dp)}) raises:\n{body}")
    return "".join(s)


def host():
    s = [HDR, GEN, '"""The neighbors lane\'s CPU drivers: host loops over the SAME items (see x_neighbors/gen.py)."""\n',
         "from std.sys.compile import is_defined\n",
         "from core.host_parallel import host_parallelize\n",
         "from std.memory import unsafe_memcpy\n",
         "from core.host_finite_scan import host_finite_status\n",
         "from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work\n",
         _host_imports(), """
#: the host gate's negative control (`MOJOLEARN_HOST_SABOTAGE`): every op's
#: first float output moves by 1e-3 in its first element
comptime X_NEIGHBORS_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


# TOMBSTONE: MOJOLEARN_XN_HOST_SERIAL (env arm: every op's items on one thread, the loop before lane/neural-pass72;
# DECIDED by the HARD RULE "write code to run in parallel" and the 2026-11-15 rule that an unmeasured opt-in arm is
# deleted; no A/B on record) deleted 2026-11-18 by lane/fx-env-dead; code recoverable at 0c65d61fed.
# Restore: git apply experiments/removed/MOJOLEARN_XN_HOST_SERIAL.patch


#: lane/neural-pass72 (2026-10-01): f(t) for t in [0, count), the items cut
#: over host tasks by count only. An item is one device thread's work and
#: writes only its own cells, so the task count and the cut move no bit; the
#: ops with a shared scratch list and the HOST_SERIAL folds keep the
#: one-thread loop. Lane perf-host-grain (2026-11-06): `work` is the op's
#: scalar element operations (gen.py `host_work`: elements touched, or the
#: pairwise product for a distance / matmul / reduction item), and a call
#: below the grain floor (`core/host_predict_threads.mojo::
#: HOST_MIN_TASK_WORK`) runs its items on the calling thread instead of
#: waking pool workers; 0 means unknown (no floor). Items are
#: row-independent, so this moves no bit.
def _items[F: def(Int) -> None](ref f: F, count: Int, work: Int = 0):
    if count <= 0:
        return
    var tasks = host_predict_task_count_work(count, work)
    if tasks <= 1:
        for t in range(count):
            f(t)
        return
    var part = host_predict_chunk(count, tasks)
    def _task(k: Int) {imm f, imm part, imm count}:
        var lo = k * part
        var hi = min(lo + part, count)
        for t in range(lo, hi):
            f(t)
    host_parallelize(_task, tasks)


@always_inline
def _f(addr: Int) -> FP:
    return FP(unsafe_from_address=addr)


@always_inline
def _i(addr: Int) -> IP:
    return IP(unsafe_from_address=addr)


def xn_host_status(x: Int, count: Int, status: Int) raises -> Bool:
    \"\"\"The CPU column's answer to an op's status slot (lane
    a8b-device-x-neighbors-rest; the GPU column tests the words behind its
    upload, x_neighbors/device_ops.mojo `xn_finite_behind`): when `status` (a
    host int32 address) is not 0, one parallel SIMD scan of the `count`
    words at `x` (core/host_finite_scan.mojo) is written to it, 0 finite, 1
    a NaN or an infinity. True when the op may run (no word asked, or every
    word finite); a flagged op returns at once and the door refuses.\"\"\"
    if status == 0 or count <= 0:
        return True
    if status < 0 or status % 4 != 0:
        raise Error("x_neighbors: the status address must be a positive int32-aligned address")
    # parallel: host_finite_status splits the words across the host's cores
    var word = host_finite_status(x, count)
    IP(unsafe_from_address=status).unsafe_store(0, word)
    return word == 0
"""]
    for name, mod, item, count, params in OPS:
        if name in KERNEL_ONLY:
            continue
        bufs, scal = split(params)
        dp = [f"{b[0]}: Int" for b in bufs if b[1] not in ("fscr", "iscr")]
        dp += [f"{p[0]}: {'Int' if p[1] == 'int' else 'Float32'}" for p in scal]
        body = host_loop(item, count, bufs, scal, name, par=True)
        if name in HOST_BEFORE_ITEMS:
            at = body.index("    def _item(")
            body = body[:at] + HOST_BEFORE_ITEMS[name] + body[at:]
        head = f"def op_{name}({', '.join(dp)}) raises:"
        if name in STATUS_OPS:
            tested, words = STATUS_OPS[name]
            body = f"    if not xn_host_status({tested}, {words}, status):\n        return\n" + body
            head = f"def op_{name}({', '.join(dp)}, status: Int = 0) raises:"
            if len(head) > 120:
                head = f"def op_{name}({', '.join(dp)},\n{' ' * len(f'def op_{name}(')}status: Int = 0) raises:"
        outs = [b for b in bufs if b[1] in ("fout", "finout")]
        if outs:
            b = outs[0]
            body += f"    comptime if X_NEIGHBORS_HOST_SABOTAGE:\n        if ({b[2]}) > 0:\n            _f({b[0]}).unsafe_store(0, _f({b[0]}).unsafe_load(0) + Float32(1e-3))\n"
        for b in bufs:
            if b[1] in ("fscr", "iscr"):
                body += f"    _ = s_{b[0]}^\n"
        s.append(f"\n\n{head}\n{body}")
        if name in HOST_AFTER:
            s.append(HOST_AFTER[name])
    s.append(HOST_TAIL)
    return "".join(s)


def _host_imports():
    """`imports("host")` with the hand-written float64 softmax item after the
    first (x_neighbors.items) line."""
    first, rest = imports("host").split("\n", 1)
    return first + "\n" + "from x_neighbors.proba64_nc import softmax64_item\n" + rest


#: Hand-written host drivers, emitted verbatim (lane fx-audit-fixes,
#: 2026-11-18, copied from the checked-in host_ops.mojo they were edited
#: into): op -> the text emitted right after that op's driver.
HOST_AFTER = {
    # the dead native entries' tombstone, kept where it was written into host_ops.mojo
    "ls_clamp": '''

# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
''',
    "softmax": '''

def op_softmax64(x: Int, res: Int, n: Int, c: Int) raises:
    """Lane apple-fast-q-clf, NC_PROBA64 (x_neighbors/proba64_nc.mojo)."""
    var p_x = _f(x)
    var p_res = _f(res)
    def _item(t: Int) {imm p_x, imm p_res, imm n, imm c}:
        softmax64_item(t, p_x, p_res, n, c)
    _items(_item, n, ((n * c) + (n * c)))
''',
}

#: Hand-written statements emitted in an op's host driver right before its
#: item closure (lane dead-ops, 2026-12-02, copied from host_ops.mojo, where
#: lane vdf-scope-cluster6 had written them by hand): op -> the text.
HOST_BEFORE_ITEMS = {
    "knn_impute_cells": """    # A present cell keeps x: res starts as x (the device ops' copy; lane vdf-scope-cluster6).
    if n * d > 0:
        unsafe_memcpy(dest=p_res, src=p_x, count=n * d)
""",
}

#: The host column's fused queries (lane ne3-g-svc-gp-neighbors, N324/N327),
#: hand-written over the generated drivers; emitted verbatim at the end.
HOST_TAIL = '''

# ---------------------------------------------- NearestCentroid fused queries
# Lane ne3-g-svc-gp-neighbors (N327): the host column of the device
# op_nc_labels / op_nc_proba. Each runs the host ops the caller ran one by
# one, in the same order and with the same words (sabotage hooks included),
# over a scratch matrix: the same bits.
comptime XN_NC_SQDIST = 0
comptime XN_NC_L1DIST = 1
comptime XN_NC_DECISION = 2
comptime XN_NC_SOFTMAX = 0
comptime XN_NC_LOG_SOFTMAX = 1
comptime XN_NC_SOFTMAX64 = 2


def op_nc_labels(q: Int, cent: Int, std: Int, prior: Int, codes: Int, n: Int, d: Int, c: Int, mode: Int,
                 status: Int = 0) raises:
    if not xn_host_status(q, n * d, status):
        return
    var mat = List[Float32](length=max(n * c, 1), fill=Float32(0))
    var mp = Int(mat.unsafe_ptr())
    if mode == XN_NC_DECISION:
        op_nc_decision(q, cent, std, prior, mp, n, d, c)
        if n > 0:
            op_row_argmax(mp, codes, n, c)
    else:
        if mode == XN_NC_SQDIST:
            op_sqdist(q, cent, mp, n, c, d)
        else:
            op_l1dist(q, cent, mp, n, c, d)
        var dist = List[Float32](length=max(n, 1), fill=Float32(0))
        op_knn_select(mp, Int(dist.unsafe_ptr()), codes, n, c, 1, 0)
        _ = dist^
    _ = mat^


def op_nc_proba(q: Int, cent: Int, std: Int, prior: Int, res: Int, n: Int, d: Int, c: Int, mode: Int,
                status: Int = 0) raises:
    if not xn_host_status(q, n * d, status):
        return
    var mat = List[Float32](length=max(n * c, 1), fill=Float32(0))
    var mp = Int(mat.unsafe_ptr())
    op_nc_decision(q, cent, std, prior, mp, n, d, c)
    if mode == XN_NC_SOFTMAX:
        op_softmax(mp, res, n, c)
    elif mode == XN_NC_LOG_SOFTMAX:
        op_log_softmax(mp, res, n, c)
    else:
        op_softmax64(mp, res, n, c)
    _ = mat^


# ------------------------------------------- label propagation dense queries
def op_lp_dense_proba(q: Int, xfit: Int, dist: Int, res: Int, codes: Int, nq: Int, n: Int, d: Int, c: Int,
                      kind: Int, gamma: Float32, coef0: Float32, want_codes: Int, status: Int = 0) raises:
    """The host column of the device op (lane ne3-g-svc-gp-neighbors, N324):
    op_kernel, op_matmul, op_row_normalize (and op_row_argmax with
    `want_codes`) in that order over scratch buffers, the ops the caller ran
    one by one (sabotage hooks included): the same bits."""
    if not xn_host_status(q, nq * d, status):
        return
    var kb = List[Float32](length=max(nq * n, 1), fill=Float32(0))
    var pb = List[Float32](length=max(nq * c, 1), fill=Float32(0))
    var rb = List[Float32](length=max(nq * c, 1), fill=Float32(0))
    var ka = Int(kb.unsafe_ptr())
    var pa = Int(pb.unsafe_ptr())
    var out = Int(rb.unsafe_ptr()) if want_codes != 0 else res
    op_kernel(q, xfit, ka, nq, n, d, kind, gamma, coef0, 0)
    op_matmul(ka, dist, pa, nq, n, c)
    op_row_normalize(pa, out, nq, c)
    if want_codes != 0 and nq > 0:
        op_row_argmax(out, codes, nq, c)
    _ = kb^
    _ = pb^
    _ = rb^
'''


#: lane perf-host-grain (2026-11-06): the whole call's scalar work for the
#: ops whose item loops over an inner length the buffers do not show (a
#: pairwise distance, a dot product, a per-item reduction over a third
#: axis). Every other op is costed at its elements touched (`host_work`).
HOST_ITEM_WORK = {
    "sqdist": "n * m * d", "nan_sqdist": "n * m * d", "l1dist": "n * m * d", "kernel": "n * m * d",
    "matmul": "n * m * k", "knn_sq": "n * m * d", "nc_decision": "n * n_classes * d",
    "nc_shrink": "n_classes * d * n", "skew_transform": "n * nc * d", "svgp_var": "n * m * m",
    "knn_impute": "n * d * m * d", "knn_impute_cells": "nc * m * d",
}


def host_work(name, bufs):
    """The `work` argument of `_items` for op `name`: HOST_ITEM_WORK's
    expression, else the sum of the op's input and output buffer sizes."""
    if name in HOST_ITEM_WORK:
        return f"({HOST_ITEM_WORK[name]})"
    sizes = [f"({b[2]})" for b in bufs if b[1] in ("fin", "iin", "finout", "fout", "iout")]
    return "(" + " + ".join(sizes) + ")" if sizes else "0"


def host_loop(item, count, bufs, scal, name=None, par=False):
    """The host driver's body up to the loop: scratch Lists, then the item
    over every t (shared by the host drivers).
    """
    if True:
        body = ""
        for b in bufs:
            if b[1] == "fscr":
                body += f"    var s_{b[0]} = List[Float32](length=({b[2]}) if ({b[2]}) > 0 else 1, fill=Float32(0))\n"
            if b[1] == "iscr":
                body += f"    var s_{b[0]} = List[Int32](length=({b[2]}) if ({b[2]}) > 0 else 1, fill=Int32(0))\n"
        ptrs = []
        for b in bufs:
            if b[1] == "fscr":
                ptrs.append(f"FP(unsafe_from_address=Int(s_{b[0]}.unsafe_ptr()))")
            elif b[1] == "iscr":
                ptrs.append(f"IP(unsafe_from_address=Int(s_{b[0]}.unsafe_ptr()))")
            else:
                ptrs.append(f"_i({b[0]})" if is_int_buf(b[1]) else f"_f({b[0]})")
        if not isinstance(item, str):
            # a staged op: its stages' items in order, the device's order
            for it, ct, lp in stages(item, count):
                call = ", ".join(["t"] + (["lj"] if lp else []) + ptrs + [p[0] for p in scal])
                if lp:
                    body += f"    for lj in range({lp}):\n        for t in range({ct}):\n            {it}({call})\n"
                else:
                    body += f"    for t in range({ct}):\n        {it}({call})\n"
            return body
        call = ", ".join(["t"] + ptrs + [p[0] for p in scal])
        scratch = any(b[1] in ("fscr", "iscr") for b in bufs) and name not in PAR_SCRATCH_OK
        if par and not scratch and name not in HOST_SERIAL:
            # lane/neural-pass72: the items over host tasks (`_items`)
            binds = [b[0] for b in bufs]
            for b, ptr in zip(bufs, ptrs):
                body += f"    var p_{b[0]} = {ptr}\n"
            caps = ", ".join([f"imm p_{b}" for b in binds] + [f"imm {p[0]}" for p in scal])
            pcall = ", ".join(["t"] + [f"p_{b}" for b in binds] + [p[0] for p in scal])
            body += f"    def _item(t: Int) {{{caps}}}:\n        {item}({pcall})\n"
            body += f"    _items(_item, {count}, {host_work(name, bufs)})\n"
            return body
        body += f"    for t in range({count}):\n        {item}({call})\n"
        return body


def wrappers():
    s = ["""

def _a(v: PythonObject, k: Int) raises -> Int:
    var x = Int(py=v[k])
    if x == 0:
        raise Error("x_neighbors: null buffer address")
    return x


def _n(v: PythonObject, k: Int) raises -> Int:
    var x = Int(py=v[k])
    if x < 0:
        raise Error("x_neighbors: a negative size was passed")
    return x


def _f(v: PythonObject, k: Int) raises -> Float32:
    return Float32(Float64(py=v[k]))


def x_neighbors_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))
"""]
    for name, params in [(o[0], o[4]) for o in OPS if o[0] not in NO_EXPORT] + CUSTOM_OPS + [(k, v[2]) for k, v in OWN_DRIVERS.items()]:
        bufs, scal = split(params)
        lines = []
        ai = 0
        for b in bufs:
            if b[1] in ("fscr", "iscr"):
                continue
            lines.append(f"    var v_{b[0]} = _a(a_, {ai})")
            ai += 1
        ii = fi = 0
        for p in scal:
            if p[1] == "int":
                lines.append(f"    var v_{p[0]} = _n(i_, {ii})")
                ii += 1
            else:
                lines.append(f"    var v_{p[0]} = _f(f_, {fi})")
                fi += 1
        args = ["v_" + b[0] for b in bufs if b[1] not in ("fscr", "iscr")] + ["v_" + p[0] for p in scal]
        body = "\n".join(lines)
        s.append(f"\n\ndef {name}_binding(a_: PythonObject, i_: PythonObject, f_: PythonObject) raises -> PythonObject:\n"
                 f"{body}\n    with GILReleased(Python()):\n        op_{name}({', '.join(args)})\n    return PythonObject(None)\n")
    reg = "".join(f'    m.def_function[{name}_binding]("xn_{name}")\n' for name in [o[0] for o in OPS if o[0] not in NO_EXPORT] + [c[0] for c in CUSTOM_OPS] + list(OWN_DRIVERS))
    s.append(f"""

comptime _KPCA_NEIGHBOR_API_NAME = (("MojolearnKPCANeighborDevice" if KPCA_NEIGHBOR_DEVICE else "MojolearnKPCANeighborHost")
    + ("IdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "FastV1"))
comptime KPCA_NEIGHBOR_API = SharedSlot[KPCAProviderAPI[KPCANeighborInfo[KPCA_NEIGHBOR_DEVICE, KPCA_NEIGHBOR_RESIDENT]], _KPCA_NEIGHBOR_API_NAME]


def kpca_neighbors_native_api_binding() raises -> PythonObject:
    var table = KPCA_NEIGHBOR_API.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


comptime _OC_RESIDENT_API_NAME = (("MojolearnOcResidentDevice" if OC_RESIDENT_DEVICE else "MojolearnOcResidentHost")
    + ("IdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "FastV1"))
comptime OC_RESIDENT_API = SharedSlot[OcResidentAPI[OcResidentBackend], _OC_RESIDENT_API_NAME]


def ocsvm_resident_native_api_binding() raises -> PythonObject:
    var table = OC_RESIDENT_API.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def x_neighbors_native_api_binding() raises -> PythonObject:
    var table = XN_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


def _add_ops(mut m: PythonModuleBuilder) raises:
    m.def_function[x_neighbors_native_api_binding]("x_neighbors_native_api_v1")
    m.def_function[ocsvm_resident_native_api_binding]("ocsvm_resident_native_api_v1")
    m.def_function[kpca_neighbors_native_api_binding]("kpca_neighbors_native_api_v1")
{reg}    m.def_function[x_neighbors_numeric_mode_binding]("x_neighbors_numeric_mode")
""")
    return "".join(s)


BIND_HEAD = """from core.shared_slot import SharedSlot
from core.kpca_native_api import KPCAProviderAPI
from core.ocsvm_resident_api import OcResidentAPI
from core.kpca_native_info import KPCANeighborInfo
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from checks.numerics import GLOBAL_NUMERIC_MODE
"""


def own_imports(col):
    """The bindings' imports of the hand-written drivers (OWN_DRIVERS)."""
    return "".join(f"from x_neighbors.{mods[col]} import op_{name}\n" for name, mods in OWN_DRIVERS.items())


def gpu_binding():
    ops = ", ".join(f"op_{o[0]}" for o in OPS if o[0] not in NO_EXPORT)
    return (HDR + GEN + '"""THE NEIGHBORS EXPANSION LANE\'S GPU BINDING:\nevery export is xn_<op>(addresses, ints, floats) over x_neighbors/device_ops.mojo."""\n'
            + BIND_HEAD + "from x_neighbors.native_descriptor_device import XN_NATIVE_API\n" + "from x_neighbors.ocsvm_resident_native_device import OcDeviceResident as OcResidentBackend\ncomptime OC_RESIDENT_DEVICE = True\n" + "from checks.vendor import COMPILED_VENDOR\n"
            + f"from x_neighbors.device_ops import {ops}\n"
            + f"from x_neighbors.iter_device import {', '.join('op_' + c[0] for c in CUSTOM_OPS)}\n" + own_imports(0)
            + "from providers.python.x_neighbors_dev_pyapi_door import kpca_resident_binding\n"
            + "from x_neighbors.kapprox_dev import XN_KPCA_RESIDENT\ncomptime KPCA_NEIGHBOR_DEVICE = True\ncomptime KPCA_NEIGHBOR_RESIDENT = XN_KPCA_RESIDENT\n"
            + "from x_neighbors.ocsvm_dev import OCSVM_CLS2_RES\n"
            + "from providers.python.x_neighbors_dev_pyapi_door import ocsvm_resident_binding\n"
            + "from x_neighbors.kfeat_dev import XN_KFEAT_ANY\n"
            + "from providers.python.x_neighbors_dev_pyapi_door import kfeat_flags_binding, kfeat_first_negative_binding, kfeat_schi2_fit_binding\n"
            + wrappers() + """

def x_neighbors_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_neighbors.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_neighbors() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_neighbors")
        _add_ops(m)
        m.def_function[x_neighbors_vendor_binding]("x_neighbors_vendor")
        # TOMBSTONE: x_neighbors_purity_flags (dead native entry: no reader of the PURITY_3/PURITY_6 switch word) deleted 2026-10-26 by 1d3757533; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/x_neighbors_purity_flags.patch
        m.def_function[kpca_resident_binding]("x_neighbors_kpca_resident")
        # lane/apple-fast-gap-cls2: OneClassSVM's Gram kept on the device
        # (x_neighbors/ocsvm_dev.mojo OCSVM_CLS2_RES; FAST + Apple default)
        comptime if OCSVM_CLS2_RES:
            m.def_function[ocsvm_resident_binding]("x_neighbors_ocsvm_resident")
        # lane apple-fast-w2-kfeat: the chi2 samplers' fit entries
        # (x_neighbors/kfeat_dev.mojo; FAST + Apple, opt-in defines)
        comptime if XN_KFEAT_ANY:
            m.def_function[kfeat_flags_binding]("x_neighbors_kfeat_flags")
            m.def_function[kfeat_first_negative_binding]("x_neighbors_kfeat_first_negative")
            m.def_function[kfeat_schi2_fit_binding]("x_neighbors_kfeat_schi2_fit")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_neighbors: ", e))
""")


def host_binding():
    ops = ", ".join(f"op_{o[0]}" for o in OPS if o[0] not in NO_EXPORT)
    return (HDR + GEN + '"""CPU binding for `_mojolearn_x_neighbors`: the GPU binding\'s export names and\naddress contract over the host drivers x_neighbors/host_ops.mojo. HOST ONLY."""\n'
            + BIND_HEAD + "from x_neighbors.native_descriptor_host import XN_NATIVE_API\n" + "from x_neighbors.ocsvm_resident_native_host import OcHostResident as OcResidentBackend\ncomptime OC_RESIDENT_DEVICE = False\n" + "from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name\n"
            + f"from x_neighbors.host_ops import X_NEIGHBORS_HOST_SABOTAGE, {ops}\n"
            + f"from x_neighbors.iter_host import {', '.join('op_' + c[0] for c in CUSTOM_OPS)}\n" + own_imports(1)
            + "from providers.python.x_neighbors_host_pyapi_door import kpca_resident_binding\n"
            + "comptime KPCA_NEIGHBOR_DEVICE = False\ncomptime KPCA_NEIGHBOR_RESIDENT = False\n"
            + wrappers() + """

def x_neighbors_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_neighbors_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def x_neighbors_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, "x_neighbors host: pass -D MOJOLEARN_COLUMN_CPU"
    return PythonObject(column_name(TARGET_COLUMN))


def x_neighbors_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_NEIGHBORS_HOST_SABOTAGE)


def x_neighbors_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_neighbors_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_neighbors_host() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_neighbors_host")
        m.def_function[x_neighbors_host_numeric_mode_binding]("x_neighbors_host_numeric_mode")
        m.def_function[x_neighbors_host_vendor_binding]("x_neighbors_host_vendor")
        m.def_function[x_neighbors_host_column_binding]("x_neighbors_host_column")
        m.def_function[x_neighbors_host_sabotage_binding]("x_neighbors_host_sabotage")
        _add_ops(m)
        m.def_function[x_neighbors_vendor_binding]("x_neighbors_vendor")
        # TOMBSTONE: x_neighbors_purity_flags (dead native entry: no reader of the PURITY_3/PURITY_6 switch word) deleted 2026-10-26 by 1d3757533; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/x_neighbors_purity_flags.patch
        m.def_function[kpca_resident_binding]("x_neighbors_kpca_resident")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_neighbors_host: ", e))
""")


def write_hand_maintained():
    """The outputs whose generators drifted (module docstring, SOURCE OF
    TRUTH): not written until `device()`, `gpu_binding()`, `host_binding()`
    and the export list reproduce the checked-in files again."""
    (ROOT / "x_neighbors" / "device_ops.mojo").write_text(device())
    (ROOT / "bindings" / "_mojolearn_x_neighbors.mojo").write_text(gpu_binding())
    (ROOT / "bindings" / "_mojolearn_x_neighbors_host.mojo").write_text(host_binding())
    surf = ROOT / "python" / "mojolearn" / "_surface_neighbors.py"
    t = surf.read_text()
    a = t.index("# BEGIN GENERATED EXPORTS")
    b = t.index("# END GENERATED EXPORTS")
    names = ["x_neighbors_host_numeric_mode", "x_neighbors_host_vendor", "x_neighbors_host_column",
             "x_neighbors_host_sabotage"] + [f"xn_{o[0]}" for o in OPS if o[0] not in NO_EXPORT] + [f"xn_{c[0]}" for c in CUSTOM_OPS] + [f"xn_{k}" for k in OWN_DRIVERS] + ["x_neighbors_numeric_mode",
                                                                            "x_neighbors_vendor",
                                                                            "x_neighbors_kpca_resident"]
    body = "# BEGIN GENERATED EXPORTS\n" + "".join(f'            "{x}",\n' for x in names) + "            "
    surf.write_text(t[:a] + body + t[b:])


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv[1:]:
        if (ROOT / "x_neighbors" / "host_ops.mojo").read_text() != host():
            raise SystemExit("x_neighbors/gen.py: host_ops.mojo differs from host(); edit the table, then rerun gen.py")
        print("x_neighbors/gen.py: host_ops.mojo matches host()")
        raise SystemExit(0)
    (ROOT / "x_neighbors" / "host_ops.mojo").write_text(host())
    print(f"x_neighbors/gen.py: {len(OPS)} ops -> host_ops (device_ops and the bindings are hand-maintained)")
