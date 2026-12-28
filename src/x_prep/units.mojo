# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The op table: op id -> unit. python/mojolearn/_expansion_prep.py `_OPS` carries
the same ids; the binding refuses an id outside the table."""
from core.classical_identical_controls.shared_controls import C08_DICTIONARY
from x_prep.common import FP, IP
from x_prep.prims import (
    sort_cols_unit, col_stats_unit, quantile_unit, affine_unit, affine_clip_unit, scale_params_unit,
    unique_inverse_unit, unique_cols_unit, mode_cols_unit, lookup_unit, count_neg_unit, onehot_unit,
    i2f_unit, f2i_unit, binarize_unit, matmul_unit, row_softmax_unit, row_argmax_unit,
    class_stats_unit, center_rows_unit, where_neg_unit, mark_missing_unit, fill_unit,
    label_binarize_unit, scatter_ones_unit, gather_cols_unit, var_ptp_unit,
    sqsum_cols_unit, block_argmax_unit, ord_inverse_unit, cat_gather_unit, where_code_unit,
    class_stats_w_unit, indicator_unit, code_counts_unit, remap_codes_unit, add_arrays_unit,
    scaler_stats_unit, std_scale_unit, nan_keep_unit, hcat_unit, colblock_unit,
)
from x_prep.eigh import eigh_unit
from x_prep.target import (
    te_global_unit, te_enc_unit, te_apply_unit, te_gather_unit,
    te_hist_unit, te_hsum_unit, te_hstart_unit, te_hscatter_unit,
)
from x_prep.kbins import kbins_edges_unit, kbins_codes_unit, kbins_inverse_unit, kbins_gw_unit, kbins_wq_unit, kbins_wkm_unit
from naive_bayes.nb import (
    gnb_eps_unit, gnb_params_unit, gnb_jll_unit, class_log_prior_unit, mnb_params_unit,
    bnb_params_unit, cnb_params_unit, nb_unsmoothed_unit, cat_jll_unit, log_unit,
    gnb_merge_unit, cat_flp_unit,
)
from x_prep.transform import (
    qt_apply_unit, pt_fit_unit, pt_apply_unit, std_params_unit, normalize_unit, poly_unit, robust_uv_unit,
    qt_inverse_unit, pt_inverse_unit, pt_init_unit, pt_map_unit, pt_fold_unit, pt_log_unit,
    pt_spts_unit, pt_smap_unit, pt_sfold_unit, pt_sres_unit,
)
from x_prep.spline import spline_knots_unit, spline_apply_unit
from x_prep.iterative import (
    ii_mean_unit, ii_gram_unit, ii_sub_unit, ii_br_unit, ii_predict_unit, ii_snapshot_unit, ii_conv_unit,
    nan_mask_unit, ii_sigma_unit, ii_post_unit, ii_rowabs_unit,
    ii_rcount_unit, ii_rwrite_unit, ii_gather_unit, ii_scatter_unit,
)
from x_prep.labels import lab_load_unit, uniq_count_unit, uniq_scan_unit, uniq_write_unit, chunk_neg_unit, row_ones_unit
from x_prep.stats import f_classif_unit, f_regression_unit, chi2_unit
from x_prep.mutual_info import mi_colscale_unit, mi_noise_unit, mi_cc_any_unit, mi_cd_any_unit, mi_reduce_unit, mi_dc_any_unit, mi_dd_unit
from x_prep.blocked import (
    colb_part_unit, colb_fold_unit, colb_ss_unit, colb_var_unit, maxabs_fold_unit,
    csb_part_unit, csb_fold_unit, csb_ss_unit, csb_var_unit, cat_hpart_unit, cat_hfold_unit,
    IDN_NB_ONEPASS, csb1_part_unit, csb1_neg_unit,
    IDN_NB_CSR_DENSE, csr_dense_unit, OP_DENSE_CSR, dense_csr_unit,
    IDN_CLASS_ONEPASS, csb1_ss_unit,
)
from x_prep.select_blocked import (
    IDN_SELECT_BLOCKED, fcb_part_unit, fcb_fin_unit, frb_part1_unit, frb_mean_unit, frb_part2_unit, frb_fin_unit,
)
from x_prep.pt_blocked import (
    IDN_PT_BLOCKED, ptb_part1_unit, ptb_mean_unit, ptb_part2_unit, ptb_fin_unit, ptb_step_unit,
)
from x_prep.label_fast import IDN_LABEL
from naive_bayes.da import (
    lda_prep_unit, lda_w_unit, lda_stage2_unit, lda_stage3_unit, qda_cov_unit, qda_prep_unit, qda_dec_unit, qda_rotate_unit,
    da_shrink_unit, da_pool_unit, sym_fn_unit, da_intercept_unit, evr_unit,
)
from x_prep.cat_cls2 import CAT_CLS2_PACK, CAT_PACK_OPS, cat_zero_unit, cat_present_unit, pres_count_unit, pres_write_unit, cat_pack_unit
# lane new-finance (2026-12-06): ops 142-147, the covariance family's units
from covariance.units import (
    cov_rows_unit, cov_block_sum_unit, cov_shrink_unit, cov_shrink_apply_unit, cov_loglik_unit, cov_error_unit,
)
from covariance.words import COV_OPS_END
from covariance.glasso_body import cov_glasso_start_unit, cov_glasso_unit, cov_absmax_unit  # lane w734: ops 148-150
# TOMBSTONE: MOJOLEARN_CALIB_GNB_FOLDS_OFF (old path of the FAST Apple default, EXP:237 KEPT 24ed76679; FAST is Apple only, no NVIDIA/AMD A/B owed) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 8bfe803d02.
# Restore: git apply experiments/removed/MOJOLEARN_CALIB_GNB_FOLDS_OFF.patch; record in docs/TOMBSTONES.md.
# (moved here from x_prep/calib.mojo when that file was deleted, below)
# TOMBSTONE: CF_CALIB_FOLDS (x_prep/calib.mojo, ops 142-156, CalibratedClassifierCV(GaussianNB)'s one-program FAST fold units) deleted
# 2026-12-05 by lane/audit-num: unreachable since e1ba62a736 (2026-10-22) deleted their only stager (the Python
# `_cal_fast_*` route) and bb4259d55 the x_prep_calib_folds entry; code recoverable at the deletion commit's parent.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/x_prep_calib_folds_units.patch

#: op ids 142-156 are empty (x_prep/calib.mojo deleted, see the TOMBSTONE above); every image with ops past them
#: (CAT_CLS2_PACK and later) keeps them as empty ids, as 92 was until it became affine_clip.
#: lane idn-int-prep: IDENTICAL compiles the presence ops 157-160 (IDN_LABEL,
#: x_prep/label_fast.mojo) and ops 162-163 (IDN_NB_ONEPASS, x_prep/blocked.mojo)
#: on every vendor and in the host column; the op numbers between are empty there.
#: lane idn-all: op 164 (IDN_NB_CSR_DENSE, x_prep/blocked.mojo `csr_dense_unit`), IDENTICAL only.
comptime IDN_INT_OPS = IDN_LABEL or IDN_NB_ONEPASS or IDN_NB_CSR_DENSE
#: lane fam-prep-metrics: op 165 (IDN_CLASS_ONEPASS, x_prep/blocked.mojo `csb1_ss_unit`) and ops
#: 166-171 (IDN_SELECT_BLOCKED, x_prep/select_blocked.mojo), IDENTICAL only, every vendor and the
#: host column; ops 172-176 (IDN_PT_BLOCKED, x_prep/pt_blocked.mojo) likewise.
comptime IDN_FAM_OPS = IDN_CLASS_ONEPASS or IDN_SELECT_BLOCKED or IDN_PT_BLOCKED
# TOMBSTONE: MOJOLEARN_CLASSICAL_C04_LDA (opt-in arm, EXP:1532 DROPPED-serial) deleted 2026-11-15 by lane/expdel2-09-base; code recoverable at 62d2dd28eb.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C04_LDA.expdel2-09-base.patch; record in docs/TOMBSTONES.md.
#: (op 178, LDA transform's centered_matmul, went with it.) Ops 190-192 (C61 single-pass class
#: statistics, csbm_*) were tried and deleted 2026-10-08 (run ge123e6f9: gaussian-nb / lda-clf
#: NV 1.38-1.58x, AMD 1.02-1.11x SLOWER, quality SAME); recoverable at main bc10b8b56.
#: lane new-finance (2026-12-06): the last form was 142; it is COV_OPS_END (151) so every image carries the covariance
#: units 142-150 (the other forms are past them already); since lane w993a (2026-12-28) one past the id after them, 151, the
#: rows of a sparse answer (x_prep/blocked.mojo `dense_csr_unit`), in every image too.
comptime N_OPS = 178 if C08_DICTIONARY else (177 if IDN_FAM_OPS else (165 if IDN_INT_OPS else (162 if CAT_CLS2_PACK else OP_DENSE_CSR + 1)))
#: ops 157-161 (x_prep/cat_cls2.mojo, lane/apple-fast-gap-cls2) exist under CAT_PACK_OPS
#: (CAT_CLS2_PACK, the FAST + Apple default, or IDN_LABEL, every IDENTICAL image)
# TOMBSTONE: MOJOLEARN_X_PREP_FAST_CLS2_PACK_OFF (old path; the pack is the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel2-09-base (comment only here); code recoverable at ddfc18c027.
# Restore: git apply experiments/removed/MOJOLEARN_X_PREP_FAST_CLS2_PACK_OFF.expdel2-09-base.patch; record in docs/TOMBSTONES.md.


@always_inline
def run_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == 0:
        sort_cols_unit(t, f, q)
    comptime if OP == 1:
        col_stats_unit(t, f, q)
    comptime if OP == 2:
        quantile_unit(t, f, q)
    comptime if OP == 3:
        affine_unit(t, f, q)
    comptime if OP == 4:
        scale_params_unit(t, f, q)
    comptime if OP == 5:
        unique_cols_unit(t, f, q)
    comptime if OP == 6:
        mode_cols_unit(t, f, q)
    comptime if OP == 7:
        lookup_unit(t, f, q)
    comptime if OP == 8:
        count_neg_unit(t, f, q)
    comptime if OP == 9:
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C08_GROUPED_OUTPUT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-09-base; code recoverable at 886cdd1bd1.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_GROUPED_OUTPUT.expdel2-09-base.patch; record in docs/TOMBSTONES.md.
        onehot_unit(t, f, q)
    comptime if OP == 10:
        i2f_unit(t, f, q)
    comptime if OP == 11:
        f2i_unit(t, f, q)
    comptime if OP == 12:
        binarize_unit(t, f, q)
    comptime if OP == 13:
        matmul_unit(t, f, q)
    comptime if OP == 14:
        row_softmax_unit(t, f, q)
    comptime if OP == 15:
        row_argmax_unit(t, f, q)
    comptime if OP == 16:
        class_stats_unit(t, f, q)
    comptime if OP == 17:
        center_rows_unit(t, f, q)
    comptime if OP == 18:
        eigh_unit(t, f, q)
    comptime if OP == 19:
        where_neg_unit(t, f, q)
    comptime if OP == 20:
        te_global_unit(t, f, q)
    comptime if OP == 21:
        te_enc_unit(t, f, q)
    comptime if OP == 22:
        te_apply_unit(t, f, q)
    comptime if OP == 23:
        mark_missing_unit(t, f, q)
    comptime if OP == 24:
        fill_unit(t, f, q)
    comptime if OP == 25:
        kbins_edges_unit(t, f, q)
    comptime if OP == 26:
        kbins_codes_unit(t, f, q)
    comptime if OP == 27:
        gnb_eps_unit(t, f, q)
    comptime if OP == 28:
        gnb_params_unit(t, f, q)
    comptime if OP == 29:
        gnb_jll_unit(t, f, q)
    comptime if OP == 30:
        class_log_prior_unit(t, f, q)
    comptime if OP == 31:
        mnb_params_unit(t, f, q)
    comptime if OP == 32:
        bnb_params_unit(t, f, q)
    comptime if OP == 33:
        cnb_params_unit(t, f, q)
    # Op id 34 reused (lane w993, 2026-12-28; it was cat_params, which nothing staged: the tombstone in naive_bayes/nb.mojo)
    comptime if OP == 34:
        nb_unsmoothed_unit(t, f, q)
    comptime if OP == 35:
        cat_jll_unit(t, f, q)
    comptime if OP == 36:
        lda_prep_unit(t, f, q)
    comptime if OP == 37:
        lda_w_unit(t, f, q)
    comptime if OP == 38:
        lda_stage2_unit(t, f, q)
    comptime if OP == 39:
        lda_stage3_unit(t, f, q)
    comptime if OP == 40:
        qda_cov_unit(t, f, q)
    comptime if OP == 41:
        qda_prep_unit(t, f, q)
    comptime if OP == 42:
        qda_dec_unit(t, f, q)
    comptime if OP == 43:
        qt_apply_unit(t, f, q)
    comptime if OP == 44:
        pt_fit_unit(t, f, q)
    comptime if OP == 45:
        pt_apply_unit(t, f, q)
    comptime if OP == 46:
        std_params_unit(t, f, q)
    comptime if OP == 47:
        normalize_unit(t, f, q)
    comptime if OP == 48:
        poly_unit(t, f, q)
    comptime if OP == 49:
        spline_knots_unit(t, f, q)
    comptime if OP == 50:
        spline_apply_unit(t, f, q)
    comptime if OP == 51:
        label_binarize_unit(t, f, q)
    comptime if OP == 52:
        scatter_ones_unit(t, f, q)
    comptime if OP == 53:
        ii_mean_unit(t, f, q)
    comptime if OP == 54:
        ii_gram_unit(t, f, q)
    comptime if OP == 55:
        ii_sub_unit(t, f, q)
    comptime if OP == 56:
        ii_br_unit(t, f, q)
    comptime if OP == 57:
        ii_predict_unit(t, f, q)
    comptime if OP == 58:
        ii_snapshot_unit(t, f, q)
    comptime if OP == 59:
        ii_conv_unit(t, f, q)
    comptime if OP == 60:
        nan_mask_unit(t, f, q)
    comptime if OP == 61:
        gather_cols_unit(t, f, q)
    comptime if OP == 62:
        var_ptp_unit(t, f, q)
    comptime if OP == 63:
        f_classif_unit(t, f, q)
    comptime if OP == 64:
        f_regression_unit(t, f, q)
    comptime if OP == 65:
        chi2_unit(t, f, q)
    comptime if OP == 66:
        mi_colscale_unit(t, f, q)
    comptime if OP == 67:
        mi_noise_unit(t, f, q)
    comptime if OP == 68:
        mi_cc_any_unit(t, f, q)
    comptime if OP == 69:
        mi_cd_any_unit(t, f, q)
    comptime if OP == 70:
        mi_reduce_unit(t, f, q)
    comptime if OP == 71:
        sqsum_cols_unit(t, f, q)
    comptime if OP == 72:
        log_unit(t, f, q)
    comptime if OP == 73:
        robust_uv_unit(t, f, q)
    comptime if OP == 74:
        qt_inverse_unit(t, f, q)
    comptime if OP == 75:
        pt_inverse_unit(t, f, q)
    comptime if OP == 76:
        block_argmax_unit(t, f, q)
    comptime if OP == 77:
        ord_inverse_unit(t, f, q)
    comptime if OP == 78:
        cat_gather_unit(t, f, q)
    comptime if OP == 79:
        where_code_unit(t, f, q)
    comptime if OP == 80:
        kbins_inverse_unit(t, f, q)
    comptime if OP == 81:
        da_shrink_unit(t, f, q)
    comptime if OP == 82:
        da_pool_unit(t, f, q)
    comptime if OP == 83:
        sym_fn_unit(t, f, q)
    comptime if OP == 84:
        da_intercept_unit(t, f, q)
    comptime if OP == 85:
        evr_unit(t, f, q)
    comptime if OP == 86:
        class_stats_w_unit(t, f, q)
    comptime if OP == 87:
        indicator_unit(t, f, q)
    comptime if OP == 88:
        code_counts_unit(t, f, q)
    comptime if OP == 89:
        remap_codes_unit(t, f, q)
    comptime if OP == 90:
        add_arrays_unit(t, f, q)
    comptime if OP == 91:
        gnb_merge_unit(t, f, q)
    # TOMBSTONE: x_prep op 92 cat_counts (CategoricalNB one-thread-per-cell counts; no builder since lane dead-ops removed the unblocked order, the blocked cat_hpart/cat_hfold (133/134) are the route) deleted 2026-12-02 by lane/dead-ops; recoverable at 5725449c99.
    # Op id 92 reused (lane w520-s5a, 2026-12-20): affine_clip, op 3's body held to [-1, 1] (MaxAbsScaler(clip=True)).
    comptime if OP == 92:
        affine_clip_unit(t, f, q)
    comptime if OP == 93:
        cat_flp_unit(t, f, q)
    comptime if OP == 94:
        mi_dc_any_unit(t, f, q)
    comptime if OP == 95:
        mi_dd_unit(t, f, q)
    comptime if OP == 96:
        kbins_gw_unit(t, f, q)
    comptime if OP == 97:
        kbins_wq_unit(t, f, q)
    comptime if OP == 98:
        kbins_wkm_unit(t, f, q)
    comptime if OP == 99:
        ii_sigma_unit(t, f, q)
    comptime if OP == 100:
        ii_post_unit(t, f, q)
    comptime if OP == 101:
        scaler_stats_unit(t, f, q)
    comptime if OP == 102:
        std_scale_unit(t, f, q)
    comptime if OP == 103:
        nan_keep_unit(t, f, q)
    comptime if OP == 104:
        pt_init_unit(t, f, q)
    comptime if OP == 105:
        pt_map_unit(t, f, q)
    comptime if OP == 106:
        pt_fold_unit(t, f, q)
    comptime if OP == 107:
        ii_rowabs_unit(t, f, q)
    # op 108 (te_bucket) is retired: TOMBSTONE in x_prep/target.mojo (MOJOLEARN_XPREP_FAST_TE_PBUCKET_OFF).
    # op 108 reused (lane audit-num, 2026-12-05): QDA's svd refinement, naive_bayes/da.mojo `qda_rotate_unit`
    comptime if OP == 108:
        qda_rotate_unit(t, f, q)
    comptime if OP == 109:
        pt_log_unit(t, f, q)
    comptime if OP == 110:
        pt_spts_unit(t, f, q)
    comptime if OP == 111:
        pt_smap_unit(t, f, q)
    comptime if OP == 112:
        pt_sfold_unit(t, f, q)
    comptime if OP == 113:
        pt_sres_unit(t, f, q)
    comptime if OP == 114:
        te_gather_unit(t, f, q)
    comptime if OP == 115:
        te_hist_unit(t, f, q)
    comptime if OP == 116:
        te_hsum_unit(t, f, q)
    comptime if OP == 117:
        te_hstart_unit(t, f, q)
    comptime if OP == 118:
        te_hscatter_unit(t, f, q)
    comptime if OP == 119:
        lab_load_unit(t, f, q)
    comptime if OP == 120:
        uniq_count_unit(t, f, q)
    comptime if OP == 121:
        uniq_scan_unit(t, f, q)
    comptime if OP == 122:
        uniq_write_unit(t, f, q)
    comptime if OP == 123:
        chunk_neg_unit(t, f, q)
    comptime if OP == 124:
        colb_part_unit(t, f, q)
    comptime if OP == 125:
        colb_fold_unit(t, f, q)
    comptime if OP == 126:
        colb_ss_unit(t, f, q)
    comptime if OP == 127:
        colb_var_unit(t, f, q)
    comptime if OP == 128:
        maxabs_fold_unit(t, f, q)
    comptime if OP == 129:
        csb_part_unit(t, f, q)
    comptime if OP == 130:
        csb_fold_unit(t, f, q)
    comptime if OP == 131:
        csb_ss_unit(t, f, q)
    comptime if OP == 132:
        csb_var_unit(t, f, q)
    comptime if OP == 133:
        cat_hpart_unit(t, f, q)
    comptime if OP == 134:
        cat_hfold_unit(t, f, q)
    comptime if OP == 135:
        row_ones_unit(t, f, q)
    comptime if OP == 136:
        ii_rcount_unit(t, f, q)
    comptime if OP == 137:
        ii_rwrite_unit(t, f, q)
    comptime if OP == 138:
        ii_gather_unit(t, f, q)
    comptime if OP == 139:
        ii_scatter_unit(t, f, q)
    comptime if OP == 140:
        hcat_unit(t, f, q)
    comptime if OP == 141:
        colblock_unit(t, f, q)
    # ops 142-156: deleted with x_prep/calib.mojo (TOMBSTONE at the imports); 142-147 reused by lane new-finance
    # (2026-12-06): the covariance family's units (covariance/units.mojo, covariance/words.mojo COV_OP_*), in
    # every image (N_OPS is past COV_OPS_END); 148-150 reused by lane w734 (the graphical lasso, below); 151 by lane w993a
    # (a sparse answer's rows); 152-156 stay empty.
    comptime if OP == 142:
        cov_rows_unit(t, f, q)
    comptime if OP == 143:
        cov_block_sum_unit(t, f, q)
    comptime if OP == 144:
        cov_shrink_unit(t, f, q)
    comptime if OP == 145:
        cov_shrink_apply_unit(t, f, q)
    comptime if OP == 146:
        cov_loglik_unit(t, f, q)
    comptime if OP == 147:
        cov_error_unit(t, f, q)
    # lane w734: the graphical lasso (covariance/glasso_body.mojo); a device launches 149 a block a problem
    # (x_prep/device.mojo `glasso_kernel`)
    comptime if OP == 148:
        cov_glasso_start_unit(t, f, q)
    comptime if OP == 149:
        cov_glasso_unit(t, f, q)
    comptime if OP == 150:
        cov_absmax_unit(t, f, q)
    comptime if OP == OP_DENSE_CSR:
        comptime assert OP_DENSE_CSR == COV_OPS_END, (
            "x_prep: dense_csr_unit's id is the first after the covariance family's: move OP_DENSE_CSR of x_prep/blocked.mojo")
        dense_csr_unit(t, f, q)
    # lane w3-fix-c (2026-11-23): op 161 is in every image that has the presence ops 157-160
    # (CAT_PACK_OPS), so the CAT_FIT_PACK_* routes the encoder members accept run whole there;
    # before, the identical images compiled 157-160 but left 161 an empty unit and a packed fit
    # returned an unwritten (zero) category block.
    comptime if CAT_PACK_OPS:
        comptime if OP == 157:
            cat_zero_unit(t, f, q)
        comptime if OP == 158:
            cat_present_unit(t, f, q)
        comptime if OP == 159:
            pres_count_unit(t, f, q)
        comptime if OP == 160:
            pres_write_unit(t, f, q)
        comptime if OP == 161:
            cat_pack_unit(t, f, q)
    comptime if IDN_NB_ONEPASS:
        comptime if OP == 162:
            csb1_part_unit(t, f, q)
        comptime if OP == 163:
            csb1_neg_unit(t, f, q)
    comptime if IDN_NB_CSR_DENSE:
        comptime if OP == 164:
            csr_dense_unit(t, f, q)
    comptime if IDN_CLASS_ONEPASS:
        comptime if OP == 165:
            csb1_ss_unit(t, f, q)
    comptime if IDN_SELECT_BLOCKED:
        comptime if OP == 166:
            fcb_part_unit(t, f, q)
        comptime if OP == 167:
            fcb_fin_unit(t, f, q)
        comptime if OP == 168:
            frb_part1_unit(t, f, q)
        comptime if OP == 169:
            frb_mean_unit(t, f, q)
        comptime if OP == 170:
            frb_part2_unit(t, f, q)
        comptime if OP == 171:
            frb_fin_unit(t, f, q)
    comptime if IDN_PT_BLOCKED:
        comptime if OP == 172:
            ptb_part1_unit(t, f, q)
        comptime if OP == 173:
            ptb_mean_unit(t, f, q)
        comptime if OP == 174:
            ptb_part2_unit(t, f, q)
        comptime if OP == 175:
            ptb_fin_unit(t, f, q)
        comptime if OP == 176:
            ptb_step_unit(t, f, q)

    comptime if OP == 177:
        unique_inverse_unit(t, f, q)

