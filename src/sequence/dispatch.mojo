# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`apply[OP]`: the one table from an operation code to its element body, read
by both executors (`sequence/exec.mojo`, `sequence/exec_device.mojo`)."""
from sequence.ops import (
    Args,
    OP_GEMM,
    OP_GEMM_SPLITK,
    OP_BIAS,
    OP_COLSUM,
    OP_CELL_FWD,
    OP_CELL_BWD,
    OP_CELL_FWD_H,
    OP_CELL_BWD_H,
    OP_CELL_BWD_H_MASK,
    OP_GEMM_EPI,
    OP_COLSUM_DIV,
    OP_GEMM_EPI_TAIL,
    OP_GATHER_SEQ,
    OP_GATHER_ROWS,
    OP_MSE,
    OP_CE,
    OP_SUM,
    OP_OPT,
    OP_OPT_NEG,
    OP_FILL,
    OP_COPY,
    OP_SEQ_OUT,
    OP_SOFTMAX,
    OP_STL,
    OP_STL_STRENGTH,
    OP_VAR_DESIGN,
    OP_COLSCALE,
    OP_CHOLSOLVE,
    OP_ROWSCALE,
    OP_VAR_FORECAST,
    OP_SUB,
    OP_SCALE,
    OP_ACT,
    OP_ACT_BWD,
    OP_MLP_ROWLOSS,
    OP_SUMSQ,
    OP_MLP_BLOSS,
    OP_MLP_L2PART,
    OP_MLP_L2FOLD,
    OP_MLP_ROWPART,
    OP_MLP_PERM,
    OP_MLP_LB_PART,
    OP_MLP_LB_FOLD,
    OP_MLP_LB_EPOCH_PART,
    OP_MLP_LB_EPOCH_FOLD,
    OP_MLP_NONFINITE,
    OP_MLP_VAL_PART,
    OP_MLP_VAL_FOLD,
    OP_MLP_LB_PART_POISSON,
    OP_MLP_LB_WEIGH,
    OP_MLP_L2_OVER,
    OP_MLP_VALW_PART,
    OP_MLP_ROWS_ADD,
    OP_MLP_LB_FIRST,
    OP_MLP_LB_LAST,
    OP_SEQ_IOTA,
    OP_PROPHET_PREP,
    OP_L2GRAD,
    OP_DIVS,
    OP_AF_ALPHA,
    OP_AF_ROW,
    OP_AF_COL,
    OP_AF_RMEAN,
    OP_AF_UPDATE_MAT,
    OP_AF_VEC,
    OP_AF_DENOM,
    OP_AF_APPLY,
    OP_SEG_SUMSQ,
    OP_CHUNK_SUMSQ,
    OP_AF_BLK_SUMSQ,
    OP_AF_STACK,
    OP_LAMB_UPD,
    OP_LAMB_RATIO,
    OP_LAMB_BLK,
    OP_LAMB_SEGFOLD,
    OP_LAMB_CLIP,
    OP_LAMB_TRUST,
    OP_LAMB_APPLY_ALL,
    OP_LN_FWD,
    OP_LN_BWD_X,
    OP_LN_BWD_W,
    OP_THETA,
    OP_THETA_FORECAST,
    OP_CROSTON,
    OP_ETS,
    OP_GARCH,
    OP_PROPHET_FEATURES,
    OP_PROPHET_FIT,
    OP_PROPHET_PREDICT,
    OP_PROPHET_FG_PART,
    OP_PROPHET_FG_SUM,
    OP_PROPHET_LB_YMAX,
    OP_PROPHET_LB_INIT,
    OP_PROPHET_LB_YDIV,
    OP_PROPHET_LB_STEP,
    OP_PROPHET_LB_ACTIVE,
    OP_PROPHET_LB_OUT,
    OP_MOE_ROUTE,
    OP_MOE_HIDDEN,
    OP_MOE_OUT,
    OP_ETS_FORECAST,
    OP_ETS_LIK,
    OP_ETS_INIT,
    OP_VAR_RESID,
    OP_VAR_SIGMA,
    OP_STL_SEAS,
    OP_STL_MA,
    OP_STL_LOESS,
    OP_STL_DESEAS,
    OP_STL_FINISH,
    OP_ONE_HOT,
    OP_PROBA2,
    op_one_hot,
    op_proba2,
    op_gemm,
    op_gemm_splitk,
    op_bias,
    op_colsum,
    op_cell_fwd,
    op_cell_bwd,
    op_cell_fwd_h,
    op_cell_bwd_h,
    op_cell_bwd_h_mask,
    op_gather_seq,
    op_gather_rows,
    op_mse,
    op_ce,
    op_mlp_nonfinite,
    op_sum,
    op_opt,
    op_opt_neg,
    op_fill,
    op_seq_iota,
    op_copy,
    op_seq_out,
    op_softmax,
)
from sequence.adafactor import op_af_stack, op_af_alpha,op_af_row, op_af_col, op_af_rmean, op_af_update_mat, op_af_vec, op_af_denom, op_af_apply, op_seg_sumsq, op_chunk_sumsq, op_af_blk_sumsq, op_lamb_upd, op_lamb_ratio, op_lamb_blk, op_lamb_segfold, op_lamb_clip, op_lamb_trust, op_lamb_apply_all
from sequence.layernorm import op_ln_bwd_w, op_ln_bwd_x, op_ln_fwd
from sequence.mlp import (
    op_act,
    op_act_bwd,
    op_gemm_epi,
    op_gemm_epi_tail,
    op_l2grad,
    op_mlp_bloss,
    op_mlp_rowloss,
    op_sumsq,
)
from autograd.kernels.mlp import op_divs
from sequence.mlp import op_mlp_l2fold, op_mlp_l2part, op_mlp_perm, op_mlp_rowpart
from autograd.kernels.linear import op_agk_gemm_epi, op_colsum_div
from sequence.mlp import op_mlp_lb_epoch_fold, op_mlp_val_part, op_mlp_val_fold, op_mlp_lb_epoch_part, op_mlp_lb_fold, op_mlp_lb_part
from sequence.mlp import op_mlp_l2_over, op_mlp_lb_part_poisson, op_mlp_lb_weigh, op_mlp_rows_add, op_mlp_valw_part
from sequence.stl import op_stl, op_stl_strength
from sequence.theta import op_theta, op_theta_forecast
from sequence.croston import op_croston
from sequence.ets import op_ets, op_ets_forecast, op_ets_init, op_ets_lik
from sequence.garch import op_garch
from sequence.garch_mean import op_garch_mean, op_garch_scale
from sequence.garch_spec import (
    OP_GARCH_LAST, OP_GARCH_LAW, OP_GARCH_LAW_LAST, OP_GARCH_MEAN, OP_GARCH_SCALE, garch_op_density, garch_op_general,
)
from sequence.garch_words import GARCH_DIST_NORMAL
from sequence.moe import op_moe_hidden, op_moe_out, op_moe_route
from sequence.prophet import op_prophet_prep, op_prophet_features, op_prophet_fit, op_prophet_predict
# The eight bodies of the `fast` long-series Prophet fit (op_prophet_fg_part, op_prophet_fg_sum, op_prophet_lb_*) are
# in sequence/prophet_fast.mojo (fast-only). Each is imported inside its own op branch of `apply` below, and the
# branch carries the term `GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL`: only that fit launches these ops
# (sequence/ops_impl_fast.mojo `prophet_fit_long_fast`, itself reached only under the same term), so an identical
# build instantiates none of the eight and reads neither module.
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from sequence.recurrent_scan import OP_CELL_BWD_SCAN, OP_CELL_FWD_SCAN, op_cell_fwd_scan
from autograd.kernels.recurrent_scan import op_cell_bwd_scan
from sequence.vecar import op_cholsolve, op_colscale, op_rowscale, op_scale, op_sub, op_var_design, op_var_forecast
# The Apple `fast` VAR epilogue ops (sequence/vecar_fast.mojo: op_var_resid, op_var_sigma) and STL grid ops
# (sequence/stl_grid.mojo: op_stl_seas, _ma, _loess, _deseas, _finish) are fast-only modules. Each body is imported
# inside its op branch of `apply` below, and the branch carries TSA2_VAR / TSA2_STL (False in every identical build):
# only `_var_fit_queued` and `_stl_grid_impl` (sequence/ops_impl_fast.mojo, reached under the same constants) launch
# these ops.
from sequence.ops import TSA2_STL, TSA2_VAR
from autograd.ops import OP_AG_FIRST, OP_AG_LAST, apply_autograd
from autograd.ops import OP_AGK_FIRST, OP_AGK_LAST, OP_AGK_GEMM_EPI, apply_autograd_kernels
from autograd.ops import OP_AGF_FIRST, OP_AGF_LAST, apply_autograd_fold
from autograd.data_ops import OP_AGD_FIRST, OP_AGD_LAST, apply_autograd_data
from autograd.optim import OP_AGO_FIRST, OP_AGO_LAST, apply_optim
from autograd.optim import OP_AGH_FIRST, OP_AGH_LAST, apply_optim_fused
from autograd.loss_ops import OP_LS_FIRST, OP_LS_LAST, apply_losses
from autograd.model_ops import OP_AGM_FIRST, OP_AGM_LAST, apply_model_ops
from autograd.pass1_ops import OP_P1_FIRST, OP_P1_LAST, apply_pass1
from autograd.composed_ops import OP_AGC_FIRST, OP_AGC_LAST, apply_composed
from autograd.ops import OP_AG_SOFTMAX_FWD, OP_AG_SOFTMAX_VJP
from autograd.row_ops import OP_ROW_FIRST, OP_ROW_LAST, ROW_COOP, apply_rows, row_softmax_fwd, row_softmax_vjp
from autograd.fold_ops import OP_AGS_FIRST, OP_AGS_LAST, apply_fold_ops
from sequence.gemm_split import OP_GK_FIRST, OP_GK_LAST, OP_GK_SPLIT, op_gk_split
from autograd.kernels.moe import OP_MOEB_FIRST, OP_MOEB_LAST, apply_moe_backward
from autograd.embedding_ops import OP_EMB_FIRST, OP_EMB_LAST, apply_embedding
# lane ag-ho-fused (H2): the recorded loss VJPs' one-hot constant
from autograd.higher_loss_ops import OP_HL_FIRST, OP_HL_LAST, apply_higher_loss
from autograd.cast_ops import OP_CAST_FIRST, OP_CAST_LAST, apply_cast
# lane ag-rankn-core: the rank-N view copy (autograd/rankn_ops.mojo OP_RNC_*, 4100..4109)
from autograd.rankn_ops import OP_RNC_FIRST, OP_RNC_LAST, apply_rankn_core
# >>> lane ag-rankn-fold: rank-N broadcasts, axis reductions, max (4200..4219)
from autograd.rankn_fold_ops import OP_RNF_FIRST, OP_RNF_LAST, apply_rankn_fold
# <<< lane ag-rankn-fold
# lane ag-rankn-bmm: the batched matrix product (plan AUTOGRAD_RANKN (git history) 2.3)
from autograd.rankn_bmm_ops import OP_RNB_FIRST, OP_RNB_LAST, apply_rn_bmm
# rank-N layout (lane ag-rankn-layout): the slab copy family, 4400..4409
from autograd.rankn_layout_ops import OP_RNL_FIRST, OP_RNL_LAST, apply_rankn_layout
# ---- lane ag-rankn-conv (AUTOGRAD_RANKN.md 2.8): rank-4 conv2d and pools, 4500..4519
from autograd.rankn_conv_ops import OP_RNV_FIRST, OP_RNV_LAST, apply_rankn_conv
# ---- lane ag-import-kernels (plan MODEL_IMPORT (git history) 3.3): the import elementwise family, 4600..4619
from autograd.import_ops import OP_IMP_FIRST, OP_IMP_LAST, OP_IMP_CHAIN_FWD, apply_import
# lane w1194: the activations that keep a word for their backward (autograd/kept_ops.mojo), the last six codes of that range
from autograd.kept_ops import OP_KEPT_FIRST, OP_KEPT_LAST, apply_kept
# ---- end lane ag-import-kernels
# lane w1199: the chain family (a fused chain's backward and its later bodies), 4620..4669
from autograd.chain_ops import OP_CHN_FIRST, OP_CHN_LAST, apply_chain
# lane ag-ho-core (H1, plan AUTOGRAD_HIGHER_ORDER (git history)): the higher-order bodies
from autograd.higher_ops import OP_HO_FIRST, OP_HO_LAST, apply_higher
from autograd.transformer_primitives_ops import OP_TFP_FIRST, OP_TFP_LAST, apply_transformer_primitive
# lane neural-blocks-2: the state-space cores as generic ops (the Mamba block kernels' own bodies)
from autograd.ssm_ops import OP_SSM_FIRST, OP_SSM_LAST, apply_ssm
# lane fix-d3-executor-loops: the program loop's control ops (autograd/program_loop.mojo), 1800..1809
from autograd.program_loop import OP_LOOP_FIRST, OP_LOOP_LAST, apply_loop
# nn-attention begin: classic attention's masked softmax and positional encoding (6700..6709)
from autograd.nn_attention_ops import OP_NN_FIRST, OP_NN_LAST, apply_nn_attention
# nn-attention end
# nn-conv begin
# lane nn-conv: the convolution and shape layers of Sequential (autograd/nn_conv_ops.mojo), 5560..5579
from autograd.nn_conv_ops import OP_NNC_FIRST, OP_NNC_LAST, apply_nn_conv
# nn-conv end
# nn-losses-2 begin
# lane nn-losses-2: the ctc loss's row scans and its target pack (autograd/nn_ctc_ops.mojo), 5640..5649
from autograd.nn_ctc_ops import OP_CTC_FIRST, OP_CTC_LAST, apply_nn_ctc
# nn-losses-2 end
# lane rnn-parity: the recurrent estimators' fit options (sequence/rnn_options_ops.mojo), 6740..6749
from sequence.rnn_options_ops import OP_RNO_FIRST, OP_RNO_LAST, apply_rnn_options
# nn-blocks-qkv begin
# lane nn-blocks-qkv: attention over explicit q, k, v, the masked row softmax (autograd/nn_qkv_ops.mojo), 6840..6859
from autograd.nn_qkv_ops import OP_QKV_FIRST, OP_QKV_LAST, apply_nn_qkv
# nn-blocks-qkv end
# nn-blocks-scatter begin
# lane nn-blocks-scatter: scatter_add and the segment reductions (autograd/nn_scatter_ops.mojo), 6800..6819
from autograd.nn_scatter_ops import OP_SCT_FIRST, OP_SCT_LAST, apply_nn_scatter
# nn-blocks-scatter end
# session-ops-extra begin
# sub-lane session-ops-extra: the top-k key and read-out, logsumexp (autograd/session_ops_extra_ops.mojo), 6980..6999
from autograd.session_ops_extra_ops import OP_SOX_FIRST, OP_SOX_LAST, apply_session_ops_extra
# session-ops-extra end
# scvi-1 begin: lgamma, digamma, the seeded normal draw and the count log-likelihoods (autograd/special_ops.mojo), 7400..7419
from autograd.special_ops import OP_SPF_FIRST, OP_SPF_LAST, apply_special
# scvi-1 end
# nn-3d-infer begin
# lane nn-3d-infer: the sliding-window inference kernels (autograd/sliding_window_ops.mojo), 7140..7159
from autograd.sliding_window_ops import OP_SWI_FIRST, OP_SWI_LAST, apply_sliding_window
# nn-3d-infer end
# onnx-ops-4 begin
# lane onnx-ops-4: non-maximum suppression's sweep, row write and count (autograd/nms_ops.mojo), 7460..7469
from autograd.nms_ops import OP_NMS_FIRST, OP_NMS_LAST, apply_nms
# onnx-ops-4 end
# fft-2 begin: the spectral family's FFT steps and AFNO2D's MLP kernels (autograd/spectral_ops.mojo), 7420..7439
from autograd.spectral_ops import OP_SPX_FIRST, OP_SPX_LAST, apply_spectral
# fft-2 end
# p090n-optim begin: radam, adadelta, gradient accumulation and the clip of Sequential.compile
# (autograd/nn_optim_ops.mojo), 7540..7559
from autograd.nn_optim_ops import OP_NNO_FIRST, OP_NNO_LAST, apply_nn_optim
from autograd.nn_losses3_ops import OP_NNL3_FIRST, OP_NNL3_LAST, apply_nn_losses3  # lane p090n-loss2
# nf-leftovers-2: the neuralops step on the executor (autograd/nn_graph_ops.mojo), 7720..7729
from autograd.nn_graph_ops import OP_NGK_FIRST, OP_NGK_LAST, apply_nn_graph
# p090n-optim end
# audit-new-finance: GARCH simulation, normal and Student-t innovations (sequence/garch_sim.mojo), 7760..7769
from sequence.garch_sim import OP_GSIM_FIRST, OP_GSIM_LAST, apply_garch_sim
# the forecasters' prediction intervals and fitted values (sequence/forecast_interval.mojo), 7770..7779
from sequence.forecast_interval import OP_FCI_FIRST, OP_FCI_LAST, apply_forecast_interval
from sequence.ets_forms import OP_ETSF_FIRST, OP_ETSF_LAST, apply_ets_forms
from sequence.ets_paths import OP_ETSP_FIRST, OP_ETSP_LAST, apply_ets_paths
from sequence.ets_wide import OP_ETS_WIDE, op_ets_wide
from autograd.nn_sparsemax_ops import OP_SMX_FIRST, OP_SMX_LAST, apply_nn_sparsemax  # 7850..7859
from autograd.nn_quadratic_ops import OP_QPL_FIRST, OP_QPL_LAST, apply_nn_quadratic  # 7860..7869
from autograd.nn_equilibrium_ops import OP_EQL_FIRST, OP_EQL_LAST, apply_nn_equilibrium  # 7870..7879
from sequence.prophet import (
    OP_PGR_FIRST, OP_PGR_LAST, OP_PROPHET_GROWTH_FIT, OP_PROPHET_GROWTH_PREDICT, op_prophet_growth_fit,
    op_prophet_growth_predict,
)
# lane w1116: the Prophet objective's gradient at given parameters (the same 7780..7789 range)
from sequence.prophet import OP_PROPHET_SLOPE, OP_PROPHET_GROWTH_SLOPE, op_prophet_slope, op_prophet_growth_slope
# lane w1180: what a Prophet fit asks of times that lie on the device (the same range)
from sequence.prophet import OP_PROPHET_DAY_MARKS, OP_PROPHET_MARKS_FOLD, op_prophet_day_marks, op_prophet_marks_fold
# lane w1026: the backward of a table of distances (autograd/pair_adjoint_ops.mojo), 7790..7809
from autograd.pair_adjoint_ops import OP_PAJ_FIRST, OP_PAJ_LAST, apply_pair_adjoint
# lane w1026: a rule's elementwise operations in float64 (autograd/wide_ops.mojo), 7810..7829; its matrix product, 7849
from autograd.wide_ops import OP_WIDE_FIRST, OP_WIDE_LAST, OP_WIDE_MATMUL, apply_wide
from autograd.wide_ops import OP_WIDE_MORE_FIRST, OP_WIDE_MORE_LAST  # lane w1478: its second range, 7880..7889


@always_inline
def apply[OP: Int](t: Int, a: Args):
    comptime assert OP_TFP_FIRST > OP_IMP_LAST and OP_TFP_FIRST > OP_RNV_LAST and OP_TFP_FIRST > OP_HO_LAST, "transformer graph opcode range overlaps existing family"
    comptime assert OP_SSM_FIRST > OP_TFP_LAST and OP_SSM_LAST < 5000, "state-space opcode range overlaps the transformer graph family"
    comptime assert OP_LOOP_FIRST > OP_AGF_LAST and OP_LOOP_LAST < OP_TFP_FIRST and OP_LOOP_LAST < OP_CAST_FIRST and (OP_LOOP_LAST < OP_AG_FIRST or OP_LOOP_FIRST > OP_AG_LAST) and (OP_LOOP_LAST < OP_MLP_LB_FIRST or OP_LOOP_FIRST > OP_MLP_LB_LAST), "program loop opcode range overlaps another family"
    # The autograd family (autograd/ops.mojo) is one contiguous range of
    # codes, one body each; no other operation code may fall inside it.
    comptime assert OP_AG_FIRST <= OP_AG_LAST, "autograd opcode range is empty"
    comptime assert (OP_CELL_FWD_SCAN < OP_AG_FIRST or OP_CELL_FWD_SCAN > OP_AG_LAST) and (
        OP_CELL_BWD_SCAN < OP_AG_FIRST or OP_CELL_BWD_SCAN > OP_AG_LAST
    ), "autograd opcode collides with recurrent scan"
    # The data-side autograd family (autograd/data_ops.mojo: dropout) is a
    # second contiguous range, disjoint from the first and from the scans.
    comptime assert OP_AGD_FIRST <= OP_AGD_LAST, "autograd data opcode range is empty"
    comptime assert OP_AGD_FIRST > OP_AG_LAST or OP_AGD_LAST < OP_AG_FIRST, "autograd opcode ranges overlap"
    comptime assert (OP_CELL_FWD_SCAN < OP_AGD_FIRST or OP_CELL_FWD_SCAN > OP_AGD_LAST) and (
        OP_CELL_BWD_SCAN < OP_AGD_FIRST or OP_CELL_BWD_SCAN > OP_AGD_LAST
    ), "autograd data opcode collides with recurrent scan"
    # The autograd optimizer family (autograd/optim.mojo), a range of its own.
    comptime assert OP_AGO_FIRST <= OP_AGO_LAST, "autograd optim opcode range is empty"
    comptime assert OP_AGO_LAST < OP_AG_FIRST or OP_AGO_FIRST > OP_AG_LAST, "autograd optim opcodes overlap the tape's"
    comptime assert (OP_CELL_FWD_SCAN < OP_AGO_FIRST or OP_CELL_FWD_SCAN > OP_AGO_LAST) and (
        OP_CELL_BWD_SCAN < OP_AGO_FIRST or OP_CELL_BWD_SCAN > OP_AGO_LAST
    ), "autograd optim opcode collides with recurrent scan"
    comptime assert OP_AGO_LAST < OP_AGD_FIRST or OP_AGO_FIRST > OP_AGD_LAST, "autograd optim opcodes overlap the data family"
    # The loss and metric family (autograd/loss_ops.mojo) is a second
    # contiguous range, disjoint from the autograd ops and the scan codes.
    comptime assert OP_LS_FIRST <= OP_LS_LAST, "loss opcode range is empty"
    comptime assert OP_LS_FIRST > OP_AG_LAST or OP_LS_LAST < OP_AG_FIRST, "loss opcodes collide with autograd ops"
    comptime assert (OP_CELL_FWD_SCAN < OP_LS_FIRST or OP_CELL_FWD_SCAN > OP_LS_LAST) and (
        OP_CELL_BWD_SCAN < OP_LS_FIRST or OP_CELL_BWD_SCAN > OP_LS_LAST
    ), "loss opcode collides with recurrent scan"
    comptime assert OP_LS_LAST < OP_AGD_FIRST or OP_LS_FIRST > OP_AGD_LAST, "loss opcodes overlap the data family"
    comptime assert OP_LS_LAST < OP_AGO_FIRST or OP_LS_FIRST > OP_AGO_LAST, "loss opcodes overlap the optim family"
    # The model trainer's family (autograd/model_ops.mojo) is a second range
    # that must not overlap the tape's or the scan codes.
    comptime assert OP_AGM_FIRST <= OP_AGM_LAST, "model opcode range is empty"
    comptime assert OP_AGM_FIRST > OP_AG_LAST or OP_AGM_LAST < OP_AG_FIRST, "model opcodes collide with autograd"
    comptime assert (OP_CELL_FWD_SCAN < OP_AGM_FIRST or OP_CELL_FWD_SCAN > OP_AGM_LAST) and (
        OP_CELL_BWD_SCAN < OP_AGM_FIRST or OP_CELL_BWD_SCAN > OP_AGM_LAST
    ), "model opcode collides with recurrent scan"
    comptime assert OP_AGM_LAST < OP_AGD_FIRST or OP_AGM_FIRST > OP_AGD_LAST, "model opcodes overlap the data family"
    comptime assert OP_AGM_LAST < OP_AGO_FIRST or OP_AGM_FIRST > OP_AGO_LAST, "model opcodes overlap the optim family"
    comptime assert OP_AGM_LAST < OP_LS_FIRST or OP_AGM_FIRST > OP_LS_LAST, "model opcodes overlap the loss family"
    # The tape's kernel family (lane ag-pass2-kernels, autograd/ops.mojo
    # OP_AGK_*, 1400..), disjoint from every other autograd range and the scans.
    comptime assert OP_AGK_FIRST <= OP_AGK_LAST, "autograd kernel opcode range is empty"
    comptime assert OP_AGK_FIRST > OP_AG_LAST or OP_AGK_LAST < OP_AG_FIRST, "autograd kernel opcodes overlap the tape's"
    comptime assert OP_AGK_FIRST > OP_AGD_LAST or OP_AGK_LAST < OP_AGD_FIRST, "autograd kernel opcodes overlap the data family"
    comptime assert OP_AGK_FIRST > OP_AGO_LAST or OP_AGK_LAST < OP_AGO_FIRST, "autograd kernel opcodes overlap the optim family"
    comptime assert OP_AGK_FIRST > OP_LS_LAST or OP_AGK_LAST < OP_LS_FIRST, "autograd kernel opcodes overlap the loss family"
    comptime assert OP_AGK_FIRST > OP_AGM_LAST or OP_AGK_LAST < OP_AGM_FIRST, "autograd kernel opcodes overlap the model family"
    comptime assert (OP_CELL_FWD_SCAN < OP_AGK_FIRST or OP_CELL_FWD_SCAN > OP_AGK_LAST) and (
        OP_CELL_BWD_SCAN < OP_AGK_FIRST or OP_CELL_BWD_SCAN > OP_AGK_LAST
    ), "autograd kernel opcode collides with recurrent scan"
    # The tape's fused nodes (autograd/pass1_ops.mojo), a range of their own.
    comptime assert OP_P1_FIRST <= OP_P1_LAST, "autograd fused opcode range is empty"
    comptime assert OP_P1_FIRST > OP_AG_LAST or OP_P1_LAST < OP_AG_FIRST, "fused opcodes collide with autograd"
    comptime assert (OP_CELL_FWD_SCAN < OP_P1_FIRST or OP_CELL_FWD_SCAN > OP_P1_LAST) and (
        OP_CELL_BWD_SCAN < OP_P1_FIRST or OP_CELL_BWD_SCAN > OP_P1_LAST
    ), "fused opcode collides with recurrent scan"
    comptime assert OP_P1_LAST < OP_AGD_FIRST or OP_P1_FIRST > OP_AGD_LAST, "fused opcodes overlap the data family"
    comptime assert OP_P1_LAST < OP_AGO_FIRST or OP_P1_FIRST > OP_AGO_LAST, "fused opcodes overlap the optim family"
    comptime assert OP_P1_LAST < OP_LS_FIRST or OP_P1_FIRST > OP_LS_LAST, "fused opcodes overlap the loss family"
    comptime assert OP_P1_LAST < OP_AGM_FIRST or OP_P1_FIRST > OP_AGM_LAST, "fused opcodes overlap the model family"
    comptime assert OP_P1_LAST < OP_AGK_FIRST or OP_P1_FIRST > OP_AGK_LAST, "fused opcodes overlap the kernel family"
    # The MLP loss block (sequence/mlp.mojo MLP_LOSSBLOCK, lane
    # ag-pass3-lossblock, 1600..), disjoint from every autograd range and the scans.
    comptime assert OP_MLP_LB_FIRST <= OP_MLP_LB_LAST, "MLP loss-block opcode range is empty"
    comptime assert OP_MLP_LB_FIRST > OP_AG_LAST or OP_MLP_LB_LAST < OP_AG_FIRST, "MLP loss-block opcodes overlap the tape's"
    comptime assert OP_MLP_LB_FIRST > OP_AGD_LAST or OP_MLP_LB_LAST < OP_AGD_FIRST, "MLP loss-block opcodes overlap the data family"
    comptime assert OP_MLP_LB_FIRST > OP_AGO_LAST or OP_MLP_LB_LAST < OP_AGO_FIRST, "MLP loss-block opcodes overlap the optim family"
    comptime assert OP_MLP_LB_FIRST > OP_LS_LAST or OP_MLP_LB_LAST < OP_LS_FIRST, "MLP loss-block opcodes overlap the loss family"
    comptime assert OP_MLP_LB_FIRST > OP_AGM_LAST or OP_MLP_LB_LAST < OP_AGM_FIRST, "MLP loss-block opcodes overlap the model family"
    comptime assert OP_MLP_LB_FIRST > OP_AGK_LAST or OP_MLP_LB_LAST < OP_AGK_FIRST, "MLP loss-block opcodes overlap the kernel family"
    comptime assert OP_MLP_LB_FIRST > OP_P1_LAST or OP_MLP_LB_LAST < OP_P1_FIRST, "MLP loss-block opcodes overlap the fused family"
    comptime assert (OP_CELL_FWD_SCAN < OP_MLP_LB_FIRST or OP_CELL_FWD_SCAN > OP_MLP_LB_LAST) and (
        OP_CELL_BWD_SCAN < OP_MLP_LB_FIRST or OP_CELL_BWD_SCAN > OP_MLP_LB_LAST
    ), "MLP loss-block opcode collides with recurrent scan"
    # The fold tree's level family (autograd/ops.mojo OP_AGF_*, 1700..; lane
    # ag-pass3-fold), disjoint from every other autograd range and the scans.
    comptime assert OP_AGF_FIRST <= OP_AGF_LAST, "fold level opcode range is empty"
    comptime assert OP_AGF_FIRST > OP_AG_LAST or OP_AGF_LAST < OP_AG_FIRST, "fold level opcodes overlap the tape's"
    comptime assert OP_AGF_FIRST > OP_AGD_LAST or OP_AGF_LAST < OP_AGD_FIRST, "fold level opcodes overlap the data family"
    comptime assert OP_AGF_FIRST > OP_AGO_LAST or OP_AGF_LAST < OP_AGO_FIRST, "fold level opcodes overlap the optim family"
    comptime assert OP_AGF_FIRST > OP_LS_LAST or OP_AGF_LAST < OP_LS_FIRST, "fold level opcodes overlap the loss family"
    comptime assert OP_AGF_FIRST > OP_AGM_LAST or OP_AGF_LAST < OP_AGM_FIRST, "fold level opcodes overlap the model family"
    comptime assert OP_AGF_FIRST > OP_AGK_LAST or OP_AGF_LAST < OP_AGK_FIRST, "fold level opcodes overlap the kernel family"
    comptime assert OP_AGF_FIRST > OP_P1_LAST or OP_AGF_LAST < OP_P1_FIRST, "fold level opcodes overlap the fused family"
    comptime assert (OP_CELL_FWD_SCAN < OP_AGF_FIRST or OP_CELL_FWD_SCAN > OP_AGF_LAST) and (
        OP_CELL_BWD_SCAN < OP_AGF_FIRST or OP_CELL_BWD_SCAN > OP_AGF_LAST
    ), "fold level opcode collides with recurrent scan"
    comptime assert OP_AGF_FIRST > OP_MLP_LB_LAST or OP_AGF_LAST < OP_MLP_LB_FIRST, "fold level opcodes overlap the MLP loss block"
    # The composed-step family (autograd/composed_ops.mojo OP_AGC_*, 2000..;
    # lane ag-pass5-composed), disjoint from every other autograd range and the scans.
    comptime assert OP_AGC_FIRST <= OP_AGC_LAST, "composed-step opcode range is empty"
    comptime assert OP_AGC_FIRST > OP_AG_LAST or OP_AGC_LAST < OP_AG_FIRST, "composed-step opcodes overlap the tape's"
    comptime assert OP_AGC_FIRST > OP_AGD_LAST or OP_AGC_LAST < OP_AGD_FIRST, "composed-step opcodes overlap the data family"
    comptime assert OP_AGC_FIRST > OP_AGO_LAST or OP_AGC_LAST < OP_AGO_FIRST, "composed-step opcodes overlap the optim family"
    comptime assert OP_AGC_FIRST > OP_LS_LAST or OP_AGC_LAST < OP_LS_FIRST, "composed-step opcodes overlap the loss family"
    comptime assert OP_AGC_FIRST > OP_AGM_LAST or OP_AGC_LAST < OP_AGM_FIRST, "composed-step opcodes overlap the model family"
    comptime assert OP_AGC_FIRST > OP_AGK_LAST or OP_AGC_LAST < OP_AGK_FIRST, "composed-step opcodes overlap the kernel family"
    comptime assert OP_AGC_FIRST > OP_P1_LAST or OP_AGC_LAST < OP_P1_FIRST, "composed-step opcodes overlap the fused family"
    comptime assert OP_AGC_FIRST > OP_MLP_LB_LAST or OP_AGC_LAST < OP_MLP_LB_FIRST, "composed-step opcodes overlap the MLP loss block"
    comptime assert OP_AGC_FIRST > OP_AGF_LAST or OP_AGC_LAST < OP_AGF_FIRST, "composed-step opcodes overlap the fold levels"
    comptime assert (OP_CELL_FWD_SCAN < OP_AGC_FIRST or OP_CELL_FWD_SCAN > OP_AGC_LAST) and (
        OP_CELL_BWD_SCAN < OP_AGC_FIRST or OP_CELL_BWD_SCAN > OP_AGC_LAST
    ), "composed-step opcode collides with recurrent scan"
    # The pass-6 rows family (autograd/row_ops.mojo OP_ROW_*, 2200..; lane
    # ag-pass6-rows), disjoint from every other autograd range and the scans.
    comptime assert OP_ROW_FIRST <= OP_ROW_LAST, "rows opcode range is empty"
    comptime assert OP_ROW_FIRST > OP_AG_LAST or OP_ROW_LAST < OP_AG_FIRST, "rows opcodes overlap the tape's"
    comptime assert OP_ROW_FIRST > OP_AGD_LAST or OP_ROW_LAST < OP_AGD_FIRST, "rows opcodes overlap the data family"
    comptime assert OP_ROW_FIRST > OP_AGO_LAST or OP_ROW_LAST < OP_AGO_FIRST, "rows opcodes overlap the optim family"
    comptime assert OP_ROW_FIRST > OP_LS_LAST or OP_ROW_LAST < OP_LS_FIRST, "rows opcodes overlap the loss family"
    comptime assert OP_ROW_FIRST > OP_AGM_LAST or OP_ROW_LAST < OP_AGM_FIRST, "rows opcodes overlap the model family"
    comptime assert OP_ROW_FIRST > OP_AGK_LAST or OP_ROW_LAST < OP_AGK_FIRST, "rows opcodes overlap the kernel family"
    comptime assert OP_ROW_FIRST > OP_P1_LAST or OP_ROW_LAST < OP_P1_FIRST, "rows opcodes overlap the fused family"
    comptime assert OP_ROW_FIRST > OP_MLP_LB_LAST or OP_ROW_LAST < OP_MLP_LB_FIRST, "rows opcodes overlap the MLP loss block"
    comptime assert OP_ROW_FIRST > OP_AGF_LAST or OP_ROW_LAST < OP_AGF_FIRST, "rows opcodes overlap the fold levels"
    comptime assert OP_ROW_FIRST > OP_AGC_LAST or OP_ROW_LAST < OP_AGC_FIRST, "rows opcodes overlap the composed step"
    comptime assert (OP_CELL_FWD_SCAN < OP_ROW_FIRST or OP_CELL_FWD_SCAN > OP_ROW_LAST) and (
        OP_CELL_BWD_SCAN < OP_ROW_FIRST or OP_CELL_BWD_SCAN > OP_ROW_LAST
    ), "rows opcode collides with recurrent scan"
    # The pass-6 host lane's family (autograd/optim.mojo OP_AGH_*, 2400..;
    # lane ag-pass6-host), disjoint from every other autograd range and the scans.
    comptime assert OP_AGH_FIRST <= OP_AGH_LAST, "pass-6 host opcode range is empty"
    comptime assert OP_AGH_FIRST > OP_AG_LAST or OP_AGH_LAST < OP_AG_FIRST, "pass-6 host opcodes overlap the tape's"
    comptime assert OP_AGH_FIRST > OP_AGD_LAST or OP_AGH_LAST < OP_AGD_FIRST, "pass-6 host opcodes overlap the data family"
    comptime assert OP_AGH_FIRST > OP_AGO_LAST or OP_AGH_LAST < OP_AGO_FIRST, "pass-6 host opcodes overlap the optim family"
    comptime assert OP_AGH_FIRST > OP_LS_LAST or OP_AGH_LAST < OP_LS_FIRST, "pass-6 host opcodes overlap the loss family"
    comptime assert OP_AGH_FIRST > OP_AGM_LAST or OP_AGH_LAST < OP_AGM_FIRST, "pass-6 host opcodes overlap the model family"
    comptime assert OP_AGH_FIRST > OP_AGK_LAST or OP_AGH_LAST < OP_AGK_FIRST, "pass-6 host opcodes overlap the kernel family"
    comptime assert OP_AGH_FIRST > OP_P1_LAST or OP_AGH_LAST < OP_P1_FIRST, "pass-6 host opcodes overlap the fused family"
    comptime assert OP_AGH_FIRST > OP_MLP_LB_LAST or OP_AGH_LAST < OP_MLP_LB_FIRST, "pass-6 host opcodes overlap the MLP loss block"
    comptime assert OP_AGH_FIRST > OP_AGF_LAST or OP_AGH_LAST < OP_AGF_FIRST, "pass-6 host opcodes overlap the fold levels"
    comptime assert OP_AGH_FIRST > OP_AGC_LAST or OP_AGH_LAST < OP_AGC_FIRST, "pass-6 host opcodes overlap the composed step"
    comptime assert (OP_CELL_FWD_SCAN < OP_AGH_FIRST or OP_CELL_FWD_SCAN > OP_AGH_LAST) and (
        OP_CELL_BWD_SCAN < OP_AGH_FIRST or OP_CELL_BWD_SCAN > OP_AGH_LAST
    ), "pass-6 host opcode collides with recurrent scan"
    comptime assert OP_AGH_FIRST > OP_ROW_LAST or OP_AGH_LAST < OP_ROW_FIRST, "pass-6 host opcodes overlap the rows family"
    # The fold lane's loss-leaf family (autograd/fold_ops.mojo OP_AGS_*, 2300..;
    # lane ag-pass6-fold), disjoint from every other autograd range and the scans.
    comptime assert OP_AGS_FIRST <= OP_AGS_LAST, "loss-leaf opcode range is empty"
    comptime assert OP_AGS_FIRST > OP_AG_LAST or OP_AGS_LAST < OP_AG_FIRST, "loss-leaf opcodes overlap the tape's"
    comptime assert OP_AGS_FIRST > OP_AGD_LAST or OP_AGS_LAST < OP_AGD_FIRST, "loss-leaf opcodes overlap the data family"
    comptime assert OP_AGS_FIRST > OP_AGO_LAST or OP_AGS_LAST < OP_AGO_FIRST, "loss-leaf opcodes overlap the optim family"
    comptime assert OP_AGS_FIRST > OP_LS_LAST or OP_AGS_LAST < OP_LS_FIRST, "loss-leaf opcodes overlap the loss family"
    comptime assert OP_AGS_FIRST > OP_AGM_LAST or OP_AGS_LAST < OP_AGM_FIRST, "loss-leaf opcodes overlap the model family"
    comptime assert OP_AGS_FIRST > OP_AGK_LAST or OP_AGS_LAST < OP_AGK_FIRST, "loss-leaf opcodes overlap the kernel family"
    comptime assert OP_AGS_FIRST > OP_P1_LAST or OP_AGS_LAST < OP_P1_FIRST, "loss-leaf opcodes overlap the fused family"
    comptime assert OP_AGS_FIRST > OP_MLP_LB_LAST or OP_AGS_LAST < OP_MLP_LB_FIRST, "loss-leaf opcodes overlap the MLP loss block"
    comptime assert OP_AGS_FIRST > OP_AGF_LAST or OP_AGS_LAST < OP_AGF_FIRST, "loss-leaf opcodes overlap the fold levels"
    comptime assert OP_AGS_FIRST > OP_AGC_LAST or OP_AGS_LAST < OP_AGC_FIRST, "loss-leaf opcodes overlap the composed step"
    comptime assert (OP_CELL_FWD_SCAN < OP_AGS_FIRST or OP_CELL_FWD_SCAN > OP_AGS_LAST) and (
        OP_CELL_BWD_SCAN < OP_AGS_FIRST or OP_CELL_BWD_SCAN > OP_AGS_LAST
    ), "loss-leaf opcode collides with recurrent scan"
    # The pass-6 GEMM family (sequence/gemm_split.mojo OP_GK_*, 2100..;
    # lane ag-pass6-gemm), disjoint from every autograd range and the scans.
    comptime assert OP_GK_FIRST <= OP_GK_LAST, "pass-6 gemm opcode range is empty"
    comptime assert OP_GK_FIRST > OP_AGC_LAST or OP_GK_LAST < OP_AGC_FIRST, "pass-6 gemm opcodes overlap the composed family"
    comptime assert OP_GK_FIRST > OP_AG_LAST or OP_GK_LAST < OP_AG_FIRST, "pass-6 gemm opcodes overlap the tape's"
    comptime assert OP_GK_FIRST > OP_AGK_LAST or OP_GK_LAST < OP_AGK_FIRST, "pass-6 gemm opcodes overlap the kernel family"
    comptime assert OP_GK_FIRST > OP_AGF_LAST or OP_GK_LAST < OP_AGF_FIRST, "pass-6 gemm opcodes overlap the fold levels"
    comptime assert OP_GK_FIRST > OP_P1_LAST or OP_GK_LAST < OP_P1_FIRST, "pass-6 gemm opcodes overlap the fused family"
    comptime assert OP_GK_FIRST > OP_MLP_LB_LAST or OP_GK_LAST < OP_MLP_LB_FIRST, "pass-6 gemm opcodes overlap the MLP loss block"
    comptime assert (OP_CELL_FWD_SCAN < OP_GK_FIRST or OP_CELL_FWD_SCAN > OP_GK_LAST) and (
        OP_CELL_BWD_SCAN < OP_GK_FIRST or OP_CELL_BWD_SCAN > OP_GK_LAST
    ), "pass-6 gemm opcode collides with recurrent scan"
    # The MoE backward family (autograd/kernels/moe.mojo OP_MOEB_*, 2902..;
    # lane ag-moe-backward), disjoint from every autograd range and the scans.
    comptime assert OP_MOEB_FIRST <= OP_MOEB_LAST, "MoE backward opcode range is empty"
    comptime assert OP_MOEB_FIRST > OP_AG_LAST or OP_MOEB_LAST < OP_AG_FIRST, "MoE backward opcodes overlap the tape's"
    comptime assert OP_MOEB_FIRST > OP_AGD_LAST or OP_MOEB_LAST < OP_AGD_FIRST, "MoE backward opcodes overlap the data family"
    comptime assert OP_MOEB_FIRST > OP_AGO_LAST or OP_MOEB_LAST < OP_AGO_FIRST, "MoE backward opcodes overlap the optim family"
    comptime assert OP_MOEB_FIRST > OP_LS_LAST or OP_MOEB_LAST < OP_LS_FIRST, "MoE backward opcodes overlap the loss family"
    comptime assert OP_MOEB_FIRST > OP_AGM_LAST or OP_MOEB_LAST < OP_AGM_FIRST, "MoE backward opcodes overlap the model family"
    comptime assert OP_MOEB_FIRST > OP_AGK_LAST or OP_MOEB_LAST < OP_AGK_FIRST, "MoE backward opcodes overlap the kernel family"
    comptime assert OP_MOEB_FIRST > OP_P1_LAST or OP_MOEB_LAST < OP_P1_FIRST, "MoE backward opcodes overlap the fused family"
    comptime assert OP_MOEB_FIRST > OP_MLP_LB_LAST or OP_MOEB_LAST < OP_MLP_LB_FIRST, "MoE backward opcodes overlap the MLP loss block"
    comptime assert OP_MOEB_FIRST > OP_AGF_LAST or OP_MOEB_LAST < OP_AGF_FIRST, "MoE backward opcodes overlap the fold levels"
    comptime assert OP_MOEB_FIRST > OP_AGC_LAST or OP_MOEB_LAST < OP_AGC_FIRST, "MoE backward opcodes overlap the composed step"
    comptime assert OP_MOEB_FIRST > OP_ROW_LAST or OP_MOEB_LAST < OP_ROW_FIRST, "MoE backward opcodes overlap the rows family"
    comptime assert OP_MOEB_FIRST > OP_AGH_LAST or OP_MOEB_LAST < OP_AGH_FIRST, "MoE backward opcodes overlap the pass-6 host family"
    comptime assert OP_MOEB_FIRST > OP_AGS_LAST or OP_MOEB_LAST < OP_AGS_FIRST, "MoE backward opcodes overlap the loss-leaf family"
    comptime assert OP_MOEB_FIRST > OP_GK_LAST or OP_MOEB_LAST < OP_GK_FIRST, "MoE backward opcodes overlap the pass-6 gemm family"
    comptime assert (OP_CELL_FWD_SCAN < OP_MOEB_FIRST or OP_CELL_FWD_SCAN > OP_MOEB_LAST) and (
        OP_CELL_BWD_SCAN < OP_MOEB_FIRST or OP_CELL_BWD_SCAN > OP_MOEB_LAST
    ), "MoE backward opcode collides with recurrent scan"
    # The embedding tape op's family (autograd/embedding_ops.mojo OP_EMB_*,
    # 2700..; lane ag-embedding-op), above every other autograd range.
    comptime assert OP_EMB_FIRST <= OP_EMB_LAST, "embedding opcode range is empty"
    comptime assert OP_EMB_FIRST > OP_AGH_LAST and OP_EMB_FIRST > OP_AGS_LAST and OP_EMB_FIRST > OP_ROW_LAST and OP_EMB_FIRST > OP_GK_LAST and OP_EMB_FIRST > OP_AGC_LAST, "embedding opcodes overlap a lower family"
    comptime assert OP_EMB_FIRST > OP_AG_LAST and OP_EMB_FIRST > OP_AGD_LAST and OP_EMB_FIRST > OP_AGO_LAST and OP_EMB_FIRST > OP_LS_LAST and OP_EMB_FIRST > OP_AGM_LAST and OP_EMB_FIRST > OP_AGK_LAST and OP_EMB_FIRST > OP_P1_LAST and OP_EMB_FIRST > OP_AGF_LAST and OP_EMB_FIRST > OP_MLP_LB_LAST, "embedding opcodes overlap an autograd family"
    comptime assert (OP_CELL_FWD_SCAN < OP_EMB_FIRST or OP_CELL_FWD_SCAN > OP_EMB_LAST) and (
        OP_CELL_BWD_SCAN < OP_EMB_FIRST or OP_CELL_BWD_SCAN > OP_EMB_LAST
    ), "embedding opcode collides with recurrent scan"
    # The recorded loss VJPs' constants (autograd/higher_loss_ops.mojo
    # OP_HL_*, 3610..3619; lane ag-ho-fused, H2 of AUTOGRAD_HIGHER_ORDER.md),
    # above the cast range (itself above every other autograd range); the
    # fence against H1's OP_HO_* range (3600..3609) is in apply_higher_loss.
    comptime assert OP_HL_FIRST <= OP_HL_LAST, "recorded-loss opcode range is empty"
    comptime assert OP_HL_FIRST > OP_CAST_LAST and OP_HL_FIRST > OP_EMB_LAST, "recorded-loss opcodes overlap a lower family"
    comptime assert (OP_CELL_FWD_SCAN < OP_HL_FIRST or OP_CELL_FWD_SCAN > OP_HL_LAST) and (
        OP_CELL_BWD_SCAN < OP_HL_FIRST or OP_CELL_BWD_SCAN > OP_HL_LAST
    ), "recorded-loss opcode collides with recurrent scan"
    # The input cast and label gather (autograd/cast_ops.mojo OP_CAST_*,
    # 3500..; lane ag-thin-glue), above every other autograd range.
    comptime assert OP_CAST_FIRST <= OP_CAST_LAST, "cast opcode range is empty"
    comptime assert OP_CAST_FIRST > OP_EMB_LAST and OP_CAST_FIRST > OP_MOEB_LAST and OP_CAST_FIRST > OP_AGH_LAST and OP_CAST_FIRST > OP_AGS_LAST and OP_CAST_FIRST > OP_ROW_LAST and OP_CAST_FIRST > OP_GK_LAST and OP_CAST_FIRST > OP_AGC_LAST, "cast opcodes overlap a lower family"
    comptime assert OP_CAST_FIRST > OP_AG_LAST and OP_CAST_FIRST > OP_AGD_LAST and OP_CAST_FIRST > OP_AGO_LAST and OP_CAST_FIRST > OP_LS_LAST and OP_CAST_FIRST > OP_AGM_LAST and OP_CAST_FIRST > OP_AGK_LAST and OP_CAST_FIRST > OP_P1_LAST and OP_CAST_FIRST > OP_AGF_LAST and OP_CAST_FIRST > OP_MLP_LB_LAST, "cast opcodes overlap an autograd family"
    comptime assert (OP_CELL_FWD_SCAN < OP_CAST_FIRST or OP_CELL_FWD_SCAN > OP_CAST_LAST) and (
        OP_CELL_BWD_SCAN < OP_CAST_FIRST or OP_CELL_BWD_SCAN > OP_CAST_LAST
    ), "cast opcode collides with recurrent scan"
    # ---- lane ag-rankn-core: the rank-N view copy (autograd/rankn_ops.mojo
    # OP_RNC_*, 4100..4109; plan AUTOGRAD_RANKN (git history) section 7), above the
    # cast family and the higher-order plan's 3600..3619.
    comptime assert OP_RNC_FIRST <= OP_RNC_LAST, "rank-N core opcode range is empty"
    comptime assert OP_RNC_FIRST > OP_CAST_LAST and OP_RNC_FIRST > OP_EMB_LAST and OP_RNC_FIRST > OP_MOEB_LAST and OP_RNC_FIRST > OP_AGH_LAST and OP_RNC_FIRST > OP_AGS_LAST and OP_RNC_FIRST > OP_ROW_LAST and OP_RNC_FIRST > OP_GK_LAST and OP_RNC_FIRST > OP_AGC_LAST, "rank-N core opcodes overlap a lower family"
    comptime assert OP_RNC_FIRST > OP_AG_LAST and OP_RNC_FIRST > OP_AGD_LAST and OP_RNC_FIRST > OP_AGO_LAST and OP_RNC_FIRST > OP_LS_LAST and OP_RNC_FIRST > OP_AGM_LAST and OP_RNC_FIRST > OP_AGK_LAST and OP_RNC_FIRST > OP_P1_LAST and OP_RNC_FIRST > OP_AGF_LAST and OP_RNC_FIRST > OP_MLP_LB_LAST, "rank-N core opcodes overlap an autograd family"
    comptime assert OP_RNC_FIRST > 3619, "rank-N core opcodes overlap the higher-order range 3600..3619"
    comptime assert (OP_CELL_FWD_SCAN < OP_RNC_FIRST or OP_CELL_FWD_SCAN > OP_RNC_LAST) and (
        OP_CELL_BWD_SCAN < OP_RNC_FIRST or OP_CELL_BWD_SCAN > OP_RNC_LAST
    ), "rank-N core opcode collides with recurrent scan"
    # ---- end lane ag-rankn-core
    # >>> lane ag-rankn-fold: the rank-N broadcast / reduction / max family
    # (autograd/rankn_fold_ops.mojo OP_RNF_*, 4200..4219; plan AUTOGRAD_RANKN (git history) 7)
    comptime assert OP_RNF_FIRST <= OP_RNF_LAST, "rank-N fold opcode range is empty"
    comptime assert OP_RNF_FIRST > OP_CAST_LAST and OP_RNF_FIRST > OP_EMB_LAST and OP_RNF_FIRST > OP_MOEB_LAST and OP_RNF_FIRST > OP_AGH_LAST and OP_RNF_FIRST > OP_AGS_LAST and OP_RNF_FIRST > OP_ROW_LAST and OP_RNF_FIRST > OP_GK_LAST and OP_RNF_FIRST > OP_AGC_LAST, "rank-N fold opcodes overlap a lower family"
    comptime assert OP_RNF_FIRST > OP_AG_LAST and OP_RNF_FIRST > OP_AGD_LAST and OP_RNF_FIRST > OP_AGO_LAST and OP_RNF_FIRST > OP_LS_LAST and OP_RNF_FIRST > OP_AGM_LAST and OP_RNF_FIRST > OP_AGK_LAST and OP_RNF_FIRST > OP_P1_LAST and OP_RNF_FIRST > OP_AGF_LAST and OP_RNF_FIRST > OP_MLP_LB_LAST, "rank-N fold opcodes overlap an autograd family"
    comptime assert (OP_CELL_FWD_SCAN < OP_RNF_FIRST or OP_CELL_FWD_SCAN > OP_RNF_LAST) and (
        OP_CELL_BWD_SCAN < OP_RNF_FIRST or OP_CELL_BWD_SCAN > OP_RNF_LAST
    ), "rank-N fold opcode collides with recurrent scan"
    # <<< lane ag-rankn-fold
    # lane ag-rankn-bmm: the batched matrix product (autograd/rankn_bmm_ops.mojo
    # OP_RNB_*, 4300..4309), above every other autograd range.
    comptime assert OP_RNB_FIRST <= OP_RNB_LAST, "rank-N bmm opcode range is empty"
    comptime assert OP_RNB_FIRST > OP_CAST_LAST and OP_RNB_FIRST > OP_EMB_LAST and OP_RNB_FIRST > OP_MOEB_LAST and OP_RNB_FIRST > OP_AGH_LAST and OP_RNB_FIRST > OP_AGS_LAST and OP_RNB_FIRST > OP_ROW_LAST and OP_RNB_FIRST > OP_GK_LAST and OP_RNB_FIRST > OP_AGC_LAST, "rank-N bmm opcodes overlap a lower family"
    comptime assert OP_RNB_FIRST > OP_AG_LAST and OP_RNB_FIRST > OP_AGD_LAST and OP_RNB_FIRST > OP_AGO_LAST and OP_RNB_FIRST > OP_LS_LAST and OP_RNB_FIRST > OP_AGM_LAST and OP_RNB_FIRST > OP_AGK_LAST and OP_RNB_FIRST > OP_P1_LAST and OP_RNB_FIRST > OP_AGF_LAST and OP_RNB_FIRST > OP_MLP_LB_LAST, "rank-N bmm opcodes overlap an autograd family"
    comptime assert (OP_CELL_FWD_SCAN < OP_RNB_FIRST or OP_CELL_FWD_SCAN > OP_RNB_LAST) and (
        OP_CELL_BWD_SCAN < OP_RNB_FIRST or OP_CELL_BWD_SCAN > OP_RNB_LAST
    ), "rank-N bmm opcode collides with recurrent scan"
    # ---- rank-N layout (lane ag-rankn-layout; autograd/rankn_layout_ops.mojo
    # OP_RNL_*, 4400..4409, plan AUTOGRAD_RANKN (git history) section 7) ----
    comptime assert OP_RNL_FIRST <= OP_RNL_LAST, "rank-N layout opcode range is empty"
    comptime assert OP_RNL_FIRST > OP_CAST_LAST and OP_RNL_FIRST > OP_EMB_LAST and OP_RNL_FIRST > OP_MOEB_LAST and OP_RNL_FIRST > OP_AGH_LAST and OP_RNL_FIRST > OP_AGS_LAST and OP_RNL_FIRST > OP_ROW_LAST and OP_RNL_FIRST > OP_GK_LAST and OP_RNL_FIRST > OP_AGC_LAST, "rank-N layout opcodes overlap a lower family"
    comptime assert OP_RNL_FIRST > OP_AG_LAST and OP_RNL_FIRST > OP_AGD_LAST and OP_RNL_FIRST > OP_AGO_LAST and OP_RNL_FIRST > OP_LS_LAST and OP_RNL_FIRST > OP_AGM_LAST and OP_RNL_FIRST > OP_AGK_LAST and OP_RNL_FIRST > OP_P1_LAST and OP_RNL_FIRST > OP_AGF_LAST and OP_RNL_FIRST > OP_MLP_LB_LAST, "rank-N layout opcodes overlap an autograd family"
    comptime assert (OP_CELL_FWD_SCAN < OP_RNL_FIRST or OP_CELL_FWD_SCAN > OP_RNL_LAST) and (
        OP_CELL_BWD_SCAN < OP_RNL_FIRST or OP_CELL_BWD_SCAN > OP_RNL_LAST
    ), "rank-N layout opcode collides with recurrent scan"
    # ---- end rank-N layout ----
    # ---- lane ag-rankn-conv: the rank-4 conv2d / pool family (autograd/
    # rankn_conv_ops.mojo OP_RNV_*, 4500..4519), above every lower family.
    comptime assert OP_RNV_FIRST <= OP_RNV_LAST, "rank-N conv opcode range is empty"
    comptime assert OP_RNV_FIRST > OP_CAST_LAST and OP_RNV_FIRST > OP_EMB_LAST and OP_RNV_FIRST > OP_MOEB_LAST and OP_RNV_FIRST > OP_AGH_LAST and OP_RNV_FIRST > OP_AGS_LAST and OP_RNV_FIRST > OP_ROW_LAST and OP_RNV_FIRST > OP_GK_LAST and OP_RNV_FIRST > OP_AGC_LAST, "rank-N conv opcodes overlap a lower family"
    comptime assert OP_RNV_FIRST > OP_AG_LAST and OP_RNV_FIRST > OP_AGD_LAST and OP_RNV_FIRST > OP_AGO_LAST and OP_RNV_FIRST > OP_LS_LAST and OP_RNV_FIRST > OP_AGM_LAST and OP_RNV_FIRST > OP_AGK_LAST and OP_RNV_FIRST > OP_P1_LAST and OP_RNV_FIRST > OP_AGF_LAST and OP_RNV_FIRST > OP_MLP_LB_LAST, "rank-N conv opcodes overlap an autograd family"
    comptime assert (OP_CELL_FWD_SCAN < OP_RNV_FIRST or OP_CELL_FWD_SCAN > OP_RNV_LAST) and (
        OP_CELL_BWD_SCAN < OP_RNV_FIRST or OP_CELL_BWD_SCAN > OP_RNV_LAST
    ), "rank-N conv opcode collides with recurrent scan"
    # ---- end lane ag-rankn-conv
    # ---- lane ag-import-kernels: the import elementwise family (autograd/
    # import_ops.mojo OP_IMP_*, 4600..4619), above every other family.
    comptime assert OP_IMP_FIRST <= OP_IMP_LAST, "import opcode range is empty"
    comptime assert OP_KEPT_FIRST > OP_IMP_CHAIN_FWD and OP_KEPT_LAST <= OP_IMP_LAST, "the kept activations' codes are not the import range's last"
    comptime assert OP_IMP_FIRST > OP_RNV_LAST and OP_IMP_FIRST > OP_RNL_LAST and OP_IMP_FIRST > OP_RNB_LAST and OP_IMP_FIRST > OP_RNF_LAST and OP_IMP_FIRST > OP_RNC_LAST and OP_IMP_FIRST > OP_HO_LAST, "import opcodes overlap a rank-N or higher-order family"
    comptime assert OP_IMP_FIRST > OP_CAST_LAST and OP_IMP_FIRST > OP_EMB_LAST and OP_IMP_FIRST > OP_HL_LAST and OP_IMP_FIRST > OP_MOEB_LAST and OP_IMP_FIRST > OP_AGH_LAST and OP_IMP_FIRST > OP_AGS_LAST and OP_IMP_FIRST > OP_ROW_LAST and OP_IMP_FIRST > OP_GK_LAST and OP_IMP_FIRST > OP_AGC_LAST, "import opcodes overlap a lower family"
    comptime assert OP_IMP_FIRST > OP_AG_LAST and OP_IMP_FIRST > OP_AGD_LAST and OP_IMP_FIRST > OP_AGO_LAST and OP_IMP_FIRST > OP_LS_LAST and OP_IMP_FIRST > OP_AGM_LAST and OP_IMP_FIRST > OP_AGK_LAST and OP_IMP_FIRST > OP_P1_LAST and OP_IMP_FIRST > OP_AGF_LAST and OP_IMP_FIRST > OP_MLP_LB_LAST, "import opcodes overlap an autograd family"
    comptime assert (OP_CELL_FWD_SCAN < OP_IMP_FIRST or OP_CELL_FWD_SCAN > OP_IMP_LAST) and (
        OP_CELL_BWD_SCAN < OP_IMP_FIRST or OP_CELL_BWD_SCAN > OP_IMP_LAST
    ), "import opcode collides with recurrent scan"
    # ---- end lane ag-import-kernels
    # lane w1199: the chain family (autograd/chain_ops.mojo OP_CHN_*, 4620..4669), between the import family and the
    # transformer primitives
    comptime assert OP_CHN_FIRST <= OP_CHN_LAST, "chain opcode range is empty"
    comptime assert OP_CHN_FIRST > OP_IMP_LAST and OP_CHN_LAST < OP_TFP_FIRST, "chain opcodes overlap the import family or the transformer primitives"
    comptime assert OP_CHN_FIRST > OP_HO_LAST and OP_CHN_FIRST > OP_RNV_LAST, "chain opcodes overlap a lower family"
    # lane ag-ho-core (H1): the higher-order bodies (autograd/higher_ops.mojo
    # OP_HO_*, 3600..3609), above the cast family.
    comptime assert OP_HO_FIRST <= OP_HO_LAST, "higher-order opcode range is empty"
    comptime assert OP_HO_FIRST > OP_CAST_LAST and OP_HO_FIRST > OP_EMB_LAST and OP_HO_FIRST > OP_MOEB_LAST and OP_HO_FIRST > OP_AGH_LAST and OP_HO_FIRST > OP_AGS_LAST and OP_HO_FIRST > OP_ROW_LAST and OP_HO_FIRST > OP_GK_LAST and OP_HO_FIRST > OP_AGC_LAST, "higher-order opcodes overlap a lower family"
    comptime assert OP_HO_FIRST > OP_AG_LAST and OP_HO_FIRST > OP_AGD_LAST and OP_HO_FIRST > OP_AGO_LAST and OP_HO_FIRST > OP_LS_LAST and OP_HO_FIRST > OP_AGM_LAST and OP_HO_FIRST > OP_AGK_LAST and OP_HO_FIRST > OP_P1_LAST and OP_HO_FIRST > OP_AGF_LAST and OP_HO_FIRST > OP_MLP_LB_LAST, "higher-order opcodes overlap an autograd family"
    comptime assert (OP_CELL_FWD_SCAN < OP_HO_FIRST or OP_CELL_FWD_SCAN > OP_HO_LAST) and (
        OP_CELL_BWD_SCAN < OP_HO_FIRST or OP_CELL_BWD_SCAN > OP_HO_LAST
    ), "higher-order opcode collides with recurrent scan"
    # MOJOLEARN_IDN_ROW_COOP (autograd/row_ops.mojo): the softmax rows in the
    # fold32 order on the host and the device's one-thread rows, the twin of
    # the coop cell DeviceExec runs for rows of >= 32 columns
    comptime if ROW_COOP and OP == OP_AG_SOFTMAX_FWD:
        row_softmax_fwd(t, a)
    elif ROW_COOP and OP == OP_AG_SOFTMAX_VJP:
        row_softmax_vjp(t, a)
    elif OP >= OP_AG_FIRST and OP <= OP_AG_LAST:
        apply_autograd[OP](t, a)
    elif OP >= OP_AGD_FIRST and OP <= OP_AGD_LAST:
        apply_autograd_data[OP](t, a)
    elif OP >= OP_AGO_FIRST and OP <= OP_AGO_LAST:
        apply_optim[OP](t, a)
    elif OP >= OP_LS_FIRST and OP <= OP_LS_LAST:
        apply_losses[OP](t, a)
    elif OP >= OP_AGM_FIRST and OP <= OP_AGM_LAST:
        apply_model_ops[OP](t, a)
    elif OP == OP_AGK_GEMM_EPI:
        # the tape's GEMM with epilogue: op_gemm_epi's words with the follower
        # applied before the one store (lane ag-pass3-impl; DeviceExec tiles
        # it where OP_GEMM is tiled, sequence/gemm_tiled.mojo)
        op_agk_gemm_epi(t, a)
    elif OP >= OP_AGK_FIRST and OP <= OP_AGK_LAST:
        apply_autograd_kernels[OP](t, a)
    elif OP >= OP_P1_FIRST and OP <= OP_P1_LAST:
        apply_pass1[OP](t, a)
    elif OP >= OP_AGF_FIRST and OP <= OP_AGF_LAST:
        apply_autograd_fold[OP](t, a)
    elif OP >= OP_AGC_FIRST and OP <= OP_AGC_LAST:
        apply_composed[OP](t, a)
    elif OP >= OP_ROW_FIRST and OP <= OP_ROW_LAST:
        apply_rows[OP](t, a)
    elif OP >= OP_AGH_FIRST and OP <= OP_AGH_LAST:
        apply_optim_fused[OP](t, a)
    elif OP >= OP_AGS_FIRST and OP <= OP_AGS_LAST:
        apply_fold_ops[OP](t, a)
    elif OP >= OP_MOEB_FIRST and OP <= OP_MOEB_LAST:
        apply_moe_backward[OP](t, a)
    elif OP >= OP_EMB_FIRST and OP <= OP_EMB_LAST:
        apply_embedding[OP](t, a)
    elif OP >= OP_HL_FIRST and OP <= OP_HL_LAST:
        apply_higher_loss[OP](t, a)
    elif OP >= OP_CAST_FIRST and OP <= OP_CAST_LAST:
        apply_cast[OP](t, a)
    elif OP >= OP_RNC_FIRST and OP <= OP_RNC_LAST:
        # lane ag-rankn-core: the rank-N view copy
        apply_rankn_core[OP](t, a)
    # >>> lane ag-rankn-fold
    elif OP >= OP_RNF_FIRST and OP <= OP_RNF_LAST:
        apply_rankn_fold[OP](t, a)
    # <<< lane ag-rankn-fold
    elif OP >= OP_RNB_FIRST and OP <= OP_RNB_LAST:
        # lane ag-rankn-bmm: the batched matrix product
        apply_rn_bmm[OP](t, a)
    elif OP >= OP_RNL_FIRST and OP <= OP_RNL_LAST:
        # rank-N layout (lane ag-rankn-layout)
        apply_rankn_layout[OP](t, a)
    elif OP >= OP_RNV_FIRST and OP <= OP_RNV_LAST:
        # lane ag-rankn-conv: rank-4 conv2d and pools
        apply_rankn_conv[OP](t, a)
    elif OP >= OP_KEPT_FIRST and OP <= OP_KEPT_LAST:
        # lane w1194: activations that keep a word for their backward (the last six codes of the import range)
        apply_kept[OP](t, a)
    elif OP >= OP_IMP_FIRST and OP <= OP_IMP_LAST:
        # lane ag-import-kernels: the import elementwise family
        apply_import[OP](t, a)
    elif OP >= OP_CHN_FIRST and OP <= OP_CHN_LAST:
        # lane w1199: the chain family
        apply_chain[OP](t, a)
    elif OP >= OP_HO_FIRST and OP <= OP_HO_LAST:
        apply_higher[OP](t, a)
    elif OP >= OP_TFP_FIRST and OP <= OP_TFP_LAST:
        apply_transformer_primitive[OP](t, a)
    elif OP >= OP_SSM_FIRST and OP <= OP_SSM_LAST:
        apply_ssm[OP](t, a)
    elif OP >= OP_LOOP_FIRST and OP <= OP_LOOP_LAST:
        # lane fix-d3-executor-loops: the program loop's tick, commit, advance
        apply_loop[OP](t, a)
    # nn-attention begin
    elif OP >= OP_NN_FIRST and OP <= OP_NN_LAST:
        apply_nn_attention[OP](t, a)
    # nn-attention end
    elif OP == OP_GEMM:
        op_gemm(t, a)
    elif OP == OP_GEMM_SPLITK:
        op_gemm_splitk(t, a)
    elif OP == OP_GK_SPLIT:
        # lane ag-pass6-gemm: the split-K order of the three GEMM opcodes
        op_gk_split(t, a)
    elif OP == OP_BIAS:
        op_bias(t, a)
    elif OP == OP_COLSUM:
        op_colsum(t, a)
    elif OP == OP_CELL_FWD:
        op_cell_fwd(t, a)
    elif OP == OP_CELL_BWD:
        op_cell_bwd(t, a)
    elif OP == OP_CELL_FWD_H:
        op_cell_fwd_h(t, a)
    elif OP == OP_CELL_BWD_H:
        op_cell_bwd_h(t, a)
    elif OP == OP_CELL_BWD_H_MASK:
        op_cell_bwd_h_mask(t, a)
    elif OP == OP_CELL_FWD_SCAN:
        op_cell_fwd_scan(t, a)
    elif OP == OP_CELL_BWD_SCAN:
        op_cell_bwd_scan(t, a)
    elif OP == OP_GEMM_EPI:
        op_gemm_epi(t, a)
    elif OP == OP_COLSUM_DIV:
        op_colsum_div(t, a)
    elif OP == OP_GEMM_EPI_TAIL:
        op_gemm_epi_tail(t, a)
    elif OP == OP_GATHER_SEQ:
        op_gather_seq(t, a)
    elif OP == OP_GATHER_ROWS:
        op_gather_rows(t, a)
    elif OP == OP_MSE:
        op_mse(t, a)
    elif OP == OP_CE:
        op_ce(t, a)
    elif OP == OP_SUM:
        op_sum(t, a)
    elif OP == OP_OPT:
        op_opt(t, a)
    elif OP == OP_OPT_NEG:
        op_opt_neg(t, a)  # lane w661 (task O): maximize=True's compile-time variant
    elif OP == OP_FILL:
        op_fill(t, a)
    elif OP == OP_COPY:
        op_copy(t, a)
    elif OP == OP_SEQ_OUT:
        op_seq_out(t, a)
    elif OP == OP_SOFTMAX:
        op_softmax(t, a)
    elif OP == OP_STL:
        op_stl(t, a)
    elif OP == OP_STL_STRENGTH:
        op_stl_strength(t, a)
    elif OP == OP_VAR_DESIGN:
        op_var_design(t, a)
    elif OP == OP_COLSCALE:
        op_colscale(t, a)
    elif OP == OP_CHOLSOLVE:
        op_cholsolve(t, a)
    elif OP == OP_ROWSCALE:
        op_rowscale(t, a)
    elif OP == OP_VAR_FORECAST:
        op_var_forecast(t, a)
    elif OP == OP_SUB:
        op_sub(t, a)
    elif OP == OP_SCALE:
        op_scale(t, a)
    elif OP == OP_ACT:
        op_act(t, a)
    elif OP == OP_ACT_BWD:
        op_act_bwd(t, a)
    elif OP == OP_MLP_ROWLOSS:
        op_mlp_rowloss(t, a)
    elif OP == OP_SUMSQ:
        op_sumsq(t, a)
    elif OP == OP_MLP_BLOSS:
        op_mlp_bloss(t, a)
    elif OP == OP_MLP_L2PART:
        op_mlp_l2part(t, a)
    elif OP == OP_MLP_L2FOLD:
        op_mlp_l2fold(t, a)
    elif OP == OP_MLP_ROWPART:
        op_mlp_rowpart(t, a)
    elif OP == OP_MLP_PERM:
        op_mlp_perm(t, a)
    elif OP == OP_MLP_LB_PART:
        op_mlp_lb_part(t, a)
    elif OP == OP_MLP_LB_FOLD:
        op_mlp_lb_fold(t, a)
    elif OP == OP_MLP_LB_EPOCH_PART:
        op_mlp_lb_epoch_part(t, a)
    elif OP == OP_MLP_LB_EPOCH_FOLD:
        op_mlp_lb_epoch_fold(t, a)
    elif OP == OP_MLP_NONFINITE:
        op_mlp_nonfinite(t, a)
    elif OP == OP_MLP_VAL_PART:
        op_mlp_val_part(t, a)
    elif OP == OP_MLP_VAL_FOLD:
        op_mlp_val_fold(t, a)
    elif OP == OP_MLP_LB_PART_POISSON:
        op_mlp_lb_part_poisson(t, a)
    elif OP == OP_MLP_LB_WEIGH:
        op_mlp_lb_weigh(t, a)
    elif OP == OP_MLP_L2_OVER:
        op_mlp_l2_over(t, a)
    elif OP == OP_MLP_VALW_PART:
        op_mlp_valw_part(t, a)
    elif OP == OP_MLP_ROWS_ADD:
        op_mlp_rows_add(t, a)
    elif OP == OP_SEQ_IOTA:
        op_seq_iota(t, a)
    elif OP == OP_PROPHET_PREP:
        op_prophet_prep(t, a)
    elif OP == OP_L2GRAD:
        op_l2grad(t, a)
    elif OP == OP_DIVS:
        op_divs(t, a)
    elif OP == OP_AF_ALPHA:
        op_af_alpha(t, a)
    elif OP == OP_AF_ROW:
        op_af_row(t, a)
    elif OP == OP_AF_COL:
        op_af_col(t, a)
    elif OP == OP_AF_RMEAN:
        op_af_rmean(t, a)
    elif OP == OP_AF_UPDATE_MAT:
        op_af_update_mat(t, a)
    elif OP == OP_AF_VEC:
        op_af_vec(t, a)
    elif OP == OP_AF_DENOM:
        op_af_denom(t, a)
    elif OP == OP_AF_APPLY:
        op_af_apply(t, a)
    elif OP == OP_SEG_SUMSQ:
        op_seg_sumsq(t, a)
    elif OP == OP_CHUNK_SUMSQ:
        op_chunk_sumsq(t, a)
    elif OP == OP_AF_BLK_SUMSQ:
        op_af_blk_sumsq(t, a)
    elif OP == OP_AF_STACK:
        op_af_stack(t, a)
    elif OP == OP_LAMB_UPD:
        op_lamb_upd(t, a)
    elif OP == OP_LAMB_RATIO:
        op_lamb_ratio(t, a)
    elif OP == OP_LAMB_BLK:
        op_lamb_blk(t, a)
    elif OP == OP_LAMB_SEGFOLD:
        op_lamb_segfold(t, a)
    elif OP == OP_LAMB_CLIP:
        op_lamb_clip(t, a)
    elif OP == OP_LAMB_TRUST:
        op_lamb_trust(t, a)
    elif OP == OP_LAMB_APPLY_ALL:
        op_lamb_apply_all(t, a)
    elif OP == OP_LN_FWD:
        op_ln_fwd(t, a)
    elif OP == OP_LN_BWD_X:
        op_ln_bwd_x(t, a)
    elif OP == OP_LN_BWD_W:
        op_ln_bwd_w(t, a)
    elif OP == OP_THETA:
        op_theta(t, a)
    elif OP == OP_THETA_FORECAST:
        op_theta_forecast(t, a)
    elif OP == OP_CROSTON:
        op_croston(t, a)
    elif OP == OP_ETS:
        op_ets(t, a)
    elif OP == OP_ETS_FORECAST:
        op_ets_forecast(t, a)
    elif OP == OP_ETS_LIK:
        op_ets_lik(t, a)
    elif OP == OP_ETS_INIT:
        op_ets_init(t, a)
    elif OP == OP_GARCH:
        op_garch[GARCH_DIST_NORMAL, False](t, a)
    elif OP == OP_PROPHET_FEATURES:
        op_prophet_features(t, a)
    elif OP == OP_PROPHET_FIT:
        op_prophet_fit(t, a)
    elif OP == OP_PROPHET_FG_PART and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.prophet_fast import op_prophet_fg_part
        op_prophet_fg_part(t, a)
    elif OP == OP_PROPHET_FG_SUM and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.prophet_fast import op_prophet_fg_sum
        op_prophet_fg_sum(t, a)
    elif OP == OP_PROPHET_LB_YMAX and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.prophet_fast import op_prophet_lb_ymax
        op_prophet_lb_ymax(t, a)
    elif OP == OP_PROPHET_LB_INIT and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.prophet_fast import op_prophet_lb_init
        op_prophet_lb_init(t, a)
    elif OP == OP_PROPHET_LB_YDIV and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.prophet_fast import op_prophet_lb_ydiv
        op_prophet_lb_ydiv(t, a)
    elif OP == OP_PROPHET_LB_STEP and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.prophet_fast import op_prophet_lb_step
        op_prophet_lb_step(t, a)
    elif OP == OP_PROPHET_LB_ACTIVE and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.prophet_fast import op_prophet_lb_active
        op_prophet_lb_active(t, a)
    elif OP == OP_PROPHET_LB_OUT and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from sequence.prophet_fast import op_prophet_lb_out
        op_prophet_lb_out(t, a)
    elif OP == OP_PROPHET_FG_PART or OP == OP_PROPHET_FG_SUM or OP == OP_PROPHET_LB_YMAX or OP == OP_PROPHET_LB_INIT or OP == OP_PROPHET_LB_YDIV or OP == OP_PROPHET_LB_STEP or OP == OP_PROPHET_LB_ACTIVE or OP == OP_PROPHET_LB_OUT:
        # One of the eight ops above in a build whose kernel form is identical: the branch above was not taken, and
        # without this one the op would compile to a kernel that writes nothing. Only the fast long-series fit
        # launches them (sequence/ops_impl_fast.mojo `prophet_fit_long_fast`, under the same term), so this branch
        # is never instantiated; a new launch site in an identical build fails here, at compile time.
        comptime assert False, "sequence/dispatch.mojo apply: a fast long-series Prophet op (OP_PROPHET_FG_PART, OP_PROPHET_FG_SUM, OP_PROPHET_LB_*) was launched in a build with the identical kernel form; its body is in the fast-only sequence/prophet_fast.mojo"
    elif OP == OP_PROPHET_PREDICT:
        op_prophet_predict(t, a)
    elif OP == OP_MOE_ROUTE:
        op_moe_route(t, a)
    elif OP == OP_MOE_HIDDEN:
        op_moe_hidden[False](t, a)
    elif OP == OP_MOE_OUT:
        op_moe_out(t, a)
    # lane/apple-fast-tsa2: reached only under TSA2_VAR / TSA2_STL
    elif OP == OP_VAR_RESID and TSA2_VAR:
        from sequence.vecar_fast import op_var_resid
        op_var_resid(t, a)
    elif OP == OP_VAR_SIGMA and TSA2_VAR:
        from sequence.vecar_fast import op_var_sigma
        op_var_sigma(t, a)
    elif OP == OP_STL_SEAS and TSA2_STL:
        from sequence.stl_grid import op_stl_seas
        op_stl_seas(t, a)
    elif OP == OP_STL_MA and TSA2_STL:
        from sequence.stl_grid import op_stl_ma
        op_stl_ma(t, a)
    elif OP == OP_STL_LOESS and TSA2_STL:
        from sequence.stl_grid import op_stl_loess
        op_stl_loess(t, a)
    elif OP == OP_STL_DESEAS and TSA2_STL:
        from sequence.stl_grid import op_stl_deseas
        op_stl_deseas(t, a)
    elif OP == OP_STL_FINISH and TSA2_STL:
        from sequence.stl_grid import op_stl_finish
        op_stl_finish(t, a)
    elif OP == OP_VAR_RESID or OP == OP_VAR_SIGMA or OP == OP_STL_SEAS or OP == OP_STL_MA or OP == OP_STL_LOESS or OP == OP_STL_DESEAS or OP == OP_STL_FINISH:
        # One of the seven ops above where TSA2_VAR / TSA2_STL is False (every identical build, and a fast build off
        # Apple): the branch above was not taken, and without this one the op would compile to a kernel that writes
        # nothing. Only `_var_fit_queued` and `_stl_grid_impl` launch them (sequence/ops_impl_fast.mojo, under the
        # same constants), so this branch is never instantiated; a new launch site elsewhere fails here, at compile
        # time.
        comptime assert False, "sequence/dispatch.mojo apply: an Apple fast VAR or STL op (OP_VAR_RESID, OP_VAR_SIGMA, OP_STL_SEAS, OP_STL_MA, OP_STL_LOESS, OP_STL_DESEAS, OP_STL_FINISH) was launched in a build where TSA2_VAR / TSA2_STL is False; its body is in the fast-only sequence/vecar_fast.mojo or sequence/stl_grid.mojo"
    elif OP == OP_ONE_HOT:
        op_one_hot(t, a)
    elif OP == OP_PROBA2:
        op_proba2(t, a)
    # nn-conv begin
    elif OP >= OP_NNC_FIRST and OP <= OP_NNC_LAST:
        comptime assert OP_NNC_FIRST > OP_SSM_LAST and OP_NNC_FIRST > OP_TFP_LAST and OP_NNC_FIRST > OP_IMP_LAST, "nn-conv opcode range overlaps another family"
        apply_nn_conv[OP](t, a)
    # nn-conv end
    # nn-losses-2 begin
    elif OP >= OP_CTC_FIRST and OP <= OP_CTC_LAST:
        comptime assert OP_CTC_FIRST > OP_SSM_LAST and OP_CTC_FIRST > OP_TFP_LAST and OP_CTC_FIRST > OP_IMP_LAST, "nn-losses-2 opcode range overlaps another family"
        apply_nn_ctc[OP](t, a)
    # nn-losses-2 end
    elif OP >= OP_RNO_FIRST and OP <= OP_RNO_LAST:
        comptime assert OP_RNO_FIRST > OP_NN_LAST and OP_RNO_FIRST > OP_CTC_LAST and OP_RNO_FIRST > OP_NNC_LAST and OP_RNO_FIRST > OP_SSM_LAST and OP_RNO_FIRST > OP_TFP_LAST, "rnn-parity opcode range overlaps another family"
        apply_rnn_options[OP](t, a)
    # nn-blocks-qkv begin
    elif OP >= OP_QKV_FIRST and OP <= OP_QKV_LAST:
        comptime assert OP_QKV_FIRST > OP_NN_LAST and OP_QKV_FIRST > OP_CTC_LAST and OP_QKV_FIRST > OP_IMP_LAST, "nn-blocks-qkv opcode range overlaps another family"
        apply_nn_qkv[OP](t, a)
    # nn-blocks-qkv end
    # nn-blocks-scatter begin
    elif OP >= OP_SCT_FIRST and OP <= OP_SCT_LAST:
        comptime assert OP_SCT_FIRST > OP_SSM_LAST and OP_SCT_FIRST > OP_TFP_LAST and OP_SCT_FIRST > OP_IMP_LAST and OP_SCT_FIRST > OP_NN_LAST, "nn-blocks-scatter opcode range overlaps another family"
        apply_nn_scatter[OP](t, a)
    # nn-blocks-scatter end
    # session-ops-extra begin
    elif OP >= OP_SOX_FIRST and OP <= OP_SOX_LAST:
        comptime assert OP_SOX_FIRST > OP_SCT_LAST and OP_SOX_FIRST > OP_QKV_LAST and OP_SOX_FIRST > OP_RNO_LAST and OP_SOX_FIRST > OP_IMP_LAST, "session-ops-extra opcode range overlaps another family"
        apply_session_ops_extra[OP](t, a)
    # session-ops-extra end
    # scvi-1 begin: the special-function family (autograd/special_ops.mojo), 7400..7419, after every other range
    elif OP >= OP_SPF_FIRST and OP <= OP_SPF_LAST:
        comptime assert OP_SPF_FIRST > OP_SOX_LAST and OP_SPF_FIRST > OP_SCT_LAST and OP_SPF_FIRST > OP_QKV_LAST and OP_SPF_FIRST > OP_IMP_LAST, "special-function opcode range overlaps another family"
        apply_special[OP](t, a)
    # scvi-1 end
    # nn-3d-infer begin
    elif OP >= OP_SWI_FIRST and OP <= OP_SWI_LAST:
        comptime assert OP_SWI_FIRST > OP_SOX_LAST and OP_SWI_FIRST > OP_SCT_LAST and OP_SWI_FIRST > OP_QKV_LAST and OP_SWI_FIRST > OP_RNO_LAST and OP_SWI_FIRST > OP_NN_LAST and (OP_SWI_LAST < OP_SPF_FIRST or OP_SWI_FIRST > OP_SPF_LAST), "nn-3d-infer opcode range overlaps another family"
        apply_sliding_window[OP](t, a)
    # nn-3d-infer end
    # onnx-ops-4 begin
    elif OP >= OP_NMS_FIRST and OP <= OP_NMS_LAST:
        comptime assert OP_NMS_FIRST > OP_SWI_LAST and OP_NMS_FIRST > OP_SPF_LAST and OP_NMS_FIRST > OP_SOX_LAST and OP_NMS_FIRST > OP_SCT_LAST, "onnx-ops-4 opcode range overlaps another family"
        apply_nms[OP](t, a)
    # onnx-ops-4 end
    # fft-2 begin: the spectral family on the tape (autograd/spectral_ops.mojo), 7420..7439, after every other range
    elif OP >= OP_SPX_FIRST and OP <= OP_SPX_LAST:
        comptime assert OP_SPX_FIRST > OP_SPF_LAST and OP_SPX_FIRST > OP_SWI_LAST and OP_SPX_FIRST > OP_SOX_LAST and OP_SPX_FIRST > OP_IMP_LAST and OP_SPX_LAST < OP_NMS_FIRST, "spectral opcode range overlaps another family"
        apply_spectral[OP](t, a)
    # fft-2 end
    # p090n-optim begin: the Sequential optimizer family (autograd/nn_optim_ops.mojo), 7540..7559, after every other
    # range
    elif OP >= OP_NNO_FIRST and OP <= OP_NNO_LAST:
        comptime assert OP_NNO_FIRST > OP_NMS_LAST and OP_NNO_FIRST > OP_SPX_LAST and OP_NNO_FIRST > OP_SPF_LAST and OP_NNO_FIRST > OP_SWI_LAST and OP_NNO_FIRST > OP_SOX_LAST and OP_NNO_FIRST > OP_IMP_LAST, "p090n-optim opcode range overlaps another family"
        apply_nn_optim[OP](t, a)
    # p090n-optim end
    # p090n-loss2 begin: compile(ignore_index=...)'s label remap (autograd/nn_losses3_ops.mojo), 7700..7709, after every
    # other range
    elif OP >= OP_NNL3_FIRST and OP <= OP_NNL3_LAST:
        comptime assert OP_NNL3_FIRST > OP_NNO_LAST and OP_NNL3_FIRST > OP_NMS_LAST and OP_NNL3_FIRST > OP_SPX_LAST and OP_NNL3_FIRST > OP_SPF_LAST and OP_NNL3_FIRST > OP_SWI_LAST and OP_NNL3_FIRST > OP_SOX_LAST and OP_NNL3_FIRST > OP_IMP_LAST, "p090n-loss2 opcode range overlaps another family"
        apply_nn_losses3[OP](t, a)
    # p090n-loss2 end
    # nf-leftovers-2 begin: the Sequential graph and spectral kinds' neuralops steps (autograd/nn_graph_ops.mojo),
    # 7720..7729, after every other range
    elif OP >= OP_NGK_FIRST and OP <= OP_NGK_LAST:
        comptime assert OP_NGK_FIRST > OP_NNL3_LAST and OP_NGK_FIRST > OP_NNO_LAST and OP_NGK_FIRST > OP_NMS_LAST and OP_NGK_FIRST > OP_SPX_LAST and OP_NGK_FIRST > OP_SPF_LAST and OP_NGK_FIRST > OP_SWI_LAST and OP_NGK_FIRST > OP_SOX_LAST and OP_NGK_FIRST > OP_IMP_LAST, "nf-leftovers-2 opcode range overlaps another family"
        apply_nn_graph[OP](t, a)
    # nf-leftovers-2 end
    # audit-new-finance begin: GARCH simulation (sequence/garch_sim.mojo), 7760..7769, after every other range
    elif OP >= OP_GSIM_FIRST and OP <= OP_GSIM_LAST:
        comptime assert OP_GSIM_FIRST > OP_NGK_LAST and OP_GSIM_FIRST > OP_NNL3_LAST and OP_GSIM_FIRST > OP_NNO_LAST and OP_GSIM_FIRST > OP_NMS_LAST and OP_GSIM_FIRST > OP_SPX_LAST and OP_GSIM_FIRST > OP_SPF_LAST and OP_GSIM_FIRST > OP_SWI_LAST and OP_GSIM_FIRST > OP_SOX_LAST and OP_GSIM_FIRST > OP_IMP_LAST, "GARCH simulation opcode range overlaps another family"
        apply_garch_sim[OP](t, a)
    # audit-new-finance end
    # prediction intervals and fitted values (sequence/forecast_interval.mojo), 7770..7779, after every other range
    elif OP >= OP_FCI_FIRST and OP <= OP_FCI_LAST:
        comptime assert OP_FCI_FIRST > OP_GSIM_LAST, "forecast interval opcode range overlaps another family"
        apply_forecast_interval[OP](t, a)
    # Prophet's logistic and flat trends (sequence/prophet.mojo), 7780..7789, after every other range
    elif OP >= OP_PGR_FIRST and OP <= OP_PGR_LAST:
        comptime assert OP_PGR_FIRST > OP_FCI_LAST, "Prophet growth opcode range overlaps another family"
        comptime if OP == OP_PROPHET_GROWTH_FIT:
            op_prophet_growth_fit(t, a)
        elif OP == OP_PROPHET_GROWTH_PREDICT:
            op_prophet_growth_predict(t, a)
        elif OP == OP_PROPHET_SLOPE:
            op_prophet_slope(t, a)
        elif OP == OP_PROPHET_GROWTH_SLOPE:
            op_prophet_growth_slope(t, a)
        elif OP == OP_PROPHET_DAY_MARKS:
            op_prophet_day_marks(t, a)
        elif OP == OP_PROPHET_MARKS_FOLD:
            op_prophet_marks_fold(t, a)
    # the backward of a table of distances (autograd/pair_adjoint_ops.mojo), 7790..7809, after every other range
    elif OP >= OP_PAJ_FIRST and OP <= OP_PAJ_LAST:
        comptime assert OP_PAJ_FIRST > OP_PGR_LAST, "pair adjoint opcode range overlaps another family"
        apply_pair_adjoint[OP](t, a)
    # a rule's elementwise operations in float64 (autograd/wide_ops.mojo), 7810..7829, after every other range
    elif OP >= OP_WIDE_FIRST and OP <= OP_WIDE_LAST:
        comptime assert OP_WIDE_FIRST > OP_PAJ_LAST, "wide opcode range overlaps another family"
        apply_wide[OP](t, a)
    # GARCH's other laws and its mean's forecast (sequence/garch_spec.mojo), 7830..7839, after every other range
    elif OP >= OP_GARCH_LAW and OP <= OP_GARCH_LAST:
        comptime assert OP_GARCH_LAW > OP_WIDE_LAST, "GARCH law opcode range overlaps another family"
        comptime if OP <= OP_GARCH_LAW_LAST:
            op_garch[garch_op_density(OP), garch_op_general(OP)](t, a)
        elif OP == OP_GARCH_MEAN:
            op_garch_mean(t, a)
        elif OP == OP_GARCH_SCALE:
            op_garch_scale(t, a)
    # ETS whose series each have their own model (sequence/ets_forms.mojo), 7841..7845, after every other range
    elif OP >= OP_ETSF_FIRST and OP <= OP_ETSF_LAST:
        comptime assert OP_ETSF_FIRST > OP_GARCH_LAST and OP_ETSF_FIRST > OP_STL_STRENGTH, "ETS forms opcode range overlaps another family"
        apply_ets_forms[OP](t, a)
    # the paths of an ETS model with a multiplicative trend (sequence/ets_paths.mojo), 7846, 7847
    elif OP >= OP_ETSP_FIRST and OP <= OP_ETSP_LAST:
        comptime assert OP_ETSP_FIRST > OP_ETSF_LAST, "ETS paths opcode range overlaps the forms'"
        apply_ets_paths[OP](t, a)
    # an ETS fit with a long season (sequence/ets_wide.mojo), 7848
    elif OP == OP_ETS_WIDE:
        comptime assert OP_ETS_WIDE > OP_ETSP_LAST, "the long season's ETS opcode overlaps the paths'"
        op_ets_wide(t, a)
    # the matrix product of a rule's float64 numbers (autograd/wide_ops.mojo), 7849
    elif OP == OP_WIDE_MATMUL:
        comptime assert OP_WIDE_MATMUL > OP_ETS_WIDE, "the float64 matrix product's opcode overlaps another family"
        apply_wide[OP](t, a)
    # Sequential's layer sparsemax (autograd/nn_sparsemax_ops.mojo), 7850..7859, after every other range
    elif OP >= OP_SMX_FIRST and OP <= OP_SMX_LAST:
        comptime assert OP_SMX_FIRST > OP_WIDE_MATMUL, "sparsemax opcode range overlaps another family"
        apply_nn_sparsemax[OP](t, a)
    # Sequential's layer quadratic_program (autograd/nn_quadratic_ops.mojo), 7860..7869, after every other range
    elif OP >= OP_QPL_FIRST and OP <= OP_QPL_LAST:
        comptime assert OP_QPL_FIRST > OP_SMX_LAST, "quadratic_program opcode range overlaps another family"
        apply_nn_quadratic[OP](t, a)
    # Sequential's layer equilibrium (autograd/nn_equilibrium_ops.mojo), 7870..7879, after every other range
    elif OP >= OP_EQL_FIRST and OP <= OP_EQL_LAST:
        comptime assert OP_EQL_FIRST > OP_QPL_LAST, "equilibrium opcode range overlaps another family"
        apply_nn_equilibrium[OP](t, a)
    # lane w1478: the wide operation's second range (autograd/wide_ops.mojo: the sine, the cosine and the hyperbolic
    # tangent of float64 numbers), 7880..7889, after every other range
    elif OP >= OP_WIDE_MORE_FIRST and OP <= OP_WIDE_MORE_LAST:
        comptime assert OP_WIDE_MORE_FIRST > OP_EQL_LAST, "the wide operation's second opcode range overlaps another family"
        apply_wide[OP](t, a)
