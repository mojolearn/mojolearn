# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A user-defined model, trained through the tape from a flat description.

Python assembles the description (an integer program and a float table,
plan AUTOGRAD_API (git history) "Model description"); `parse_model` validates it
once per call and `model_fit` / `model_predict` interpret it. Each batch
records the forward graph on the tape, differentiates the loss and runs one
optimizer step; every number is computed by executor launches (parallel, with
the tape's fixed blocked folds), so the bits are the same on Apple, NVIDIA
and AMD. Host loops run over layers, batches and epochs only.
"""
from std.memory import bitcast, unsafe_memcpy
from sequence.exec_trait import Exec
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from sequence.fit_loop_words import fit_loop_publish
from sequence.lengths import check_recurrent_lengths
from sequence.ops import (
    FP, Args, OP_COPY, OP_FILL, OP_GATHER_ROWS, OP_MLP_PERM, OP_ONE_HOT, OP_PROBA2, OP_SEQ_IOTA,
    OPT_ADAM, OPT_ADAMW, OPT_SGD, dummy_ptr,
)
# lane dist-train (2026-12-07): the PLANNED instance of the fit loop (THE FIT PLAN, autograd/model_fit_plan.mojo):
# logical shards over devices, the fixed shard fold, the periodic checkpoint and the mid-epoch position
from sequence.ops import OP_SCALE
from autograd.ops import OP_AG_ACCUMULATE
from autograd.ops import AXIS_ROWS  # lane w600a: the kept curve's fold along the batches
from autograd.ce_classes_body import nn_mean_over_kept  # lane w600a: the kept curve's quotient (torch's NaN at 0)
from autograd.ce_classes_body import slo_cross_entropy_classes, slo_soft_cross_entropy  # lane w1369: label_smoothing
from autograd.session_loss_options import slo_kl_div_log_target  # lane w1369: log_target=True
from autograd.loss_fold import LossFold
from autograd.model_fit_plan import FitPlan, FitCheckpointHook, fit_checkpoint_call, fit_peer_copy
from core.host_parallel import host_parallelize
from sequence.mlp import mlp_epoch_key, mlp_perm_args
from sequence.adafactor import af_elements
from sequence.adafactor_update import adafactor_partial_words, adafactor_update
from sequence.recurrent import OptConfig, OptState, opt_step
from sequence.gemm_split import gemm_split_shape
from checks.numerics import ftz, identical_div, identical_pow64, identical_sqrt
from autograd.tape import Tape, Tensor
from autograd.ops import RELU, SIGMOID, TANH, SOFTMAX
# lane w1218, THE SEQUENTIAL'S CHAIN (the note above `MODEL_CHAIN`): the chain's launch and its words, from the kernel's
# own file (a leaf this file's units reach already); what a block layer declares is autograd/model_blocks.mojo's
from std.sys.compile import is_defined
from autograd.import_ops import OP_IMP_CHAIN_FWD, CHAIN_KERNEL_STEPS, CHAIN_TAPE, CHAIN_AT_SAME, chain_step_word
from autograd.import_ops import chain_word_set
from autograd.model_blocks import block_chain_word
from autograd.layers import NeuralRules, layer_norm
# TOMBSTONE: MOJOLEARN_AUTOGRAD_GATHER_EPOCH_OFF (per-batch gather, old path) folded here 2026-11-15 by
# lane/expdel2-24-neural (owner expdel2-23-neural, autograd/data.mojo); code recoverable at 988a3742d1.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_GATHER_EPOCH_OFF.expdel2-24-neural.patch
from autograd.data import flush_rows, gather_epoch, gather_epoch_fits
from autograd.epoch_monitor import EpochMonitor
from autograd.model_ops import OP_AGM_INIT_UNIFORM, OP_AGM_ROW_ARGMAX, OP_AGM_THRESHOLD, OP_AGM_SEG_ARGMAX
from autograd.model_ops import OP_AGM_INIT_NORMAL  # lane w640 (S5): nn.Embedding's N(0, 1)
from autograd.model_ops import agm_next_token_launch  # lane p090n-bytelm
from core.cast_in import CAST_KIND_SIGNED, CastIn
from core.fold_x_word import LEAVE_WORDS
from autograd.cast_ops import gather_labels_device, upload_cast, upload_cast_i32, validation_codes
# Description version 2 (lane ag-rankn-python, plan AUTOGRAD_RANKN (git history)
# section 5): per-sample input shapes of any rank and the shape layers.
from autograd.rankn import RN_MAX_RANK, ShapeN
from autograd.rankn_conv import (
    rankn_conv1d, rankn_conv2d, rankn_max_pool1d, rankn_max_pool2d, rankn_avg_pool1d, rankn_avg_pool2d,
)
from autograd.rankn_layout import rankn_concat
from autograd.rankn_api import RankNRules, rn_as_shape, rn_dims, rn_resolve, rn_shape, rn_with_batch
# Lane neural-blocks (2026-11-22): the neural building blocks (codes 32..41) and the version-2 backward rules
from autograd.model_blocks import (
    LAYER_MULTIPLY, LAYER_RECURRENT, LAYER_PROJECTED_LSTM, ModelRules, zero_bias, block_forward, block_init_bounds, block_param_sizes, block_reads,
    block_shape, bn_state, is_block, BLOCK_INIT_S4D, BLOCK_INIT_NORMAL,
)
# lm_head (lane neural-blocks-3-lm): the token cross-entropy's head layer and its fused loss
from autograd.model_blocks import LAYER_LM_HEAD, block_lm_head_loss, _x
from autograd.embedding_ops import embedding_check_words, embedding_first_bad
from autograd.session_ops_extra_ops import OP_SOX_IDS_KEEP
# p090n-blocks (2026-12-01): the fused blocks as layer kinds 95..98 and the tied lm_head: the per-call runtime
# (step entries, block state, tie gradients), made only for a description that has them
from autograd.model_blocks import LAYER_EMBEDDING
from autograd.nn_graph_kinds import ngk_has_graph_layer  # nf-leftovers-2
from autograd.nn_block_kinds import (
    BlockKindRuntime, nbk_runtime_wanted, nbk_runtime_setup, is_nn_block_kind, nbk_init, nbk_check_tie, lm_head_tie,
    nbk_graph_input,  # nf-leftovers-2
    nbk_kernels_place,  # audit-driver
    nbk_check_fit,  # audit-t2misc: a transformer_block with options is refused before the fit's first forward
)
# nn-conv begin
from autograd.nn_conv3d_layers import LAYER_CONV3D  # lane nn-layers-3d: a 3-D segmentation network's output
from autograd.nn_layers3d import LAYER_CONV_TRANSPOSE3D  # lane nn-layers-3d
# nn-conv end
# nn-losses begin
from autograd.losses import REDUCTION_MEAN, REDUCTION_SUM, REDUCTION_BATCHMEAN, ls_per_row, cross_entropy
from autograd.loss_ops import LS_MSE, LS_MAE, LS_HUBER, LS_BCE_LOGITS
from autograd.loss_ops import ls_check_param  # lane p090n-optim
from autograd.nn_losses2 import LS_BCE, LS_HINGE_EMBEDDING, LS_POISSON_LOG, LS_SOFT_MARGIN  # lane p090n-optim
from autograd.nn_losses import LS_SMOOTH_L1, LS_NLL, LS_KL_DIV
# lane p090n-loss2: multi_margin, and the masked cross_entropy / nll of compile(ignore_index=...)
from autograd.nn_losses3_ops import (
    LOSS_CE_IGNORE, LOSS_MULTI_MARGIN, LOSS_NLL_IGNORE, NN_IGNORE_INDEX_DEFAULT, NN_MARGIN_P_DEFAULT,
)
from autograd.nn_losses3 import nn_loss3_model_loss, nn_multi_margin_loss
# nn-losses end
# nn-losses-2 begin
from autograd.nn_log_softmax import is_nn_log_softmax, log_softmax_axis
from autograd.nn_ctc import ctc_loss, ctc_blank_of, ctc_zero_infinity_of, ctc_admit, ctc_pack_targets
from autograd.nn_ctc import ctc_refuse_fit_rows  # lane w1183
from autograd.nn_seg_losses import seg_dice_loss, seg_dice_ce_loss  # nn-unet-2
from core.cast_in import CAST_KIND_FLOAT
# nn-losses-2 end
from autograd.ssm_ops import OP_SSM_S4D_INIT
# nn-attention begin
from autograd.nn_attention import (
    nn_attention_is, nn_attention_source, nn_attention_check_source, nn_attention_forward,
    nn_attention_key_padding_length, NN_MHA_SELF, NN_INIT_NORMAL_BY_SIZE,
)
# nn-attention end
# lane nn-optim (2026-11-23): rmsprop, adagrad, lamb and the schedules multi_step .. reduce_on_plateau
from autograd.nn_optim import (
    NN_OPT_ADAFACTOR, NN_OPT_ADAGRAD, NN_SCHED_MULTI_STEP, NN_SCHED_PLATEAU, NnLamb, NnPlateau, nn_epoch_lr, nn_multi_step_count,
    nn_opt_step, nn_optim_admit, nn_lr_served, nn_sched_per_step, nn_step_lrs, nn_opt_keeps_third,
)
# lane p090n-optim (2026-12-01): nadam .. adadelta, the five schedules after reduce_on_plateau, and compile's training
# words (accumulation_steps, max_grad_norm, clip_grad_value)
from autograd.nn_optim import NN_SCHED_LAST, NnTrainLane, nn_opt2_kind, nn_opt2_step, nn_train_admit
# lane mixed-precision (2026-12-07): compile(autocast=, grad_scaler=): the AMP instance of the fit loop
from autograd.amp import (
    AmpRules, amp_cast, amp_cell_read, amp_word_int, amp_scale_loss, amp_unscale, amp_step, amp_update,
)
from autograd.amp import amp_step_lamb, amp_step2, amp_adafactor_prepare, amp_adafactor_update  # lane mixed-precision2
from autograd.amp_words import AmpConfig, AMP_STATE_WORDS, nn_amp_admit_build, nn_amp_admit_fit
from autograd.amp_words import AMP_PART_SCALER, AMP_PART_TAKEN  # amp-fix: the training state's step-count form
# lane mixed-precision2: the half-precision Linear inside autocast (16-bit operands on the matrix unit)
from autograd.amp_half import (
    AmpHalfPlan, amp_half_open, amp_half_close, amp_half_refresh, amp_half_takes, amp_half_fuses, amp_half_linear,
    AMP_HALF_KERNELS, amp_half_kind_here, amp_half_open_kept, amp_half_plan_key,
)
# amp-fix: the AMP part of a device training session (the fifth session word), grad_scaler with param_groups
from autograd.amp_half import AmpSessionRef, amp_session_cell
from autograd.amp import amp_cell_open_groups, amp_cell_fill, amp_cell_words, amp_step_groups
from autograd.amp_ops import AMP_CELL_TAKEN
from autograd.nn_optim import NN_OPT_LAMB
from autograd.amp_ops import (
    AMP_OFF, AMP_CELL_SCALE, AMP_CELL_TRACKER, AMP_CELL_PW1, AMP_CELL_PW2, AMP_CELL_WORDS,
    AMP_CELL_MU,
)
# lane stream-fits (2026-11-25): Sequential.fit(source=), the streamed instance of the fit loop
from std.math import nan
from autograd.batch_source import (
    BatchSource, BS_FIELD_STEPS, BS_FIELD_LENGTHS, BS_FIELD_TARGETS, BATCH_SOURCE_STAGE_WORDS, ProgramTrainingSource,
    SOURCE_PART_WORDS, batch_source_upload, batch_source_fit_saved, batch_source_check_classes, source_part_store,
    batch_source_class_scan,
)
# nn-blocks-pgseq begin: Sequential.compile's parameter groups (one step a run of one group's tensors)
from autograd.nn_pgseq import (
    PgSeqLamb, PgSeqState, PgSeqTable, pgseq_admit_fit, pgseq_fill_accumulators, pgseq_step,
)
# nn-blocks-pgseq end
# fp16-infer-1 begin: the layer codes the fp16 autocast plan (_HalfForwardTopology) classifies, and its rounding op
from autograd.model_ops import OP_AGM_ROUND_HALF
from autograd.model_blocks import (
    LAYER_SILU, LAYER_GELU, LAYER_SOFTPLUS, LAYER_NARROW, LAYER_BATCH_NORM, LAYER_GROUP_NORM, LAYER_INSTANCE_NORM,
    LAYER_LOG_SOFTMAX,
)
from autograd.nn_activations import (
    LAYER_IDENTITY, LAYER_LEAKY_RELU, LAYER_ELU, LAYER_PRELU, LAYER_MISH, LAYER_HARDSWISH, LAYER_HARDSIGMOID,
)
from autograd.nn_conv_blocks import (
    LAYER_CONV_TRANSPOSE1D, LAYER_CONV_TRANSPOSE2D, LAYER_ADAPTIVE_AVGPOOL2D, LAYER_ADAPTIVE_MAXPOOL2D,
    LAYER_ADAPTIVE_MAXPOOL1D, LAYER_GLOBAL_MAXPOOL, LAYER_CONSTANT_PAD, LAYER_REFLECTION_PAD, LAYER_REPLICATION_PAD,
    LAYER_UPSAMPLE, LAYER_PIXEL_SHUFFLE,
)
from autograd.nn_conv import nn_adaptive_avg_pool1d  # lane w716a: PyTorch's windows of any output length
from autograd.nn_conv3d_layers import LAYER_CONV3D, LAYER_MAXPOOL3D, LAYER_AVGPOOL3D, LAYER_ADAPTIVE_AVGPOOL3D
from autograd.nn_layers3d import LAYER_UPSAMPLE3D
from autograd.model_blocks import LAYER_FLIP  # fp16-infer-2: Flip copies words (exact on half values)
# fp16-infer-1 end

# Tape.dropout is part of the native tape. Its mask is keyed by seed,
# optimizer step and layer, including across checkpoint/resume.
comptime HAS_DROPOUT = True
# TOMBSTONE: MOJOLEARN_AUTOGRAD_HAS_INFERENCE (tape.no_grad around predict, opt-in arm, no A/B recorded) deleted
# 2026-11-15 by lane/expdel2-24-neural; code recoverable at fd8abcf837.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_HAS_INFERENCE.patch

# LAUNCHES (lane ag-pass1-launches, read from the code; tape.mojo's
# _linear_to and softmax_cross_entropy have the per-node detail).
# Default: a Linear layer and the activation layer right after it are one
# tape.linear node, and cross_entropy against class codes is one
# tape.softmax_cross_entropy node.
#   Linear(+bias)+activation, per layer: forward 1 (gemm_epi; + the row
#     softmax for Softmax), backward 3 (dW, db, dX with the activation
#     derivative of the layer below in its epilogue; 2 when the input needs
#     no gradient); was forward 3, backward 7 (activation VJP 1, add VJP
#     1, bias VJP 3, 2 GEMMs; 6 for the first layer), and the unfused
#     composition is now 6 (the bias fold reads the upstream directly).
#   cross_entropy on codes: forward 3, backward 1; was the dense one-hot
#     composition, forward 7, backward 5 (and a one-hot target of N x out
#     floats where the codes take N).
#   Seed: one fill straight into the loss's gradient (was fill + copy).
# Bits: the fused path is a bit version of its own (its GEMM epilogue and
# column-sum bias gradient sum in a different order than the composed ops);
# TOMBSTONE: MOJOLEARN_AUTOGRAD_MODEL_UNFUSED (the composed nodes, opt-in check arm, no A/B recorded) deleted
# 2026-11-15 by lane/expdel2-24-neural; code recoverable at 5cc4c35385.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MODEL_UNFUSED.patch
# (Sweep 2026-11-15: the MODEL_UNFUSED = False constant removed; nothing read it.)

# ---------------------------------------------------------------- whole-set predict (lane seq-predict-tiled, 2026-10-28)
#: Whole-set predict (REPORT idea 7; the default since 2026-11-24, see PROMOTED below): model_predict
#: runs the rows in one chunk (one launch chain: one fused GEMM per Linear, the activations, the output
#: transform) instead of the caller's 4096-row chunks (sequential_execution.mojo passes 4096), as long as
#: the inference scratch fits PREDICT_WHOLE_SET_BYTES. At 4096 rows a 64 x 64 micro-tiled GEMM is 64
#: blocks a 64-wide output, under one block per multiprocessor on a 142-SM / 304-CU part, and every
#: chunk repeats the launches; one chunk fills the device and launches each op once.
#: SAME BITS (identical, every column): every row's values come from per-row chains. The GEMM routes
#: (cell, 16 x 16 tile, 64 x 64 micro-tile, thin tiles, coop) all fold acc = fma3(A(m, k), B(k, n), acc),
#: k ascending from +0.0 (sequence/gemm_tiled.mojo), so the row count only picks the schedule; the one
#: shape-keyed fold is the split-K order (sequence/gemm_split.mojo gemm_split_shape, a function of M as
#: well), so predict_chunk_rows keeps the caller's chunk unless every Linear takes the same split
#: decision at the old full chunk, the old last chunk, the new chunk and the new last chunk. The
#: activations, LayerNorm forward (one row a thread or a coop cell, the same chain), residual adds and
#: the transforms are per row or per element. Version-2 descriptions (conv2d, pools: row counts become
#: B H W inside) keep the caller's chunk.
#: The budget is cost/hardware reasoning, never a shape: 1 GiB of float32 scratch is a third of the
#: sequence pool's cap (SEQ_POOL_BYTES 3 GiB, so a predict never evicts the pooled fit buffers), a small
#: share of every supported GPU's memory, and keeps every buffer under 2^28 floats so the kernels' Int32
#: element offsets cannot overflow.
# TOMBSTONE: MOJOLEARN_IDN_SEQ_TILED_PREDICT (whole-set predict chunk, opt-in arm, A/B never run) deleted 2026-11-15
# by lane/expdel2-24-neural with PREDICT_WHOLE_SET_BYTES and _predict_split_same; code recoverable at d19ca4f0c2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_TILED_PREDICT.patch
# RESTORED 2026-11-15 by lane/restore-run-arms-neural: RUN #4 of plan DELETED_ARMS_WORTH_RUNNING_2026-11-15 (git history)
# (sequential-predict, NVIDIA L40S A/B owed). The MOJOLEARN_IDN_ALL_OFF term is not restored (that define stays deleted).
# PROMOTED 2026-11-24 (lane ab2-nseq of ab-outcome-2): A/B nvc-ab-20261124T095727Z-92fd9f (NVIDIA L40S, wheel
# 4519097d380a, job nvc1-0002, base and arm back to back, one scored run per arm, the small-row median of 20 calls):
# neural/sequential-predict full 2.23 -> 1.87 ms (0.84, 1 cell); quality equal (accuracy 0.89892, auc 0.96895,
# log_loss 0.22510 both arms), output hash 8624513c57beb4fe and receipt 20ccc12ce430f7d3 on both arms. AMD not
# measured (NVIDIA-only campaign, AGENTS.md part 8). No bits change on any column: the chunk grows only when
# every Linear's split-K decision (gemm_split_shape, the one rule HostExec and DeviceExec share) is the same at
# the old and new chunk and tails, so every row's words are the caller-chunk words on the host and every vendor.
# The on-define is refused (core/experiment_guards_neural.mojo).
# OLD PATH SWITCH DELETED 2026-11-24 (lane ab-outcome-4): A/B nvc-ab-20261124T215509Z-b82da4 (NVIDIA L40S, wheel
# 71db45de5d, job nvc1-0007, one scored run per arm, the small-row median of 20 calls): `-D
# MOJOLEARN_IDN_SEQ_TILED_PREDICT_OFF` (the caller's chunk always) was slower: neural/sequential-predict full
# 2.29 -> 2.65 ms (1.16, 1 cell). The whole-set chunk is the only rule; the caller's chunk stays only where
# `predict_chunk_rows` finds a Linear's split-K decision could move (or the scratch does not fit). AMD not measured.
# TOMBSTONE: MOJOLEARN_IDN_SEQ_TILED_PREDICT_OFF (old path slower: NV L40S sequential-predict 2.29 -> 2.65 ms, 1.16) deleted 2026-11-24 by lane/ab-outcome-4; code recoverable at 652b59771f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_SEQ_TILED_PREDICT_OFF.ab-outcome-4.patch
comptime PREDICT_WHOLE_SET_BYTES = 1 << 30

# Lane w1218 (2026-12-31), THE SEQUENTIAL'S CHAIN (the optimizer's track B, its last item; the definition:
# ~/mojolearn-evidence/w1176/next/sequential_chain.md). A Linear takes the activation layer after it into its own
# launch (`_absorbed_activation`). Two or more elementwise layers in a row that no Linear takes (an activation after an
# activation, after a normalization, after a pool) ran one launch a layer. With this experiment a predict's forward
# runs each such GROUP as ONE launch of the chain of elementwise steps (autograd/import_ops.mojo THE CHAIN,
# OP_IMP_CHAIN_FWD: the kernel a captured Program's chain runs).
# WHICH LAYERS: a layer that DECLARES its step word: ReLU, Sigmoid and Tanh (this file's forward: `Tape.relu`,
# `Tape.sigmoid`, `Tape.tanh`, each one OP_AG_UNARY_FWD launch of the tape kind RELU, SIGMOID, TANH: the chain's
# CHAIN_TAPE step of that kind), and the block layers autograd/model_blocks.mojo `block_chain_word` names (silu, gelu,
# softplus: one OP_IMP_UNARY_FWD launch each). A group: 2 to CHAIN_KERNEL_STEPS such layers, consecutive, the first not
# taken by the Linear before it, and no layer but the last read by a later layer (`_output_read_later`: a residual, a
# branch, a concatenation, a block that reads an earlier output); a longer run is cut and the rest starts the next.
# WHY THE WORDS ARE EQUAL (an `identical` build takes the define): the chain's word at an element is step S-1( ..
# step 0(x) .. ) with each step's word flushed as the unfused launch's store and the next one's load flush it
# (import_ops.mojo `chain_word`), and each step's function is the one the layer's own launch calls with the same kind
# (`chain_value`: `_unary` for a tape kind, `imp_unary_value` for an import kind; none of these kinds reads a float).
# The proof per kind is lane w1176's (~/mojolearn-evidence/w1176/fusion.md section 2); the contraction residue is the
# chain's (autograd/program_optimize.mojo, beside MOJOLEARN_GRAPH_CHAIN_FUSION).
# WHERE: inference alone (`train` False), the float32 topology alone (the fp16 autocast plan rounds between layers).
# TRAINING keeps one launch a layer: a group on a gradient's way needs the chain's recorded backward on this file's
# tape and rule set (autograd/chain_rule.mojo), which is the next piece: the plan row says so.
# LANE w1251's JUDGMENT (Fable, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"): OFF, AND NOT FOR THE
# DOUBT IT WAS LEFT OFF FOR. Lanes w1223 and w1233 left it off for the chain's kernels on Apple's shader compiler; that
# is those kernels' own switch now (autograd/chain_rule.mojo CHAIN_KERNEL: every target but an Apple GPU build's holds
# them by default), and the words are proved the layers' (above). WHAT KEEPS IT OFF IS CARE: with it, EVERY Sequential
# forward tests every layer for a group's start (`topology.chain_at(i) > 0`, a read and a compare a layer a step, in
# both forward bodies) and every topology walks its layers for groups, and almost no model holds a group: an
# activation behind a Linear is that Linear's own (its launch's epilogue), so a group needs two activation layers in a
# row that no Linear took. A use that every existing caller pays for and few gain from is not turned on by reading
# (Care: "new work is paid only by the callers who ask for the new feature"). THE RUN THAT WOULD CHANGE IT
# (~/mojolearn-evidence/w1251/needs.txt): a small Sequential row timed with the define against without on the L40S: no
# change above noise, and it is the default.
# -D MOJOLEARN_MODEL_CHAIN_FUSION=1 turns it on in a build that holds the chain's kernels (the chain's own define is no
# longer needed: the kernels are held by default; in a build without them the word is refused at compile time,
# `model_predict`). Without the define no statement of it is compiled: the forward's test is a compile-time False,
# and the topology's two lists stay empty (no allocation).
# AUDIT w1251a's JUDGMENT (Fable, 2026-12-31, the second judge; AGENTS.md "Fable judges the optimizer's switches"): ON BY
# DEFAULT where the build holds the chain's kernels; -D MOJOLEARN_MODEL_CHAIN_FUSION_OFF=1 ends it; no A/B owed.
# Lane w1251's one objection above was a cost, and the cost was the FORM, not the use: the groups are now looked for
# ONCE, where the call's topology is made (`_ModelForwardTopology.__init__`: one walk of the layers' kinds that
# allocates nothing and reads no record unless two elementwise layers that no Linear took stand in a row), and a
# forward of a model without a group tests ONE local Bool a layer (`groups`, read once a forward from the topology)
# and reads no list: the form the tape's backward has for its planned nodes (autograd/tape.mojo `lazy_walk`). A model
# with a group runs one launch for its 2 to 6 layers. THE WORDS ARE THE LAYERS': each step's word is the layer's own
# launch's family and kind, read against the forward's arms (`tape.relu` / `.sigmoid` / `.tanh`: OP_AG_UNARY_FWD of
# that kind; silu, gelu, softplus: `imp_unary` of that kind, no float), and the chain flushes between steps as a store
# and a load do (autograd/import_ops.mojo THE CHAIN). An Apple GPU build holds no chain kernel and runs the layers, the
# same words: the columns agree. The old opt-in word, -D MOJOLEARN_MODEL_CHAIN_FUSION=1, is accepted where the kernels
# are held and changes nothing.
from autograd.chain_rule import CHAIN_KERNEL
comptime MODEL_CHAIN = CHAIN_KERNEL and not is_defined["MOJOLEARN_MODEL_CHAIN_FUSION_OFF"]()
# Lane w1223 (2026-12-31), THE GROUP IN TRAINING, AND THE ONE STEP RECORD.
# TRAINING. A group a gradient flows through (the layers behind a trained Linear, in a fit, a train_step, a
# gradient of the input) is ONE forward launch RECORDED on this file's tape as the chain's node (CHAIN_TAG, the node a
# captured Program's chain records: autograd/chain_api.mojo `_chain_answer`), over its one operand, the value that
# enters the group; its backward is one launch (autograd/chain_rule.mojo `chain_backward`: OP_CHN_VJP into that
# operand), reached through the rule set a version-2 description's backward is handed: ModelRules answers every tag
# it does not own with ImportRules, which holds the chain's rule (autograd/import_rules.mojo; 212 is no tag of
# ModelRules' own families: read against each `owns`). WHY THE GRADIENT IS THE LAYERS': the chain's backward walks the
# steps last to first, g <- F(vjp_s(g, the forward's own words)), each step's VJP function the one the layer's own
# backward launch calls, on the words it loads (~/mojolearn-evidence/w1199/proofs.md section 1: the rows of a tape map
# and of an import map); the group has ONE operand, read once by its first step, so its term stands in that value's
# sum where the first layer's stood (section 4: the group's node is made where its layers were, before every later
# reader of that value). The forward's words are the layers' (the note above).
# WHERE NOT: a version-1 description's backward is handed NeuralRules, which has no rule for the node: there a group
# on a gradient's way stays one launch a layer (a group off every gradient's way is one launch in both versions,
# in training too: an elementwise layer does the same thing in a fit and in a predict). The fp16 plans as before.
# THE ONE STEP RECORD. Which layers may be a group is read from a `StepRecord` of the model's layers
# (`_model_step_record`: autograd/program_step_record.mojo, the record every pass of a Program's step reads), not from
# a scan of this file's own: "read by the next layer alone" is the record's `last`, as the chain pass of a Program
# reads its record. The switch: the chain's backward's own (autograd/chain_rule.mojo CHAIN_BACKWARD).
from autograd.chain_rule import CHAIN_BACKWARD, CHAIN_TAG
from autograd.program_step_record import StepRecord
comptime MODEL_CHAIN_TRAIN = MODEL_CHAIN and CHAIN_BACKWARD
#: the kind the forward's arms never take: the layers of a group but the one the group's launch stands for
comptime _LAYER_IN_CHAIN = -1

# ---------------------------------------------------------------- description
comptime SPEC_VERSION = 1
comptime SPEC_HEADER = 3     # version, input features, layer count
comptime SPEC_RECORD = 4     # ints per layer: code, arg0, arg1, reserved

comptime LAYER_LINEAR = 1        # arg0 output units, arg1 bias (0/1)
comptime LAYER_RELU = 2
comptime LAYER_SIGMOID = 3
comptime LAYER_TANH = 4
comptime LAYER_SOFTMAX = 5
comptime LAYER_LAYER_NORM = 6    # float: epsilon
comptime LAYER_DROPOUT = 7       # float: drop probability
comptime LAYER_RESIDUAL = 8      # arg0: -1 the model input, else an earlier layer's index
# Version 2 only (shape layers; per-sample shapes exclude the batch axis):
comptime LAYER_RESHAPE = 9       # args: the new per-sample dims (one may be -1), 0 pads
comptime LAYER_PERMUTE = 10      # args: a permutation of the per-sample axes, -1 pads
comptime LAYER_FLATTEN = 11      # the per-sample shape becomes one axis
comptime LAYER_CONV2D = 12       # (out_channels, kernel, stride, padding, bias 0/1, groups; 0 = 1); input (C, H, W)
comptime LAYER_MAXPOOL2D = 13    # (kernel, stride); input (C, H, W)
comptime LAYER_AVGPOOL2D = 14    # (kernel, stride); input (C, H, W)
# The 1-D sequence blocks (lane seq-blocks, 2026-11-22): input (C, L).
comptime LAYER_CONV1D = 15       # (out_channels, kernel, stride, padding, bias 0/1, groups; 0 = 1)
comptime LAYER_MAXPOOL1D = 16    # (kernel, stride, padding)
comptime LAYER_AVGPOOL1D = 17    # (kernel, stride, padding)
comptime LAYER_ADAPTIVE_AVGPOOL1D = 18  # (output_size): (C, L) -> (C, output_size), any output_size >= 1
# Branches (the containers' flat form): a layer reads an earlier output, not only the previous one.
comptime LAYER_BRANCH = 19       # (source): the output is source's output (-1 the model input)
comptime LAYER_CONCAT = 20       # (sources..., -2 pads): earlier outputs joined on the sample's first axis
comptime CONCAT_UNUSED = -2

# Version 2: [2, ndim, d0 .. d7 (unused 1), layer count, then per layer
# (code, arg0 .. arg5, 0)]; one float per layer as in version 1.
comptime SPEC2_VERSION = 2
comptime SPEC2_HEADER = 2 + RN_MAX_RANK + 1
comptime SPEC2_RECORD = 8
comptime SPEC2_ARGS = 6
# decisions-fix-1 (2026-11-28): the final record's last word (the description's last word, 0 otherwise) is
# SPEC2_SEG_OUTPUT when the Sequential admits a model ending in a convolution, its (C, *spatial) logits the output:
# compiled with dice or dice_ce, or a UNet builder's model not compiled yet (bindings/sequential_description_pack.mojo
# sequential_native_description writes it). parse_model_v2 reads it only where it refused such a model before.
comptime SPEC2_SEG_OUTPUT = 1

comptime LOSS_MSE = 0
comptime LOSS_CROSS_ENTROPY = 1
comptime LOSS_BCE_WITH_LOGITS = 2
comptime LOSS_HUBER = 3
# lm_head (lane neural-blocks-3-lm): the mean next-token cross-entropy of a model ending in lm_head(vocab);
# y is the (N, tokens) int32 token ids (target code 0: the ids are the classes, no labels sort); the fit
# stops before the head and runs the fused head and loss (autograd/lm_head_v2_graph.mojo), no logits
comptime LOSS_TOKEN_CROSS_ENTROPY = 4
# nn-losses begin: elementwise losses of autograd/nn_losses.mojo and autograd/loss_ops.mojo, one
# Tape.loss_reduced node each. The loss word of the fit's integer words is code + 256 * reduction
# (REDUCTION_MEAN 0, REDUCTION_SUM 1, REDUCTION_BATCHMEAN 2); FitConfig decodes it once per fit.
comptime LOSS_L1 = 5             # torch.nn.L1Loss
comptime LOSS_SMOOTH_L1 = 6      # torch.nn.SmoothL1Loss(beta): the loss scalar is beta
comptime LOSS_NLL = 7            # torch.nn.NLLLoss on log-probabilities, class-code targets (one-hot on the executor)
comptime LOSS_KL_DIV = 8         # torch.nn.KLDivLoss on log-probabilities, dense targets
#: LOSS_KL_DIV's scalar word when the target holds log-probabilities too, log_target=True (lane w1369; 1 otherwise).
#: LOSS_CROSS_ENTROPY's is 1, or -label_smoothing
comptime KL_LOG_TARGET = Float32(2)
comptime LOSS_WORD_REDUCTION = 256
# nn-losses end
# nn-losses-2 begin: torch.nn.CTCLoss on (T, C) log-probabilities per sample (autograd/nn_ctc.mojo); the loss scalar
# word is the blank index, or -1 - blank with zero_infinity (nn_ctc.ctc_blank_word); targets (N, S) labels plus the
# fit's target lengths, packed once per fit into (N, 2 + S) rows [input length, target length, labels]
comptime LOSS_CTC = 9
# nn-losses-2 end
# nn-unet-2 begin: the segmentation losses of autograd/nn_seg_losses.mojo (MONAI's DiceLoss and DiceCELoss) on the
# (C, *spatial) logits of a model ending in a convolution (model_seg_output), dense mask targets of the output's
# shape (TARGET_DENSE). Codes above LOSS_CTC: check_fit admits them inside its range test, and the batch loss
# reaches them at the end of model_loss's code chain, so no older loss makes a new compare per batch.
comptime LOSS_DICE = 10
comptime LOSS_DICE_CE = 11
# nn-unet-2 end
# lane p090n-optim begin: torch.nn.BCELoss, PoissonNLLLoss, SoftMarginLoss, MultiLabelSoftMarginLoss and
# HingeEmbeddingLoss, elementwise kinds of autograd/nn_losses2.mojo on dense targets of the output's shape. They are
# reached at the end of model_loss's code chain, past dice and dice_ce. The loss scalar word: PoissonNLLLoss's
# variant (0: log_input, 1: not, 2: log_input and full, 3: full), HingeEmbeddingLoss's margin, 1 for the others.
comptime LOSS_BCE = 12
comptime LOSS_POISSON_NLL = 13
comptime LOSS_SOFT_MARGIN = 14
comptime LOSS_MULTILABEL_SOFT_MARGIN = 15
comptime LOSS_HINGE_EMBEDDING = 16
comptime LOSS_LAST = LOSS_HINGE_EMBEDDING
# lane p090n-optim end
# lane p090n-loss2: torch.nn.MultiMarginLoss is LOSS_MULTI_MARGIN (17, autograd/nn_losses3.mojo), past LOSS_LAST (the
# last ELEMENTWISE code); check_fit and model_loss reach it inside their out-of-range branches, so no older loss makes
# a new compare. The masked cross_entropy / nll (LOSS_CE_IGNORE, LOSS_NLL_IGNORE) are internal codes a fit sets
# once, after check_fit, when its labels held compile's ignore_index.

comptime TARGET_DENSE = 0        # Y is (N, out) float32
comptime TARGET_CODES = 1        # Y is N int32 class codes; one-hot built on the executor
comptime TARGET_CODE_VALUES = 2  # Y is N int32 codes; the (N, 1) target is the codes as floats

comptime SCHED_CONSTANT = 0
comptime SCHED_STEP = 1          # lr * gamma^(epoch // step)
comptime SCHED_EXPONENTIAL = 2   # lr * gamma^epoch

comptime OUT_RAW = 0
comptime OUT_SOFTMAX = 1
comptime OUT_SIGMOID = 2
comptime OUT_PROBA2 = 3          # one output: sigmoid p, written as the (N, 2) [1 - p, p]
comptime OUT_ARGMAX = 4          # the row argmax of the raw outputs, N float32 class codes
comptime OUT_THRESHOLD = 5       # one output: sigmoid p > 0.5, N float32 class codes (0/1)
# lane small-fixes-1 (2026-11-28): a model ending in a convolution over (C, *spatial) samples: the channel of the
# largest logit at each of the S pixels, N * S int32 labels (medimage.predict_labels)
comptime OUT_SEG_ARGMAX = 6
# lane p090n-bytelm (2026-12-01): a model ending in lm_head over (length, features) samples: the greedy next token of
# each row, the vocabulary id of the largest logit at the row's last position (or at its given length), N int32 ids
# (Sequential.next_tokens)
comptime OUT_NEXT_TOKEN = 7
# lane fp16-infer-1 (2026-11-29): added to any transform above, the same transform under fp16 autocast
# (Sequential.predict(X, dtype="float16") and its siblings, lane fp16-infer-2); model_predict tests it on its refusal
# path only
comptime OUT_AUTOCAST_F16 = 256

# Row indices travel as float32 words (the shuffle and the gather), exact
# below 2^24; the parameter counter of the initialisation is an Int32 slot.
comptime MODEL_MAX_ROWS = 16777216
comptime MODEL_MAX_PARAMS = 2147483647


struct ModelSpec(Copyable, Movable):
    """A parsed model description: per layer its code, integer arguments,
    float argument, input and output widths and parameter offset (-1 when it
    has none). Parameters are one flat float32 vector: a Linear layer's
    weight (in, out) row-major, then its bias (out); a LayerNorm's weight
    (width), then its bias (width); layers in order."""
    var n_inputs: Int
    var kinds: List[Int]
    var arg0: List[Int]
    var arg1: List[Int]
    var farg: List[Float32]
    var in_width: List[Int]
    var out_width: List[Int]
    var param_off: List[Int]
    var n_params: Int
    #: 1 or 2 (SPEC2_VERSION: the per-sample shapes below are set)
    var version: Int
    #: version 2: the per-sample input shape, each layer's per-sample input
    #: and output shapes, and SPEC2_ARGS integer arguments per layer
    var sample: ShapeN
    var in_shape: List[ShapeN]
    var out_shape: List[ShapeN]
    var xargs: List[Int]
    #: how many layers may draw random numbers (Dropout, whatever its p, and the attention layers): the streams one
    #: training step takes, counted once, at the parse. THE STREAM of such a layer at step s is s times this count plus
    #: the layer's ORDER among them, never its place among all the layers (lane w1131; lane w1133's rule for a captured
    #: program, autograd/program_replay_metadata.mojo): a layer that draws nothing, added, removed or fused, moves no mask
    var draws: Int

    def __init__(out self):
        self.draws = 0
        self.n_inputs = 0
        self.kinds = List[Int]()
        self.arg0 = List[Int]()
        self.arg1 = List[Int]()
        self.farg = List[Float32]()
        self.in_width = List[Int]()
        self.out_width = List[Int]()
        self.param_off = List[Int]()
        self.n_params = 0
        self.version = SPEC_VERSION
        self.sample = ShapeN.matrix(1, 1)
        self.in_shape = List[ShapeN]()
        self.out_shape = List[ShapeN]()
        self.xargs = List[Int]()

    def n_layers(self) -> Int:
        return len(self.kinds)

    def out_features(self) -> Int:
        return self.out_width[len(self.out_width) - 1]

    def has_dropout(self) -> Bool:
        for i in range(len(self.kinds)):  # driver-loop: over layers
            if self.kinds[i] == LAYER_DROPOUT and self.farg[i] > Float32(0):
                return True
        return False

    def draw_order(self, i: Int) -> Int:
        """How many layers before layer `i` may draw random numbers: layer i's order among them (`draws`; i the layer
        count: their number). Asked when a description is parsed or a plan is made, never in a step."""
        var count = 0
        for j in range(i):  # driver-loop: over layers (description metadata)
            if self.kinds[j] == LAYER_DROPOUT or nn_attention_is(self.kinds[j]):
                count += 1
        return count


def _layer_name(i: Int) -> String:
    return "model: layer " + String(i)


#: the refusal of a description none of whose layers holds a parameter (both description versions), wherever parameters
#: are trained, saved or loaded; Sequential.configure says it too (sequence/sequential_member.mojo)
comptime MODEL_NO_PARAMETERS = (
    "model: add at least one Linear layer, or another layer with trained parameters: this model holds none, so there "
    + "is nothing to fit (forward(X) answers its output)"
)


def parse_model(prog: List[Int], ptab: List[Float32], bare: Bool = False) raises -> ModelSpec:
    """Validate a description and compute its widths and parameter offsets. `bare` (lane w716a): the caller only runs
    the model forward, so one without any parameter is admitted (n_params 0), as torch's nn.Sequential(nn.ReLU())
    runs; every other caller refuses it (MODEL_NO_PARAMETERS).

    prog = [version, input features, layer count, then per layer
    (code, arg0, arg1, 0)]; ptab = one float per layer (LayerNorm epsilon,
    Dropout probability, 0 otherwise). Raises with a message naming the
    first offending layer.
    """
    var s = ModelSpec()
    if len(prog) < SPEC_HEADER:
        raise Error("model: the description is empty")
    if prog[0] == SPEC2_VERSION:
        return parse_model_v2(prog, ptab, bare)
    if prog[0] != SPEC_VERSION:
        raise Error("model: unknown description version " + String(prog[0]))
    var d = prog[1]
    var n = prog[2]
    if d < 1:
        raise Error("model: the input needs at least one feature")
    if n < 1:
        raise Error("model: add at least one layer")
    if len(prog) != SPEC_HEADER + SPEC_RECORD * n:
        raise Error("model: the description holds " + String(len(prog)) + " integers, "
                    + String(SPEC_HEADER + SPEC_RECORD * n) + " expected for " + String(n) + " layers")
    if len(ptab) != n:
        raise Error("model: the float table holds " + String(len(ptab)) + " values, one per layer ("
                    + String(n) + ") expected")
    s.n_inputs = d
    var width = d
    var off = 0
    for i in range(n):  # driver-loop: over layers
        var base = SPEC_HEADER + SPEC_RECORD * i
        var k = prog[base]
        var a0 = prog[base + 1]
        var a1 = prog[base + 2]
        var f = ptab[i]
        var p_off = -1
        s.in_width.append(width)
        if k == LAYER_LINEAR:
            if a0 < 1 or a0 >= MODEL_MAX_ROWS:
                raise Error(_layer_name(i) + " (Linear): output units must be between 1 and 2^24 - 1")
            if a1 != 0 and a1 != 1:
                raise Error(_layer_name(i) + " (Linear): bias must be 0 or 1")
            p_off = off
            off += width * a0 + (a0 if a1 == 1 else 0)
            width = a0
        elif k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH or k == LAYER_SOFTMAX:
            pass
        elif k == LAYER_LAYER_NORM:
            if not (f > Float32(0)):
                raise Error(_layer_name(i) + " (LayerNorm): epsilon must be positive")
            p_off = off
            off += 2 * width
        elif k == LAYER_DROPOUT:
            if not (f >= Float32(0) and f < Float32(1)):
                raise Error(_layer_name(i) + " (Dropout): the drop probability must be in [0, 1)")
        elif k == LAYER_RESIDUAL:
            if a0 < -1 or a0 >= i:
                raise Error(_layer_name(i) + " (Residual): the source must be -1 (the model input) "
                            + "or the index of an earlier layer")
            var w_from = d if a0 == -1 else s.out_width[a0]
            if w_from != width:
                raise Error(_layer_name(i) + " (Residual): adds a width-" + String(w_from)
                            + " tensor to a width-" + String(width) + " tensor")
        else:
            raise Error(_layer_name(i) + ": unknown layer code " + String(k))
        if off > MODEL_MAX_PARAMS:
            raise Error("model: more than 2^31 - 1 parameters")
        s.kinds.append(k)
        s.arg0.append(a0)
        s.arg1.append(a1)
        s.farg.append(f)
        s.out_width.append(width)
        s.param_off.append(p_off)
    # a model is admitted when some layer of it holds parameters (as torch's nn.Sequential(nn.LayerNorm(d)) trains):
    # the refusal is for a model of activations alone (lane w716: the parameter count says it; a flag set by the
    # layer kinds someone had listed refused every other kind that holds parameters)
    if off == 0 and not bare:
        raise Error(MODEL_NO_PARAMETERS)
    s.n_params = off
    s.draws = s.draw_order(n)
    return s^


def _arg(prog: List[Int], base: Int, k: Int) -> Int:
    return prog[base + 1 + k]


def ln_bare(spec: ModelSpec, i: Int) -> Bool:
    """Whether layer norm record i holds no bias (lane w1369: a transformer layer with bias=False)."""
    return spec.version == SPEC2_VERSION and spec.arg0[i] == 1


# lane w640 (S3, PyTorch's dilation on Sequential.conv1d / conv2d): the sixth argument of a conv1d / conv2d record
# is groups | (dilation - 1) << CONV_DILATION_SHIFT (the transposed 3-D convolution's own packing,
# autograd/sequential_admit.mojo, puts groups above dilation); a record written before dilation (dilation 1) has
# nothing above the groups, so its words, and the model's bits, are unchanged. Read once per layer at parse and at
# each layer's launch (never per element).
comptime CONV_DILATION_SHIFT = 21
comptime CONV_GROUPS_MASK = (1 << CONV_DILATION_SHIFT) - 1


def conv_word_groups(word: Int) -> Int:
    """The channel groups of a conv1d / conv2d record's sixth argument (0, the encoding before groups, read as 1)."""
    return max(1, word & CONV_GROUPS_MASK)


def conv_word_dilation(word: Int) -> Int:
    """The tap spacing of a conv1d / conv2d record's sixth argument (1 when nothing is above the groups)."""
    return 1 + (word >> CONV_DILATION_SHIFT)


def conv_groups(spec: ModelSpec, i: Int) -> Int:
    """Layer i's (a Conv2d) channel groups: its sixth argument, 0 (the
    encoding before groups) read as 1."""
    return conv_word_groups(spec.xargs[SPEC2_ARGS * i + 5])


def conv_dilation(spec: ModelSpec, i: Int) -> Int:
    """Layer i's (a Conv1d / Conv2d) spacing between kernel taps (PyTorch's dilation)."""
    return conv_word_dilation(spec.xargs[SPEC2_ARGS * i + 5])


def conv_in_per_group(spec: ModelSpec, i: Int) -> Int:
    """Layer i's (a Conv2d) input channels per group: the weight's
    second dimension."""
    return spec.in_shape[i].d[0] // conv_groups(spec, i)


def parse_model_v2(prog: List[Int], ptab: List[Float32], bare: Bool = False) raises -> ModelSpec:
    """Validate a version-2 description (SPEC2_*): the per-sample input
    shape, then the layers with their per-sample shapes, widths (the last
    axis) and parameter offsets. A Linear layer acts on the last axis; the
    model's output must be one vector per sample. `bare` as `parse_model`'s."""
    var s = ModelSpec()
    s.version = SPEC2_VERSION
    if len(prog) < SPEC2_HEADER:
        raise Error("model: the description is empty")
    var nd = prog[1]
    if nd < 1 or nd > RN_MAX_RANK - 1:
        raise Error("model: the input shape takes 1 to " + String(RN_MAX_RANK - 1) + " dimensions")
    var idims = List[Int](capacity=nd)
    for k in range(nd):  # small-loop(nd: the input rank, at most 7): description parsing, no data
        idims.append(prog[2 + k])
    var cur = rn_shape(idims, "model: input shape")
    var n = prog[SPEC2_HEADER - 1]
    if n < 1:
        raise Error("model: add at least one layer")
    if len(prog) != SPEC2_HEADER + SPEC2_RECORD * n:
        raise Error("model: the description holds " + String(len(prog)) + " integers, "
                    + String(SPEC2_HEADER + SPEC2_RECORD * n) + " expected for " + String(n) + " layers")
    if len(ptab) != n:
        raise Error("model: the float table holds " + String(len(ptab)) + " values, one per layer ("
                    + String(n) + ") expected")
    s.sample = cur
    s.n_inputs = cur.count()
    if s.n_inputs >= MODEL_MAX_ROWS:
        raise Error("model: the input holds more than 2^24 - 1 values per sample")
    var off = 0
    for i in range(n):  # driver-loop: over layers
        var base = SPEC2_HEADER + SPEC2_RECORD * i
        var k = prog[base]
        var a0 = _arg(prog, base, 0)
        var a1 = _arg(prog, base, 1)
        var f = ptab[i]
        var p_off = -1
        var width = cur.cols()
        s.in_width.append(width)
        s.in_shape.append(cur)
        var nxt = cur
        if k == LAYER_LINEAR:
            if a0 < 1 or a0 >= MODEL_MAX_ROWS:
                raise Error(_layer_name(i) + " (Linear): output units must be between 1 and 2^24 - 1")
            if a1 != 0 and a1 != 1:
                raise Error(_layer_name(i) + " (Linear): bias must be 0 or 1")
            p_off = off
            off += width * a0 + (a0 if a1 == 1 else 0)
            var ld = rn_dims(cur)
            ld[cur.ndim - 1] = a0
            nxt = rn_shape(ld, _layer_name(i) + " (Linear)")
        elif k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH or k == LAYER_SOFTMAX:
            pass
        elif k == LAYER_LAYER_NORM:
            if not (f > Float32(0)):
                raise Error(_layer_name(i) + " (LayerNorm): epsilon must be positive")
            if a0 != 0 and a0 != 1:
                raise Error(_layer_name(i) + " (LayerNorm): the bias flag must be 0 or 1")
            p_off = off
            off += width if a0 == 1 else 2 * width  # lane w1369: a0 1 is bias=False (a transformer layer's)
        elif k == LAYER_DROPOUT:
            if not (f >= Float32(0) and f < Float32(1)):
                raise Error(_layer_name(i) + " (Dropout): the drop probability must be in [0, 1)")
        elif k == LAYER_RESIDUAL:
            if a0 < -1 or a0 >= i:
                raise Error(_layer_name(i) + " (Residual): the source must be -1 (the model input) "
                            + "or the index of an earlier layer")
            var from_shape = s.sample if a0 == -1 else s.out_shape[a0]
            if not from_shape.same(cur):
                raise Error(_layer_name(i) + " (Residual): adds tensors of different shapes")
        elif k == LAYER_RESHAPE:
            var rd = List[Int]()
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
                var v = _arg(prog, base, j)
                if v == 0:
                    break
                rd.append(v)
            if len(rd) < 1:
                raise Error(_layer_name(i) + " (Reshape): give the new shape")
            nxt = rn_resolve(cur, rd, _layer_name(i) + " (Reshape)")
        elif k == LAYER_PERMUTE:
            var seen = List[Bool](length=cur.ndim, fill=False)
            var pd = List[Int](capacity=cur.ndim)
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
                var v = _arg(prog, base, j)
                if j < cur.ndim:
                    if v < 0 or v >= cur.ndim or seen[v]:
                        raise Error(_layer_name(i) + " (Permute): the axes must list each of the "
                                    + String(cur.ndim) + " sample axes once")
                    seen[v] = True
                    pd.append(cur.d[v])
                elif v != -1:
                    raise Error(_layer_name(i) + " (Permute): the axes must list each of the "
                                + String(cur.ndim) + " sample axes once")
            nxt = rn_shape(pd, _layer_name(i) + " (Permute)")
        elif k == LAYER_FLATTEN:
            var fd = List[Int]()
            fd.append(cur.count())
            nxt = rn_shape(fd, _layer_name(i) + " (Flatten)")
        elif k == LAYER_CONV2D or k == LAYER_MAXPOOL2D or k == LAYER_AVGPOOL2D:
            if cur.ndim != 3:
                raise Error(_layer_name(i) + ": convolution and pooling take a (channels, height, width) input")
            var c = cur.d[0]
            var h = cur.d[1]
            var w = cur.d[2]
            var ch: Int
            var ks: Int
            var st: Int
            var pad: Int
            # the window's extent: dilation (kernel_size - 1) + 1 (PyTorch's Conv2d output size); a pool's is its
            # kernel_size
            var span: Int
            if k == LAYER_CONV2D:
                ch = a0
                ks = a1
                st = _arg(prog, base, 2)
                pad = _arg(prog, base, 3)
                var bias = _arg(prog, base, 4)
                var groups = conv_word_groups(_arg(prog, base, 5))
                var dil = conv_word_dilation(_arg(prog, base, 5))
                if ch < 1 or ks < 1 or st < 1 or pad < 0 or (bias != 0 and bias != 1) or _arg(prog, base, 5) < 0:
                    raise Error(_layer_name(i) + " (Conv2d): out_channels, kernel_size, stride and dilation must "
                                + "be positive, padding >= 0 and bias 0 or 1")
                if c % groups != 0 or ch % groups != 0:
                    raise Error(_layer_name(i) + " (Conv2d): groups must divide the input channels and "
                                + "out_channels")
                p_off = off
                off += ch * (c // groups) * ks * ks + (ch if bias == 1 else 0)
                span = dil * (ks - 1) + 1
            else:
                ch = c
                ks = a0
                st = a1
                pad = 0
                if ks < 1 or st < 1:
                    raise Error(_layer_name(i) + " (pooling): kernel_size and stride must be positive")
                span = ks
            var oh = (h + 2 * pad - span) // st + 1
            var ow = (w + 2 * pad - span) // st + 1
            if h + 2 * pad < span or w + 2 * pad < span or oh < 1 or ow < 1:
                raise Error(_layer_name(i) + ": the kernel is larger than the (padded) input")
            var cd = List[Int]()
            cd.append(ch)
            cd.append(oh)
            cd.append(ow)
            nxt = rn_shape(cd, _layer_name(i))
        elif k == LAYER_CONV1D or k == LAYER_MAXPOOL1D or k == LAYER_AVGPOOL1D or k == LAYER_ADAPTIVE_AVGPOOL1D:
            if cur.ndim != 2:
                raise Error(_layer_name(i) + ": 1-D convolution and pooling take a (channels, length) input")
            var c = cur.d[0]
            var length = cur.d[1]
            var ch = c
            var ol: Int
            if k == LAYER_ADAPTIVE_AVGPOOL1D:
                if a0 < 1:
                    raise Error(_layer_name(i) + " (AdaptiveAvgPool1d): output_size must be positive")
                ol = a0
            else:
                var ks: Int
                var st: Int
                var pad = _arg(prog, base, 2)
                # the window's extent (conv2d's note above)
                var span: Int
                if k == LAYER_CONV1D:
                    ch = a0
                    ks = a1
                    st = pad
                    pad = _arg(prog, base, 3)
                    var bias = _arg(prog, base, 4)
                    var groups = conv_word_groups(_arg(prog, base, 5))
                    var dil = conv_word_dilation(_arg(prog, base, 5))
                    if (ch < 1 or ks < 1 or st < 1 or pad < 0 or (bias != 0 and bias != 1)
                            or _arg(prog, base, 5) < 0):
                        raise Error(_layer_name(i) + " (Conv1d): out_channels, kernel_size, stride and dilation "
                                    + "must be positive, padding >= 0 and bias 0 or 1")
                    if c % groups != 0 or ch % groups != 0:
                        raise Error(_layer_name(i) + " (Conv1d): groups must divide the input channels and "
                                    + "out_channels")
                    p_off = off
                    off += ch * (c // groups) * ks + (ch if bias == 1 else 0)
                    span = dil * (ks - 1) + 1
                else:
                    ks = a0
                    st = a1
                    if ks < 1 or st < 1 or pad < 0 or 2 * pad > ks:
                        raise Error(_layer_name(i) + " (pooling): kernel_size and stride must be positive and "
                                    + "padding between 0 and kernel_size / 2")
                    span = ks
                if length + 2 * pad < span:
                    raise Error(_layer_name(i) + ": the kernel is longer than the (padded) input")
                ol = (length + 2 * pad - span) // st + 1
            var cd = List[Int]()
            cd.append(ch)
            cd.append(ol)
            nxt = rn_shape(cd, _layer_name(i))
        elif k == LAYER_BRANCH:
            if a0 < -1 or a0 >= i:
                raise Error(_layer_name(i) + " (Branch): the source must be -1 (the model input) "
                            + "or the index of an earlier layer")
            nxt = s.sample if a0 == -1 else s.out_shape[a0]
        elif k == LAYER_CONCAT:
            # lane neural-blocks-2: the float argument is the sample axis to join on (0, the channels, by
            # default; the last axis joins the features of (length, features) samples, e.g. Mamba's
            # [u | delta | B | C])
            var cax = Int(f)
            var count = 0
            var total = 0
            var first = cur
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
                var v = _arg(prog, base, j)
                if v == CONCAT_UNUSED:
                    continue
                if v < -1 or v >= i:
                    raise Error(_layer_name(i) + " (Concat): each source must be -1 (the model input) "
                                + "or the index of an earlier layer")
                var sj = s.sample if v == -1 else s.out_shape[v]
                if count == 0:
                    first = sj
                elif sj.ndim != first.ndim:
                    raise Error(_layer_name(i) + " (Concat): the sources have different ranks")
                else:
                    for q in range(sj.ndim):  # small-loop(ndim: the sample rank, at most 7): shape metadata, no data
                        if q != cax and sj.d[q] != first.d[q]:
                            raise Error(_layer_name(i) + " (Concat): the sources differ outside the joined axis")
                if cax < 0 or cax >= sj.ndim:
                    raise Error(_layer_name(i) + " (Concat): axis must be a sample axis")
                total += sj.d[cax]
                count += 1
            if count < 1:
                raise Error(_layer_name(i) + " (Concat): give at least one source")
            var jd = rn_dims(first)
            jd[cax] = total
            nxt = rn_shape(jd, _layer_name(i) + " (Concat)")
        elif is_block(k):
            # lane neural-blocks: autograd/model_blocks.mojo validates the block and sizes its parameters
            var la = List[Int](capacity=SPEC2_ARGS)
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
                la.append(_arg(prog, base, j))
            if k == LAYER_MULTIPLY:
                if a0 < -1 or a0 >= i:
                    raise Error(_layer_name(i) + " (Multiply): the source must be -1 (the model input) "
                                + "or the index of an earlier layer")
                var src_shape = s.sample if a0 == -1 else s.out_shape[a0]
                if not src_shape.same(cur):
                    raise Error(_layer_name(i) + " (Multiply): multiplies tensors of different shapes")
            # nn-attention begin
            if nn_attention_is(k):
                var nsrc = nn_attention_source(k, la, 0)
                var nshape = cur
                if nsrc == -1:
                    nshape = s.sample
                elif nsrc >= 0 and nsrc < i:
                    nshape = s.out_shape[nsrc]
                nn_attention_check_source(k, la, 0, i, cur, s.sample, nshape, _layer_name(i))
            # nn-attention end
            nxt = block_shape(k, la, 0, f, cur, _layer_name(i))
            # p090n-blocks: a tied head names an earlier embedding of (vocab, features) (tested on lm_head only)
            if k == LAYER_LM_HEAD and lm_head_tie(la, 0) >= 0:
                nbk_check_tie(s.kinds, s.xargs, lm_head_tie(la, 0), i, la[0], cur.cols(), LAYER_EMBEDDING,
                              _layer_name(i))
            var sizes = block_param_sizes(k, la, 0, cur)
            if len(sizes) > 0:
                p_off = off
                for j in range(len(sizes)):  # small-loop(at most four parameter tensors): description parsing
                    off += sizes[j]
        else:
            raise Error(_layer_name(i) + ": unknown layer code " + String(k))
        if nxt.ndim > RN_MAX_RANK - 1:
            raise Error(_layer_name(i) + ": a sample has at most " + String(RN_MAX_RANK - 1) + " dimensions")
        if off > MODEL_MAX_PARAMS:
            raise Error("model: more than 2^31 - 1 parameters")
        s.kinds.append(k)
        s.arg0.append(a0)
        s.arg1.append(a1)
        for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): description parsing, no data
            s.xargs.append(_arg(prog, base, j))
        s.farg.append(f)
        s.out_shape.append(nxt)
        s.out_width.append(nxt.cols())
        s.param_off.append(p_off)
        cur = nxt
    # lane w716: a model is admitted when some layer of it holds parameters, whichever kind it is (`parse_model`). A
    # flag named Linear, LayerNorm, lm_head and the transposed convolutions only, so torch's
    # nn.Sequential(nn.Conv3d(1, 1, 2), nn.Flatten()), a GRU, an attention or a normalization alone was refused here.
    # A convolution's (C, *spatial) output without flatten is refused below, in the output's words
    if off == 0 and not bare:
        raise Error(MODEL_NO_PARAMETERS)
    # lm_head (lane neural-blocks-3-lm): a final lm_head gives every position's logits, (length, vocab) per
    # sample; the outputs are that sample flat (n_samples, length * vocab), in the layer's row-major order
    var head_last = s.kinds[len(s.kinds) - 1] == LAYER_LM_HEAD
    # nn-losses-2 begin: a final log_softmax may give a sequence of log-probabilities per sample, (length, classes)
    # for the ctc loss, flat like lm_head's; check_fit refuses every other loss on such an output
    if is_nn_log_softmax(s.kinds[len(s.kinds) - 1]):
        head_last = True
    # nn-losses-2 end
    if head_last:
        s.out_width[len(s.out_width) - 1] = cur.count()
    elif cur.ndim != 1:
        # nn-unet-2: a final convolution's (C, *spatial) logits are the output, that sample flat (n_samples,
        # C * S) in the layer's row-major order, like lm_head's: the dice losses' input (model_seg_dims). Tested
        # only on this refusal's path, so a model with a vector output does the same work as before.
        # decisions-fix-1: admitted only where the description says so (SPEC2_SEG_OUTPUT: compiled with dice or
        # dice_ce, or a UNet builder's model not compiled yet); every other model is refused here, at every call
        # that parses it, as before UNet.
        if not _seg_output_admitted(prog, s.kinds[len(s.kinds) - 1], cur):
            raise Error("model: the output must be one vector per sample; add flatten() before the last "
                        + "linear layer")
        s.out_width[len(s.out_width) - 1] = cur.count()
    s.n_params = off
    s.draws = s.draw_order(s.n_layers())
    return s^


struct FitConfig(Copyable, Movable):
    """Training options of one fit (see `parse_fit` for the encoding)."""
    var loss: Int
    var target: Int
    var opt: OptConfig
    var lr: Float32
    var sched: Int
    var sched_step: Int
    var sched_gamma: Float32
    var batch: Int
    var epochs: Int
    var shuffle: Bool
    var seed: UInt64
    var patience: Int
    var tol: Float64
    # the loss's scalar: the Huber delta, the smooth L1 beta or the bce_with_logits pos_weight (lane nn-losses)
    var huber_delta: Float32
    var init: Bool
    # nn-losses: REDUCTION_MEAN, REDUCTION_SUM or REDUCTION_BATCHMEAN (the loss word's high part)
    var reduction: Int
    # lane nn-optim: the schedule's NN_SCHED_ARGS words (autograd/nn_optim.mojo; empty for codes 0..2;
    # MultiStepLR's milestones past the eighth follow) and the parameter tensors' offsets (LAMB's per-tensor trust
    # ratios; empty: one tensor)
    var sched_args: List[Float64]
    var tensor_offs: List[Int]
    # nn-blocks-pgseq: the parameter groups (autograd/nn_pgseq.mojo; empty: none, the single-launch step)
    var af_tensors: List[Tuple[Int, Int, Int, Int]]  # parameter offset, rows, columns word (sequence/adafactor.mojo), group
    var groups: PgSeqTable
    # lane p090n-optim: compile's training words (autograd/nn_optim.mojo NN_TRAIN_MARK): the global gradient-norm
    # clip (0: none; lamb's own clip stays its f7), the value clamp (0: none) and the batches a step accumulates
    var clip_norm: Float32
    var clip_value: Float32
    var accum: Int
    # lane p090n-loss2: compile's loss words (autograd/nn_losses3.mojo NN_LOSS_MARK): cross_entropy's and nll's
    # ignore_index (-100 when absent) and multi_margin's p (1); `masked` is set once by a labels fit whose labels
    # held ignore_index (its class was dropped, those rows' codes are -1), never by the description
    var ignore_index: Int
    var margin_p: Int
    var masked: Bool
    # lane p090n-bytelm2: token_cross_entropy's ignore_index: the head runs its masked form
    # (autograd/lm_head_ignore.mojo). Set once a fit by model_fit_setup from compile's token mask word (lane
    # p090n-sambafix: what the caller asked, compile(ignore_index=...)); the ids are never scanned for it
    var token_ignore: Bool
    # lane nf-leftovers-2: the address of the call's graph words (autograd/model_descriptor.mojo MODEL_GRAPH_MARK),
    # 0 without graph=; set once a fit by model_fit_native, read once a fit where the block runtime is made
    var graph: Int
    # lane mixed-precision: compile's autocast and GradScaler options (autograd/amp.mojo NN_AMP_MARK; off when
    # absent), read once a fit where the loop's instance is chosen (_dispatch_fit_state)
    var amp: AmpConfig
    # lane w600a (S2): configure(weight=)'s per-class weights (torch's CrossEntropyLoss / NLLLoss weight), one float32 a
    # class in classes_' order; empty without weight (the unweighted loss, unchanged). Read once a fit by
    # model_fit_setup; uploaded once a fit (`class_weight_dev`, the device or host executor's words), never per batch
    var class_weight: List[Float32]
    var class_weight_dev: Int
    #: PoissonNLLLoss's eps (lane w1369), added to the prediction inside the logarithm when log_input is False
    var poisson_eps: Float32

    def __init__(
        out self, loss: Int, target: Int, opt: OptConfig, lr: Float32, sched: Int, sched_step: Int,
        sched_gamma: Float32, batch: Int, epochs: Int, shuffle: Bool, seed: UInt64, patience: Int, tol: Float64,
        huber_delta: Float32, init: Bool, var sched_args: List[Float64], var tensor_offs: List[Int],
    ):
        """`loss` is the loss word: the loss code + LOSS_WORD_REDUCTION * the reduction (a plain code is the
        mean). `sched_args` and `tensor_offs` may be empty (lane nn-optim)."""
        self.loss = loss % LOSS_WORD_REDUCTION if loss >= 0 else loss
        self.reduction = loss // LOSS_WORD_REDUCTION if loss >= 0 else REDUCTION_MEAN
        self.target = target
        self.opt = opt
        self.lr = lr
        self.sched = sched
        self.sched_step = sched_step
        self.sched_gamma = sched_gamma
        self.batch = batch
        self.epochs = epochs
        self.shuffle = shuffle
        self.seed = seed
        self.patience = patience
        self.tol = tol
        self.huber_delta = huber_delta
        self.init = init
        self.sched_args = sched_args^
        self.tensor_offs = tensor_offs^
        self.af_tensors = List[Tuple[Int, Int, Int, Int]]()
        self.groups = PgSeqTable()
        self.clip_norm = Float32(0)
        self.clip_value = Float32(0)
        self.accum = 1
        self.ignore_index = NN_IGNORE_INDEX_DEFAULT
        self.margin_p = NN_MARGIN_P_DEFAULT
        self.masked = False
        self.token_ignore = False
        self.graph = 0
        self.amp = AmpConfig()
        self.class_weight = List[Float32]()
        self.class_weight_dev = 0
        self.poisson_eps = Float32(1e-8)


struct FitValidation(Copyable, Movable):
    var x: CastIn
    var y: CastIn
    var classes: CastIn
    var curve: FP
    var restore: Bool
    # Native result: executed epochs in this call, retained absolute epoch.
    var result: MutPointer[Int64, MutUntrackedOrigin]
    # Lane rnn-parity-c: the validation rows' float32 sequence lengths on the host (validation_data=(X, y, lengths)),
    # read by the recurrent layers as the training lengths are; required exactly when the fit has lengths.
    var lengths: Optional[FP]

    def __init__(out self, x: CastIn, y: CastIn, classes: CastIn, curve: FP, restore: Bool,
                 result: MutPointer[Int64, MutUntrackedOrigin], lengths: Optional[FP]):
        self.x = x
        self.y = y
        self.classes = classes
        self.curve = curve
        self.restore = restore
        self.result = result
        self.lengths = lengths


def _check_multi_margin_fit(spec: ModelSpec, cfg: FitConfig) raises:
    """multi_margin's refusals (lane p090n-loss2): class labels, at least two outputs (one score a class), p 1 or 2,
    a finite margin (check_fit refuses reduction='batchmean' after, for every loss but kl_div)."""
    if cfg.target != TARGET_CODES:
        raise Error("model fit: multi_margin takes class labels, one a sample")
    if spec.out_features() < 2:
        raise Error("model fit: multi_margin needs at least two outputs (one score a class)")
    if cfg.margin_p != 1 and cfg.margin_p != 2:
        raise Error("model fit: multi_margin's p must be 1 or 2")
    if not (cfg.huber_delta == cfg.huber_delta and cfg.huber_delta > Float32(-3.0e38) and cfg.huber_delta < Float32(3.0e38)):
        raise Error("model fit: multi_margin's margin must be finite")


def check_fit(spec: ModelSpec, cfg: FitConfig, N: Int) raises:
    """User-facing refusals of a fit's options against its model."""
    var O = spec.out_features()
    var last = spec.kinds[spec.n_layers() - 1]
    # decisions-fix-1: nn-unet-2's conv-final refusal (two Int compares per fit for every model) is gone; the
    # description's parse refuses such a model again (parse_model_v2, SPEC2_SEG_OUTPUT), as at 0f0842675b.
    if N < 1 or N >= MODEL_MAX_ROWS:
        raise Error("model fit: the number of samples must be between 1 and 2^24 - 1")
    # audit-t2misc (2026-12-06): a block layer the fit cannot train is refused here, before any work, not by the
    # backward after the first forward (once per layer per fit; a model without block kinds tests one code a layer)
    if spec.version == SPEC2_VERSION:
        for i in range(spec.n_layers()):  # driver-loop: over layers, once per fit
            if is_nn_block_kind(spec.kinds[i]):
                nbk_check_fit(spec.kinds[i], spec.xargs, i, spec.farg[i], spec.in_shape[i])
    # nn-unet-2: the range test of every older code (LOSS_CTC was LOSS_LAST); the dice codes are admitted inside it
    if cfg.loss < LOSS_MSE or cfg.loss > LOSS_CTC:
        if cfg.loss < LOSS_MSE or cfg.loss > LOSS_LAST:
            # lane p090n-loss2: multi_margin, past the elementwise codes (tested on this refusal's path only)
            if cfg.loss != LOSS_MULTI_MARGIN:
                raise Error("model fit: unknown loss code " + String(cfg.loss))
            _check_multi_margin_fit(spec, cfg)
        # lane p090n-optim: the codes past dice_ce are elementwise losses on dense targets (one compare more for
        # a dice fit, once per fit)
        elif cfg.loss <= LOSS_DICE_CE:
            _check_seg_fit(spec, cfg)
        else:
            if cfg.target != TARGET_DENSE:
                raise Error("model fit: this loss takes targets of the output's shape (no class labels)")
            if cfg.loss == LOSS_POISSON_NLL and not (
                cfg.huber_delta == Float32(0) or cfg.huber_delta == Float32(1)
                or cfg.huber_delta == Float32(2) or cfg.huber_delta == Float32(3)
            ):
                raise Error("model fit: the poisson_nll variant word is damaged; call configure again")
            ls_check_param(_elem_kind_p090n(cfg), cfg.huber_delta)
    # nn-losses begin
    if cfg.reduction != REDUCTION_MEAN and cfg.reduction != REDUCTION_SUM and cfg.reduction != REDUCTION_BATCHMEAN:
        raise Error("model fit: reduction must be 'mean', 'sum' or 'batchmean'")
    if cfg.reduction == REDUCTION_BATCHMEAN and cfg.loss != LOSS_KL_DIV:
        raise Error("model fit: reduction='batchmean' is the kl_div loss's; use 'mean' or 'sum'")
    if cfg.reduction == REDUCTION_SUM and cfg.loss == LOSS_TOKEN_CROSS_ENTROPY:
        raise Error("model fit: token_cross_entropy takes reduction='mean'")
    if cfg.loss == LOSS_BCE_WITH_LOGITS and not (cfg.huber_delta > Float32(0)):
        raise Error("model fit: pos_weight must be positive")
    if cfg.loss == LOSS_SMOOTH_L1 and not (cfg.huber_delta >= Float32(0)):
        raise Error("model fit: the smooth_l1 beta must be zero or positive")
    if cfg.loss == LOSS_NLL and O < 2:
        raise Error("model fit: nll needs at least two outputs (one log-probability a class)")
    if (cfg.loss == LOSS_NLL or cfg.loss == LOSS_KL_DIV) and (last == LAYER_SOFTMAX or last == LAYER_SIGMOID):
        raise Error("model fit: nll and kl_div take log-probabilities; a final Softmax or Sigmoid gives "
                    + "probabilities")
    # nn-losses end
    # nn-losses-2 begin
    if cfg.loss == LOSS_CTC:
        _ = model_ctc_dims(spec)
        if cfg.target != TARGET_DENSE:
            raise Error("model fit: ctc takes the label sequences as they are (no class labels)")
        if cfg.reduction == REDUCTION_BATCHMEAN:
            raise Error("model fit: ctc takes reduction='mean' or 'sum'")
    elif model_sequence_output(spec):
        raise Error("model fit: the model's output is a sequence of log-probabilities per sample (a final "
                    + "log_softmax over (length, classes)); that output fits with loss='ctc'. For another loss, "
                    + "flatten() before the last linear layer")
    # nn-losses-2 end
    # lm_head (lane neural-blocks-3-lm)
    if cfg.loss == LOSS_TOKEN_CROSS_ENTROPY:
        if spec.version != SPEC2_VERSION or last != LAYER_LM_HEAD:
            raise Error("model fit: token_cross_entropy needs a model ending in an lm_head layer")
        if cfg.target != TARGET_DENSE:
            raise Error("model fit: token_cross_entropy takes the token ids as they are (no class labels)")
    # end lm_head
    if cfg.target < TARGET_DENSE or cfg.target > TARGET_CODE_VALUES:
        raise Error("model fit: unknown target code " + String(cfg.target))
    if cfg.target == TARGET_CODES and cfg.loss != LOSS_CROSS_ENTROPY and cfg.loss != LOSS_NLL and (
        cfg.loss != LOSS_MULTI_MARGIN  # lane p090n-loss2 (after the two older tests, once per fit)
    ):
        raise Error("model fit: class-code targets need the cross_entropy, nll or multi_margin loss")
    if cfg.target == TARGET_CODE_VALUES and O != 1:
        raise Error("model fit: code-value targets need a model with one output")
    if cfg.loss == LOSS_CROSS_ENTROPY and O < 2:
        raise Error("model fit: cross_entropy needs at least two outputs")
    if (cfg.loss == LOSS_CROSS_ENTROPY or cfg.loss == LOSS_BCE_WITH_LOGITS) and (
        last == LAYER_SOFTMAX or last == LAYER_SIGMOID
    ):
        raise Error("model fit: cross_entropy and bce_with_logits take logits; remove the final "
                    + "Softmax or Sigmoid layer")
    if cfg.loss == LOSS_HUBER and not (cfg.huber_delta > Float32(0)):
        raise Error("model fit: the Huber delta must be positive")
    # lane nn-optim: every optimizer code and this lane's schedule codes, one admission body with compile's
    nn_optim_admit(cfg.opt.kind, cfg.opt.flags, Float64(cfg.opt.f1), Float64(cfg.opt.f2), Float64(cfg.opt.eps),
                   Float64(cfg.opt.wd), Float64(cfg.opt.f7), cfg.sched, cfg.sched_args)
    if not nn_lr_served(cfg.lr):
        raise Error("model fit: the learning rate must be 0 or more and finite in float32")
    if cfg.batch < 1 or cfg.epochs < 1:
        raise Error("model fit: batch size and epochs must be at least 1")
    # lane p090n-optim: the schedule codes run to NN_SCHED_LAST (warmup_cosine), as nn_optim_admit's above
    if cfg.sched < SCHED_CONSTANT or cfg.sched > NN_SCHED_LAST:
        raise Error("model fit: unknown learning-rate schedule code " + String(cfg.sched))
    if (cfg.sched == SCHED_STEP or cfg.sched == SCHED_EXPONENTIAL or cfg.sched == NN_SCHED_MULTI_STEP) and not (
        cfg.sched_gamma > Float32(0)
    ):
        raise Error("model fit: the schedule's gamma must be positive")
    if cfg.sched == SCHED_STEP and cfg.sched_step < 1:
        raise Error("model fit: the step schedule's step size must be at least 1 epoch")
    if cfg.patience < 0:
        raise Error("model fit: n_iter_no_change must be >= 0 (0 trains every epoch)")
    # lane p090n-optim: the training words, and this lane's two optimizers, which no parameter group runs
    nn_train_admit(Float64(cfg.clip_norm), Float64(cfg.clip_value), cfg.accum)
    if cfg.groups.on() and nn_opt2_kind(cfg.opt.kind):
        raise Error("model fit: param_groups are not available with radam or adadelta")
    comptime if not HAS_DROPOUT:
        if spec.has_dropout():
            raise Error("model fit: Dropout is not available in this build")


# ---------------------------------------------------------------- helpers
def _copy[E: Exec](mut ex: E, dst: FP, src: FP, n: Int) raises:
    var a = Args()
    a.p0 = src
    a.p1 = dst
    ex.launch[OP_COPY](a, n)


def _fill[E: Exec](mut ex: E, dst: FP, n: Int, value: Float32) raises:
    var a = Args()
    a.p0 = dst
    a.f0 = value
    ex.launch[OP_FILL](a, n)


def _init_uniform[E: Exec](mut ex: E, dst: FP, n: Int, first: Int, seed: UInt64, bound: Float32) raises:
    var a = Args()
    a.p0 = dst
    a.i2 = first
    a.i3 = Int(seed & UInt64(0xFFFF))
    a.i4 = Int((seed >> 16) & UInt64(0xFFFF))
    a.i5 = Int((seed >> 32) & UInt64(0xFFFF))
    a.i6 = Int((seed >> 48) & UInt64(0xFFFF))
    a.f0 = bound
    ex.launch[OP_AGM_INIT_UNIFORM](a, n)


@always_inline
def model_fan_in_bound(fan_in: Int) -> Float32:
    """PyTorch's default bound of nn.Linear's and the convolutions' weight AND bias, 1 / sqrt(fan_in)
    (reset_parameters: kaiming_uniform_(weight, a=sqrt(5)) is U(+-sqrt(6 / ((1 + 5) fan_in))) = U(+-1 / sqrt(fan_in)),
    the bias U(+-1 / sqrt(fan_in)); torch/nn/modules/linear.py:117-128, conv.py:182-195), pinned float32 operations.
    Lane w640 (S5): was Glorot's sqrt(6 / (fan_in + fan_out)). Once per layer at initialisation."""
    return ftz(identical_div(Float32(1), ftz(identical_sqrt(Float32(fan_in)))))


def _init_normal[E: Exec](mut ex: E, dst: FP, n: Int, first: Int, seed: UInt64, std: Float32) raises:
    """n seeded standard normal draws times `std` (OP_AGM_INIT_NORMAL) at flat parameter positions first .. first + n
    (lane w640, S5: nn.Embedding's N(0, 1)). Once per tensor at initialisation."""
    var a = Args()
    a.p0 = dst
    a.i2 = first
    a.i3 = Int(seed & UInt64(0xFFFF))
    a.i4 = Int((seed >> 16) & UInt64(0xFFFF))
    a.i5 = Int((seed >> 32) & UInt64(0xFFFF))
    a.i6 = Int((seed >> 48) & UInt64(0xFFFF))
    a.f0 = std
    ex.launch[OP_AGM_INIT_NORMAL](a, n)


def model_init_params[E: Exec](mut ex: E, spec: ModelSpec, P: FP, seed: UInt64) raises:
    """Initialise every parameter on the executor from the seed, as PyTorch's modules initialise themselves (lane
    w640, S5; was Glorot's bound): a Linear layer's and a convolution's weight and bias uniform in [-b, b],
    b = 1 / sqrt(fan_in) (`model_fan_in_bound`); LayerNorm weight 1, bias 0; every block layer by its own rule
    (block_init_bounds: an embedding N(0, 1), batch norm's constants, the recurrent layers' 1 / sqrt(hidden))."""
    for i in range(spec.n_layers()):  # driver-loop: over layers
        var k = spec.kinds[i]
        var off = spec.param_off[i]
        if k == LAYER_LINEAR:
            var fi = spec.in_width[i]
            var fo = spec.arg0[i]
            var n = fi * fo + (fo if spec.arg1[i] == 1 else 0)
            _init_uniform(ex, P.unsafe_offset(off), n, off, seed, model_fan_in_bound(fi))
        elif k == LAYER_LAYER_NORM:
            var w = spec.in_width[i]
            _fill(ex, P.unsafe_offset(off), w, Float32(1))
            if not ln_bare(spec, i):
                _fill(ex, P.unsafe_offset(off).unsafe_offset(w), w, Float32(0))
        elif k == LAYER_CONV2D:
            # fan_in = C / groups kh kw, the weight's second dimension times the window; the bias from the same
            # draw with the same bound, as PyTorch's _ConvNd.reset_parameters
            var oc = spec.arg0[i]
            var ks = spec.arg1[i]
            var c = conv_in_per_group(spec, i)
            var n = oc * c * ks * ks + (oc if spec.xargs[SPEC2_ARGS * i + 4] == 1 else 0)
            _init_uniform(ex, P.unsafe_offset(off), n, off, seed, model_fan_in_bound(c * ks * ks))
        elif k == LAYER_CONV1D:
            # conv2d's rule over a length-ks window
            var oc = spec.arg0[i]
            var ks = spec.arg1[i]
            var c = conv_in_per_group(spec, i)
            var n = oc * c * ks + (oc if spec.xargs[SPEC2_ARGS * i + 4] == 1 else 0)
            _init_uniform(ex, P.unsafe_offset(off), n, off, seed, model_fan_in_bound(c * ks))
        elif is_block(k) and off >= 0 and is_nn_block_kind(k):
            # p090n-blocks: a block kind's packed weights, gaps zero, each piece by its block's rule
            nbk_init(ex, k, spec.xargs, i, spec.in_shape[i], P, off, seed)
        elif is_block(k) and off >= 0:
            # lane neural-blocks: per parameter tensor a seeded uniform bound, or a constant fill (-v: v - 1)
            var sizes = block_param_sizes(k, spec.xargs, i, spec.in_shape[i])
            var bounds = block_init_bounds(k, spec.xargs, i, spec.in_shape[i])
            var o = off
            for j in range(len(sizes)):  # small-loop(at most four parameter tensors of the layer)
                if bounds[j] == BLOCK_INIT_S4D:
                    # Mamba's S4D-real A_log: log(1) .. log(state) along each row
                    var sa = Args()
                    sa.p0 = P.unsafe_offset(o)
                    sa.i0 = spec.xargs[SPEC2_ARGS * i]
                    ex.launch[OP_SSM_S4D_INIT](sa, sizes[j])
                elif bounds[j] == BLOCK_INIT_NORMAL:
                    # lane w640 (S5): PyTorch's nn.Embedding weight, N(0, 1)
                    _init_normal(ex, P.unsafe_offset(o), sizes[j], o, seed, Float32(1))
                elif bounds[j] == NN_INIT_NORMAL_BY_SIZE:
                    # lane w1369: multihead_attention's bias_k / bias_v, xavier_normal_ of a (1, 1, E) tensor:
                    # sqrt(2 / (E + E)) = 1 / sqrt(E)
                    _init_normal(ex, P.unsafe_offset(o), sizes[j], o, seed, model_fan_in_bound(sizes[j]))
                elif bounds[j] < Float32(0):
                    _fill(ex, P.unsafe_offset(o), sizes[j], -bounds[j] - Float32(1))
                else:
                    _init_uniform(ex, P.unsafe_offset(o), sizes[j], o, seed, bounds[j])
                o += sizes[j]


def _param[E: Exec](
    mut tape: Tape, mut ex: E, P: FP, Gr: FP, off: Int, rows: Int, cols: Int, train: Bool,
) raises -> Tensor:
    # Training: the gradient lands straight in its slot of Gr (variable_into).
    if train:
        return tape.variable_into(ex, P.unsafe_offset(off), Gr.unsafe_offset(off), rows, cols)
    return tape.variable(ex, P.unsafe_offset(off), rows, cols, False)


def model_forward[E: Exec](
    mut tape: Tape, mut ex: E, spec: ModelSpec, P: FP, Gr: FP, x: Tensor, train: Bool,
    seed: UInt64, step: Int, rt: Int = 0,
) raises -> Tensor:
    """Record the model's forward on the tape from input x (B, n_inputs).
    Dropout acts only when `train`; `step` (the optimizer step) and the
    layer's order among the layers that draw pick its masks. `rt` (lane p090n-kinds2): the address of the caller's BlockKindRuntime
    (autograd/nn_block_kinds.mojo) for a description with block kinds or a tied lm_head, made with
    nbk_runtime_setup and kept alive (and released) by the caller past the backward; 0 otherwise."""
    # Standalone callers may change their ModelSpec between calls. Only the
    # fit/predict loops below retain this topology across forwards.
    var topology = _ModelForwardTopology(spec)
    topology.set_blocks(rt)  # p090n-kinds2: one field store a call
    return _model_forward_prepared(tape, ex, spec, P, Gr, x, train, seed, step, topology)


# fp16-infer-1: the forward's topology is a type parameter (inferred from the argument), so the float32 forward
# (_ModelForwardTopology, HALF False) and the fp16 autocast forward (_HalfForwardTopology, HALF True) are two
# instantiations of the same loop. Every half-only statement sits under `comptime if T.HALF`, so the float32
# instantiation has no new branch, read or launch anywhere: per layer, per chunk or per call.
trait _ForwardTopology(Movable & Deinitable):
    #: True for the fp16 autocast plan (_HalfForwardTopology)
    comptime HALF: Bool

    def __init__(out self, spec: ModelSpec):
        ...

    def activation(self, i: Int) -> Int:
        """The tape activation code fused into Linear layer i (0: none)."""
        ...

    def layer_stop(self) -> Int:
        """The layers the forward runs."""
        ...

    def chain_at(self, i: Int) -> Int:
        """Lane w1218 (THE SEQUENTIAL'S CHAIN): how many layers the group of elementwise layers that STARTS at layer i
        holds (0: none starts there). Called in a build with the experiment's define alone, by the float32 forward."""
        ...

    def chain_any(self) -> Bool:
        """Audit w1251a: whether ANY group starts at a layer of this topology. Read once a forward: a model without one
        asks `chain_at` of no layer."""
        ...

    def chain_table(self, i: Int) -> Args:
        """The launch words of the group that starts at layer i (its step count and step words)."""
        ...

    def half_check(self) raises:
        """Raise the plan's refusal (half only; the float32 topology never refuses)."""
        ...

    def half_cast(self, i: Int) -> Bool:
        """Layer i reads a binary16 copy of its float32 input (half only)."""
        ...

    def half_round(self, i: Int) -> Bool:
        """Layer i's output is rounded to binary16 in place (half only)."""
        ...

    def blocks(self) -> Int:
        """p090n-blocks: the address of the call's BlockKindRuntime (autograd/nn_block_kinds.mojo), 0 when the
        call made none; read by the block kinds and a tied lm_head only."""
        ...

    def set_blocks(mut self, address: Int):
        ...

    def half_final(self) -> Bool:
        """The model's output is binary16 (half only)."""
        ...

    def half_ranges(self) -> Int:
        """The parameter ranges rounded to binary16 once per call (half only)."""
        ...

    def half_range_offset(self, j: Int) -> Int:
        ...

    def half_range_count(self, j: Int) -> Int:
        ...

    # lane mixed-precision (2026-12-07): the AMP training plan (_AmpTrainTopology, AMP True; HALF True too, so the
    # half plan's cast and rounding points are its own). Every AMP-only statement sits under `comptime if T.AMP`, so
    # the float32 and the fp16-inference instantiations gain no branch, read or launch.
    comptime AMP: Bool

    def set_stop(mut self, stop: Int):
        """The layers the forward runs (the fit's token cross-entropy stops before its lm_head)."""
        ...

    def amp_kind(self) -> Int:
        """autocast's dtype (autograd/amp_ops.mojo AMP_FLOAT16 / AMP_BFLOAT16; AMP only)."""
        ...

    def amp_compute(self, i: Int) -> Bool:
        """Layer i runs its product in the autocast dtype (its weight and bias are cast; AMP only)."""
        ...

    def amp_cell(self) -> Int:
        """The address of the fit's scaler cell (0: no scaler; AMP only)."""
        ...

    def amp_setup(mut self, kind: Int, cell: Int, plan: Int):
        """Set once a fit by the AMP instance of the loop (lane mixed-precision2: `plan` the address of the fit's
        AmpHalfPlan, autograd/amp_half.mojo, 0 when no Linear runs on the half kernels)."""
        ...

    def amp_plan(self) -> Int:
        """lane mixed-precision2: the address of the fit's AmpHalfPlan (0: none; AMP only)."""
        ...


struct _ModelForwardTopology(Movable, _ForwardTopology):
    """Fusion eligibility for one operation's immutable parsed description.

    No parameters, shapes, execution options or borrowed addresses are cached.
    Keep this owner private to the call that owns the matching ModelSpec.
    """
    comptime HALF: Bool = False
    var activations: List[Int]
    # lm_head (lane neural-blocks-3-lm): the layers the forward runs (all; the token cross-entropy's fit
    # stops before its final lm_head layer)
    var stop: Int
    #: p090n-blocks: the call's BlockKindRuntime address (0: none; set by the fit and predict that made one)
    var rt: Int
    #: lane w1218 (THE SEQUENTIAL'S CHAIN): by layer, the length of the group that starts there (0: none) and the
    #: group's launch words. Empty in a build without the experiment's define (never read there)
    var chains: List[Int]
    var chain_words: List[Args]
    #: audit w1251a: whether any group was found (`chains` and `chain_words` are EMPTY where none was: no forward reads
    #: them then)
    var chain_some: Bool

    def __init__(out self, spec: ModelSpec):
        self.stop = spec.n_layers()
        self.rt = 0
        self.activations = List[Int]()
        self.activations = List[Int](length=spec.n_layers(), fill=0)
        for i in range(spec.n_layers()):  # driver-loop: operation setup over model topology
            if spec.kinds[i] == LAYER_LINEAR:
                self.activations[i] = _absorbed_activation(spec, i)
        self.chains = List[Int]()
        self.chain_words = List[Args]()
        self.chain_some = False
        comptime if MODEL_CHAIN:
            # audit w1251a, THE TEST MADE ONCE, AND FOR NOTHING WHERE NO GROUP CAN BE: a group needs two layers in a row
            # that each declare a step word, the first of them not behind a Linear that took it. One walk of the layers'
            # kinds (a few compares a layer, no list, no record), once a call that makes a topology; almost every model
            # ends here with nothing made. It may answer True where the walk below then finds no group (a layer of the
            # pair is read by a later layer): the walk below decides.
            var may = False
            var seen = 0
            while seen + 1 < spec.n_layers():  # driver-loop: over layers (description metadata)
                if spec.kinds[seen] == LAYER_LINEAR and self.activations[seen] != 0:
                    seen += 2
                    continue
                if _layer_chain_word(spec, seen) >= 0 and _layer_chain_word(spec, seen + 1) >= 0:
                    may = True
                    break
                seen += 1
            if may:
                # the groups, once a call, from the description alone (host words: a handful a layer)
                var lengths = List[Int](length=spec.n_layers(), fill=0)
                var tables = List[Args]()
                for i in range(spec.n_layers()):  # driver-loop: over layers (description metadata)
                    tables.append(Args())
                # lane w1223: THE STEP RECORD of the model's layers, made once a call; a layer's output is value
                # 1 + layer
                var record = _model_step_record(spec)
                var some = False
                var at = 0
                while at < spec.n_layers():  # driver-loop: over layers: each starts a group, is taken by a Linear, or is passed
                    var count = 0
                    var table = Args()
                    var taken = spec.kinds[at] == LAYER_LINEAR and self.activations[at] != 0
                    while (not taken and at + count < spec.n_layers()
                           and count < CHAIN_KERNEL_STEPS):  # driver-loop: over one group's layers
                        var word = _layer_chain_word(spec, at + count)
                        if word < 0:
                            break
                        chain_word_set(table, count, word)
                        count += 1
                        # (lane w1223: the record's `last`: a layer after the next one reads this layer's output (value
                        # at + count), or it is written in place: it is the group's last)
                        if record.last[at + count] > at + count or record.written[at + count]:
                            break
                    if taken:
                        at += 2  # (the Linear and the activation layer that rides in its launch)
                    elif count >= 2:
                        table.i0 = count
                        lengths[at] = count
                        tables[at] = table
                        some = True
                        at += count
                    else:
                        at += 1
                if some:
                    self.chains = lengths^
                    self.chain_words = tables^
                    self.chain_some = True

    # fp16-infer-1: the trait's accessors. activation and layer_stop are the two field reads the forward made
    # before (inlined, the same loads); the half accessors are never called (every call sits under
    # `comptime if T.HALF`).
    @always_inline
    def activation(self, i: Int) -> Int:
        return self.activations[i]

    @always_inline
    def layer_stop(self) -> Int:
        return self.stop

    @always_inline
    def chain_at(self, i: Int) -> Int:
        return self.chains[i]

    @always_inline
    def chain_any(self) -> Bool:
        return self.chain_some

    def chain_table(self, i: Int) -> Args:
        return self.chain_words[i]

    def half_check(self) raises:
        pass

    def half_cast(self, i: Int) -> Bool:
        return False

    def half_round(self, i: Int) -> Bool:
        return False

    def half_final(self) -> Bool:
        return False

    def half_ranges(self) -> Int:
        return 0

    def half_range_offset(self, j: Int) -> Int:
        return 0

    def half_range_count(self, j: Int) -> Int:
        return 0

    # lane mixed-precision: the trait's AMP accessors; set_stop is the field store the fit made before (inlined)
    comptime AMP: Bool = False

    @always_inline
    def set_stop(mut self, stop: Int):
        self.stop = stop

    def amp_kind(self) -> Int:
        return 0

    def amp_compute(self, i: Int) -> Bool:
        return False

    def amp_cell(self) -> Int:
        return 0

    def amp_setup(mut self, kind: Int, cell: Int, plan: Int):
        pass

    def amp_plan(self) -> Int:
        return 0

    def blocks(self) -> Int:
        return self.rt

    def set_blocks(mut self, address: Int):
        self.rt = address


# ---------------------------------------------------------------- fp16 autocast inference (lane fp16-infer-1)
# torch.autocast(dtype=torch.float16)'s op policy (torch 2.11, torch/testing/_internal/autocast_test_lists.py,
# the CUDA lists; checked against torch 2.15 include/ATen/autocast_mode.h:820-925): convolutions, transposed
# convolutions, linear / matmul and prelu run in float16 (inputs and weights cast to float16, the product
# accumulated in float32, the output float16); softmax, log_softmax, layer_norm, group_norm, softplus and the
# upsampling ops run in float32 (inputs cast up, output float32); cat / stack and the binary
# ops promote (float16 only when every input is float16); every other op runs in its input's dtype, computing in
# float32 internally and rounding its output once. A layer's class below is that policy; the plan is built once
# per call from the description (no data) and the kernels are the float32 ones, so the only new arithmetic is the
# rounding op (core/half_round.mojo, integer statements: the same words on the host and every vendor).
comptime _HC_COMPUTE = 0   # float16 compute: input cast to half, weights rounded once a call, output rounded
comptime _HC_FLOAT32 = 1   # float32 list: output float32, nothing rounded
comptime _HC_ROUND = 2     # input dtype, inexact: output rounded when the input is half
comptime _HC_EXACT = 3     # input dtype, exact (a subset, a copy or a sign test of half values): nothing rounded
comptime _HC_BRANCH = 4    # the source's dtype, nothing rounded
comptime _HC_CONCAT = 5    # promote: half when every part is half, nothing rounded (a join copies words)
comptime _HC_BINARY = 6    # promote: half when both inputs are half, output rounded then
comptime _HC_REFUSED = -1


def _half_class(k: Int) -> Int:
    """Layer code k's autocast class (the _HC_* above); _HC_REFUSED for a layer with no autocast form here.
    Called by _HalfForwardTopology only: once a layer of a half call, never by the float32 path."""
    if (k == LAYER_LINEAR or k == LAYER_CONV2D or k == LAYER_CONV1D or k == LAYER_CONV3D
            or k == LAYER_CONV_TRANSPOSE1D or k == LAYER_CONV_TRANSPOSE2D or k == LAYER_CONV_TRANSPOSE3D
            or k == LAYER_PRELU):
        return _HC_COMPUTE
    if (k == LAYER_SOFTMAX or k == LAYER_LOG_SOFTMAX or k == LAYER_LAYER_NORM or k == LAYER_GROUP_NORM
            or k == LAYER_SOFTPLUS or k == LAYER_UPSAMPLE or k == LAYER_UPSAMPLE3D):
        # UPSAMPLE (lane api-gaps-nn): upsample_nearest*, upsample_linear1d / bilinear2d / trilinear3d / bicubic2d
        # are in torch's AT_FORALL_FP32 list (torch 2.15 include/ATen/autocast_mode.h:903-914): output float32
        return _HC_FLOAT32
    if (k == LAYER_SIGMOID or k == LAYER_TANH or k == LAYER_SILU or k == LAYER_GELU or k == LAYER_LEAKY_RELU
            or k == LAYER_ELU or k == LAYER_MISH or k == LAYER_HARDSWISH or k == LAYER_HARDSIGMOID
            or k == LAYER_BATCH_NORM or k == LAYER_INSTANCE_NORM or k == LAYER_AVGPOOL1D or k == LAYER_AVGPOOL2D
            or k == LAYER_AVGPOOL3D or k == LAYER_ADAPTIVE_AVGPOOL1D or k == LAYER_ADAPTIVE_AVGPOOL2D
            or k == LAYER_ADAPTIVE_AVGPOOL3D or k == LAYER_CONSTANT_PAD):
        # CONSTANT_PAD: torch pads a half tensor with the pad value cast to half
        return _HC_ROUND
    if (k == LAYER_RELU or k == LAYER_IDENTITY or k == LAYER_DROPOUT or k == LAYER_RESHAPE or k == LAYER_FLATTEN
            or k == LAYER_PERMUTE or k == LAYER_MAXPOOL1D or k == LAYER_MAXPOOL2D or k == LAYER_MAXPOOL3D
            or k == LAYER_ADAPTIVE_MAXPOOL1D or k == LAYER_ADAPTIVE_MAXPOOL2D or k == LAYER_GLOBAL_MAXPOOL
            or k == LAYER_REFLECTION_PAD or k == LAYER_REPLICATION_PAD or k == LAYER_PIXEL_SHUFFLE
            or k == LAYER_NARROW or k == LAYER_FLIP):
        # FLIP (fp16-infer-2): one slab copy in reversed order, every word copied as it is
        return _HC_EXACT
    if k == LAYER_BRANCH:
        return _HC_BRANCH
    if k == LAYER_CONCAT:
        return _HC_CONCAT
    if k == LAYER_RESIDUAL or k == LAYER_MULTIPLY:
        return _HC_BINARY
    return _HC_REFUSED


struct _HalfForwardTopology(Movable, _ForwardTopology):
    """The fp16 autocast plan of one predict call (lane fp16-infer-1): per layer, whether it reads a binary16
    copy of a float32 input and whether its output is rounded to binary16; the parameter ranges rounded once a
    call (the float16-compute layers' weights and biases; norms keep float32 affine parameters and statistics, as
    autocast does). No activation is fused into a Linear (a fused sigmoid or tanh would act before the Linear's
    rounding point). Built from the description only, once a call; a layer with no autocast form is refused by
    half_check, before anything is uploaded."""
    comptime HALF: Bool = True
    var stop: Int
    var cast_in: List[Bool]
    var round_out: List[Bool]
    var final: Bool
    var range_offset: List[Int]
    var range_count: List[Int]
    var refusal: String

    def __init__(out self, spec: ModelSpec):
        var n = spec.n_layers()
        self.stop = n
        self.cast_in = List[Bool](length=n, fill=False)
        self.round_out = List[Bool](length=n, fill=False)
        self.final = False
        self.range_offset = List[Int]()
        self.range_count = List[Int]()
        self.refusal = String()
        # the dtype of every layer's output (the model input is float32, as a caller's float32 tensor under
        # autocast: the first float16-compute layer casts it)
        var half = List[Bool](length=n, fill=False)
        var h = False
        for i in range(n):  # driver-loop: over layers (the autocast plan, description only)
            var k = spec.kinds[i]
            var c = _half_class(k)
            var dt = h
            # p090n-blocks: a tied lm_head reads the embedding's float32 table through the fit's runtime, which
            # the autocast plan does not make: refused here, by name, before any upload (description only)
            if k == LAYER_LM_HEAD and lm_head_tie(spec.xargs, i) >= 0:
                self.refusal = ("dtype='float16': layer " + String(i) + " (lm_head tied to an embedding) has no "
                                + "float16 autocast form; predict it in float32")
                return
            if c == _HC_REFUSED:
                self.refusal = ("dtype='float16': layer " + String(i) + " (code " + String(k)
                                + ") has no float16 autocast form; the supported layers are linear, the "
                                + "convolutions and transposed convolutions, the norms, the activations, the "
                                + "pools, padding, upsampling, the shape layers, branch, concat, residual and "
                                + "multiply")
                return
            if c == _HC_COMPUTE:
                self.cast_in[i] = not h
                self.round_out[i] = True
                dt = True
                var off = spec.param_off[i]
                if off >= 0:
                    # parameters are one flat vector, layers in order: this layer's range ends at the next
                    # larger offset (or the end of the vector)
                    var end = spec.n_params
                    for j in range(n):  # driver-loop: over layers (parameter offsets, description only)
                        var o = spec.param_off[j]
                        if o > off and o < end:
                            end = o
                    if end > off:
                        self.range_offset.append(off)
                        self.range_count.append(end - off)
            elif c == _HC_FLOAT32:
                dt = False
            elif c == _HC_ROUND:
                self.round_out[i] = h
            elif c == _HC_BRANCH:
                dt = False if spec.arg0[i] == -1 else half[spec.arg0[i]]
            elif c == _HC_CONCAT:
                dt = True
                for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): metadata, no data
                    var v = spec.xargs[SPEC2_ARGS * i + j]
                    if v == CONCAT_UNUSED:
                        continue
                    if v == -1 or not half[v]:
                        dt = False
            elif c == _HC_BINARY:
                var other = False if spec.arg0[i] == -1 else half[spec.arg0[i]]
                dt = h and other
                self.round_out[i] = dt
            half[i] = dt
            h = dt
        self.final = h

    def activation(self, i: Int) -> Int:
        return 0

    def layer_stop(self) -> Int:
        return self.stop

    def chain_at(self, i: Int) -> Int:
        return 0  # (lane w1218: the autocast plan rounds between layers: no group; never called)

    def chain_any(self) -> Bool:
        return False

    def chain_table(self, i: Int) -> Args:
        return Args()

    def half_check(self) raises:
        if self.refusal.byte_length() > 0:
            raise Error(self.refusal)

    def half_cast(self, i: Int) -> Bool:
        return self.cast_in[i]

    def half_round(self, i: Int) -> Bool:
        return self.round_out[i]

    def half_final(self) -> Bool:
        return self.final

    def half_ranges(self) -> Int:
        return len(self.range_offset)

    def half_range_offset(self, j: Int) -> Int:
        return self.range_offset[j]

    def half_range_count(self, j: Int) -> Int:
        return self.range_count[j]

    # p090n-blocks: the autocast plan has no block kind (half_check refuses codes without an autocast class) and
    # no runtime
    def blocks(self) -> Int:
        return 0

    def set_blocks(mut self, address: Int):
        pass

    # lane mixed-precision: inference's plan is not the training plan
    comptime AMP: Bool = False

    def set_stop(mut self, stop: Int):
        self.stop = stop

    def amp_kind(self) -> Int:
        return 0

    def amp_compute(self, i: Int) -> Bool:
        return False

    def amp_cell(self) -> Int:
        return 0

    def amp_setup(mut self, kind: Int, cell: Int, plan: Int):
        pass

    def amp_plan(self) -> Int:
        return 0


# ---------------------------------------------------------------- mixed-precision training (lane mixed-precision)
# The autocast plan of a training forward (autograd/amp.mojo module note): the fp16-inference classes above, with
# the one difference the lane's brief sets: only a layer with a half-precision product kernel (Linear) computes in
# the autocast dtype; the other _HC_COMPUTE layers (the convolutions, prelu) and every layer the inference plan
# refuses run in float32 (autocast's treatment of an op it does not cast to lower precision: its half inputs read as
# float32, its output float32). Nothing is refused. Built once a fit from the description (no data).
struct _AmpTrainTopology(Movable, _ForwardTopology):
    comptime HALF: Bool = True
    comptime AMP: Bool = True
    var stop: Int
    var rt: Int
    var kind: Int
    var cell: Int
    var cast_in: List[Bool]
    var round_out: List[Bool]
    var compute: List[Bool]
    var final: Bool
    #: lane mixed-precision2: the fit's AmpHalfPlan (autograd/amp_half.mojo), 0 when no Linear runs on the half kernels
    var plan: Int

    def __init__(out self, spec: ModelSpec):
        var n = spec.n_layers()
        self.stop = n
        self.rt = 0
        self.kind = 0
        self.cell = 0
        self.plan = 0
        self.cast_in = List[Bool](length=n, fill=False)
        self.round_out = List[Bool](length=n, fill=False)
        self.compute = List[Bool](length=n, fill=False)
        self.final = False
        var half = List[Bool](length=n, fill=False)
        var h = False
        for i in range(n):  # driver-loop: over layers (the autocast plan, description only)
            var k = spec.kinds[i]
            var c = _half_class(k)
            if c == _HC_COMPUTE and k != LAYER_LINEAR:
                c = _HC_FLOAT32
            if c == _HC_REFUSED:
                c = _HC_FLOAT32
            var dt = h
            if c == _HC_COMPUTE:
                self.cast_in[i] = not h
                self.round_out[i] = True
                self.compute[i] = True
                dt = True
            elif c == _HC_FLOAT32:
                dt = False
            elif c == _HC_ROUND:
                self.round_out[i] = h
            elif c == _HC_BRANCH:
                dt = False if spec.arg0[i] == -1 else half[spec.arg0[i]]
            elif c == _HC_CONCAT:
                dt = True
                for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): metadata, no data
                    var v = spec.xargs[SPEC2_ARGS * i + j]
                    if v == CONCAT_UNUSED:
                        continue
                    if v == -1 or not half[v]:
                        dt = False
            elif c == _HC_BINARY:
                var other = False if spec.arg0[i] == -1 else half[spec.arg0[i]]
                dt = h and other
                self.round_out[i] = dt
            half[i] = dt
            h = dt
        self.final = h

    def amp_setup(mut self, kind: Int, cell: Int, plan: Int):
        """autocast's dtype and the scaler's cell. With autocast off (a scaler alone, torch's GradScaler over a
        float32 model) the plan casts nothing. Lane mixed-precision2: a half Linear of `plan` (amp_half_takes)
        casts its own input and rounds its own output (and its fused ReLU's) inside its node, so the cast nodes of
        those layers are dropped here."""
        self.kind = kind
        self.cell = cell
        self.plan = plan
        if kind == AMP_OFF:
            for i in range(len(self.cast_in)):  # driver-loop: over layers (once a fit)
                self.cast_in[i] = False
                self.round_out[i] = False
                self.compute[i] = False
            self.final = False
            self.plan = 0
            return
        if plan != 0:
            for i in range(len(self.cast_in)):  # driver-loop: over layers (once a fit)
                if amp_half_takes(plan, i):
                    self.cast_in[i] = False
                    self.round_out[i] = False
                    if amp_half_fuses(plan, i):
                        self.round_out[i + 1] = False

    def amp_plan(self) -> Int:
        return self.plan

    def activation(self, i: Int) -> Int:
        # no activation is fused into a Linear: the Linear's rounding point comes before it
        return 0

    def layer_stop(self) -> Int:
        return self.stop

    def chain_at(self, i: Int) -> Int:
        return 0  # (lane w1218: as the autocast plan's: no group; never called)

    def chain_any(self) -> Bool:
        return False

    def chain_table(self, i: Int) -> Args:
        return Args()

    def set_stop(mut self, stop: Int):
        self.stop = stop

    def half_check(self) raises:
        pass

    def half_cast(self, i: Int) -> Bool:
        return self.cast_in[i]

    def half_round(self, i: Int) -> Bool:
        return self.round_out[i]

    def half_final(self) -> Bool:
        return self.final

    def half_ranges(self) -> Int:
        return 0

    def half_range_offset(self, j: Int) -> Int:
        return 0

    def half_range_count(self, j: Int) -> Int:
        return 0

    def blocks(self) -> Int:
        return self.rt

    def set_blocks(mut self, address: Int):
        self.rt = address

    def amp_kind(self) -> Int:
        return self.kind

    def amp_compute(self, i: Int) -> Bool:
        return self.compute[i]

    def amp_cell(self) -> Int:
        return self.cell


def _half_round_into[E: Exec](mut ex: E, src: FP, dst: FP, n: Int) raises:
    """dst[0..n) = src rounded to binary16 (OP_AGM_ROUND_HALF; dst may be src): one launch, parallel over the
    elements, on the executor."""
    var a = Args()
    a.p0 = src
    a.p1 = dst
    ex.launch[OP_AGM_ROUND_HALF](a, n)


def model_half_round_params[E: Exec, T: _ForwardTopology](mut ex: E, P: FP, topology: T) raises:
    """fp16-infer-2: the float16-compute layers' weights and biases of executor block P rounded to binary16 in
    place, one launch a layer (the plan's parameter ranges). Norms keep float32 affine parameters and statistics."""
    for j in range(topology.half_ranges()):  # driver-loop: over the float16-compute layers' parameter ranges
        var at = P.unsafe_offset(topology.half_range_offset(j))
        _half_round_into(ex, at, at, topology.half_range_count(j))


def model_half_params_build[E: Exec](mut ex: E, spec: ModelSpec, P: FP) raises:
    """fp16-infer-2: executor block P (spec.n_params floats, a copy of the fitted parameters) made the float16
    weights the fp16 autocast plan of `spec` predicts with: the device-resident block's one rounding, at the first
    float16 predict of a model (sequence/model_resident_device.mojo). Refuses a model with no float16 form, with
    the words predict gives."""
    var topology = _HalfForwardTopology(spec)
    topology.half_check()
    model_half_round_params(ex, P, topology)


def _half_cast_copy[E: Exec](mut tape: Tape, mut ex: E, h: Tensor) raises -> Tensor:
    """A binary16 copy of float32 tensor h, same shape, in tape storage (until the tape's next reset): the cast
    autocast applies to a float16-compute layer's float32 input. The source keeps its float32 words (another
    layer may read it as float32)."""
    var src = tape.value_of(ex, h)
    var shape = tape.shape_of(h)
    var n = tape.rows(h) * tape.cols(h)
    var buf = tape.reserve(ex, n)
    _half_round_into(ex, src, buf, n)
    return tape.variable_nd(ex, buf, shape, False)


def _half_round_inplace[E: Exec](mut tape: Tape, mut ex: E, h: Tensor) raises:
    """Round layer output h to binary16 in place. Only a half output is rounded, and a layer whose output could
    share storage with its input (a view) reads a half input, whose rounding is the identity: no float32 word
    another layer reads ever changes."""
    var p = tape.value_of(ex, h)
    _half_round_into(ex, p, p, tape.rows(h) * tape.cols(h))


def _amp_linear_params[E: Exec, T: _ForwardTopology](
    mut tape: Tape, mut ex: E, topology: T, i: Int, mut w: Tensor, mut bias: Optional[Tensor],
) raises:
    """lane mixed-precision (reached only under `comptime if T.AMP`): a half Linear's weight and bias read as
    autocast casts, made once a forward (cast nodes: their gradients are rounded to the dtype, then accumulated
    into the float32 master gradient). Norms and every float32 layer keep their float32 parameters."""
    if not topology.amp_compute(i):
        return
    var kind = topology.amp_kind()
    w = amp_cast(tape, ex, w, kind)
    if bias:
        var b = bias.value()
        bias = Optional[Tensor](amp_cast(tape, ex, b, kind))


def _amp_read_by_other(spec: ModelSpec, j: Int, nxt: Int) -> Bool:
    """lane mixed-precision2: whether a layer other than `nxt` (the layer that reads layer j's output as its input)
    reads layer j's output: a residual, branch or multiply source, a concat part, a block's or an attention's
    memory. Description only, once a fit."""
    for q in range(j + 1, spec.n_layers()):  # driver-loop: over layers (the half plan, once a fit)
        if q == nxt:
            continue
        var kq = spec.kinds[q]
        if (kq == LAYER_RESIDUAL or kq == LAYER_BRANCH or kq == LAYER_MULTIPLY) and spec.arg0[q] == j:
            return True
        if spec.version == SPEC2_VERSION:
            if kq == LAYER_CONCAT:
                for s in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): metadata, no data
                    if spec.xargs[SPEC2_ARGS * q + s] == j:
                        return True
            if is_block(kq) and block_reads(kq, spec.xargs, q, j):
                return True
            if nn_attention_is(kq) and nn_attention_source(kq, spec.xargs, q) == j:
                return True
    return False


def _amp_cells(spec: ModelSpec, i: Int, output: Bool) -> Int:
    """Values of layer i's input (or output) per sample: the per-sample shape's count (version 2), else the width."""
    if spec.version != SPEC2_VERSION:
        return spec.arg0[i] if output else spec.in_width[i]
    var s = spec.out_shape[i] if output else spec.in_shape[i]
    var c = 1
    for d in range(s.ndim):  # small-loop(ndim: the sample rank, at most 7): shape metadata, no data
        c *= s.d[d]
    return c


def _amp_half_open_plan[E: Exec](mut plan: AmpHalfPlan, mut ex: E, spec: ModelSpec, stop: Int, kind: Int,
                                 rows: Int, session: Int = 0) raises:
    """lane mixed-precision2: the fit's half plan from the description (autograd/amp_half.mojo THE PLAN), once a
    fit, for batches of at most `rows` rows. Every Linear before `stop` runs on the half kernels; it fuses the ReLU
    after it when nothing else reads its own output; its output is a 16-bit image when the layer after it (after the
    fused ReLU) is a half Linear and nothing else reads that output (the model's last output never is). A no-op
    without the half kernels (amp_half_open). amp-fix: `session` (a device training session's AmpSession, 0 for
    every fit) keeps the buffers between steps."""
    comptime if E.IS_DEVICE and AMP_HALF_KERNELS:
        if not amp_half_kind_here(kind):
            return
        # care-neural (2026-12-08): a session step reuses the lists an earlier step of the session built for the same
        # kind, stop and rows (lent by swap; the description is fixed within a session): no build, no reader walk
        if amp_half_open_kept(plan, ex, session, kind, stop, rows):
            return
        var n = spec.n_layers()
        var use = List[Bool](length=n, fill=False)
        var relu = List[Bool](length=n, fill=False)
        var out_half = List[Bool](length=n, fill=False)
        var in_half = List[Bool](length=n, fill=False)
        var poff = List[Int](length=n, fill=0)
        var fi = List[Int](length=n, fill=0)
        var fo = List[Int](length=n, fill=0)
        for i in range(min(n, stop)):  # driver-loop: over layers (the half plan, once a fit)
            if spec.kinds[i] == LAYER_LINEAR:
                use[i] = True
                poff[i] = spec.param_off[i]
                fi[i] = spec.in_width[i]
                fo[i] = spec.arg0[i]
        var out_cells = 0
        var half_cells = 0
        var in_cells = 0
        for i in range(min(n, stop)):  # driver-loop: over layers (the half plan, once a fit)
            if not use[i]:
                continue
            var last = i
            if i + 1 < stop and spec.kinds[i + 1] == LAYER_RELU and not _amp_read_by_other(spec, i, i + 1):
                relu[i] = True
                last = i + 1
            var nxt = last + 1
            if nxt < stop and use[nxt] and not _amp_read_by_other(spec, last, nxt):
                out_half[i] = True
                in_half[nxt] = True
                half_cells = max(half_cells, rows * _amp_cells(spec, i, True))
            out_cells = max(out_cells, rows * _amp_cells(spec, i, True))
            in_cells = max(in_cells, rows * _amp_cells(spec, i, False))
        amp_half_open(plan, ex, kind, use^, relu^, out_half^, in_half^, poff^, fi^, fo^, out_cells, half_cells,
                      in_cells, session)
        amp_half_plan_key(session, kind, stop, rows)  # care-neural: kept at amp_half_close for the next step


def _model_forward_prepared[E: Exec, T: _ForwardTopology](
    mut tape: Tape, mut ex: E, spec: ModelSpec, P: FP, Gr: FP, x: Tensor, train: Bool,
    seed: UInt64, step: Int, topology: T, lengths: Optional[FP] = None,
) raises -> Tensor:
    if spec.version == SPEC2_VERSION:
        return _model_forward_v2(tape, ex, spec, P, Gr, x, train, seed, step, topology, lengths)
    var outs = List[Tensor]()
    var h = x
    var i = 0
    # the step's first random stream; each layer that may draw takes the next (`ModelSpec.draws`; inference draws nothing)
    var draw = step * spec.draws
    # audit w1251a: whether this call's topology holds any group of elementwise layers, read ONCE a forward (False in a
    # build without the chain's kernels and for the fp16 plans: the loop's test is then compiled out)
    var groups = False
    comptime if MODEL_CHAIN and not T.HALF:
        groups = topology.chain_any()
    while i < spec.n_layers():  # driver-loop: over layers
        var k = spec.kinds[i]
        comptime if MODEL_CHAIN and not T.HALF:
            # lane w1218 (THE SEQUENTIAL'S CHAIN; the note above MODEL_CHAIN): a group of elementwise layers that starts
            # here is one launch where no gradient flows: the layers before its last leave no value (the plan made sure
            # none is read), each takes the group's answer as its entry, and the last falls to the loop's own tail.
            # (Lane w1223: in a fit's forward too, where no gradient flows to it: an elementwise layer is the same in
            # training. A group ON a gradient's way stays its layers here: this version's backward is handed
            # NeuralRules, which has no rule for the chain's node; the version-2 forward records it.)
            if (groups and topology.chain_at(i) > 0 and i + topology.chain_at(i) <= topology.layer_stop()
                    and not tape.requires_grad(h)):
                var grouped = topology.chain_at(i)
                h = _chain_group(tape, ex, h, topology.chain_table(i))
                for g in range(grouped - 1):  # small-loop(a group's layers: at most six)
                    outs.append(h)
                i += grouped - 1
                k = _LAYER_IN_CHAIN
        comptime if T.HALF:
            # fp16-infer-1: a float16-compute layer's float32 input is read as a binary16 copy
            if topology.half_cast(i):
                comptime if T.AMP:
                    # lane mixed-precision: the training cast is a tape node (its gradient is rounded)
                    h = amp_cast(tape, ex, h, topology.amp_kind())
                else:
                    h = _half_cast_copy(tape, ex, h)
        if k == LAYER_LINEAR:
            var fi = spec.in_width[i]
            var fo = spec.arg0[i]
            var off = spec.param_off[i]
            var w = _param(tape, ex, P, Gr, off, fi, fo, train)
            var bias: Optional[Tensor] = None
            if spec.arg1[i] == 1:
                bias = Optional[Tensor](_param(tape, ex, P, Gr, off + fi * fo, 1, fo, train))
            var amp_done = False
            comptime if T.AMP:
                if amp_half_takes(topology.amp_plan(), i):
                    # lane mixed-precision2: the half-precision product with 16-bit operands (autograd/amp_half.mojo)
                    h = amp_half_linear(tape, ex, topology.amp_plan(), i, h, w, bias)
                    amp_done = True
                    if amp_half_fuses(topology.amp_plan(), i):
                        outs.append(h)  # the ReLU layer i + 1 rode in the node
                        i += 1
                else:
                    _amp_linear_params(tape, ex, topology, i, w, bias)
            if not amp_done:
                var act = topology.activation(i)
                h = tape.linear(ex, h, w, bias, act)
                if act != 0:
                    # the activation layer i + 1 rode in this node; layer i's
                    # own (pre-activation) output is referenced by no layer
                    outs.append(h)
                    i += 1
        elif k == LAYER_RELU:
            h = tape.relu(ex, h)
        elif k == LAYER_SIGMOID:
            h = tape.sigmoid(ex, h)
        elif k == LAYER_TANH:
            h = tape.tanh(ex, h)
        elif k == LAYER_SOFTMAX:
            h = tape.softmax(ex, h)
        elif k == LAYER_LAYER_NORM:
            var d = spec.in_width[i]
            var off = spec.param_off[i]
            var weight = _param(tape, ex, P, Gr, off, 1, d, train)
            var bias = _param(tape, ex, P, Gr, off + d, 1, d, train)
            h = layer_norm(tape, ex, h, weight, bias, spec.farg[i])
        elif k == LAYER_DROPOUT:
            if train and spec.farg[i] > Float32(0):
                comptime if HAS_DROPOUT:
                    # depends on lane ag-data (Tape.dropout): one mask per
                    # (seed, step, order among the layers that draw), the same on every vendor
                    h = tape.dropout(ex, h, spec.farg[i], seed, draw)
                else:
                    raise Error("model fit: Dropout is not available in this build")
            draw += 1
        elif k == LAYER_RESIDUAL:
            var src = x if spec.arg0[i] == -1 else outs[spec.arg0[i]]
            h = tape.add(ex, h, src)
        comptime if T.HALF:
            # fp16-infer-1: the layer's one rounding point (the half plan fuses no activation, so i is layer i)
            if topology.half_round(i):
                comptime if T.AMP:
                    h = amp_cast(tape, ex, h, topology.amp_kind())  # lane mixed-precision: a cast node
                else:
                    _half_round_inplace(tape, ex, h)
        outs.append(h)
        i += 1
    return h


def _model_forward_v2[E: Exec, T: _ForwardTopology](
    mut tape: Tape, mut ex: E, spec: ModelSpec, P: FP, Gr: FP, x: Tensor, train: Bool,
    seed: UInt64, step: Int, topology: T, lengths: Optional[FP] = None,
) raises -> Tensor:
    """model_forward of a version-2 description: x is the (B, n_inputs)
    batch, viewed as (B,) + the per-sample shape (free). Each layer's output
    is held in its recorded shape (a free view when the op records only the
    matrix view). Linear, the activations, LayerNorm and Dropout act on the
    last axis through the matrix view (their 2-D words); reshape and
    flatten are views, permute a strided view, conv2d and the pools the
    conv lane's rank-4 ops (autograd/rankn_conv.mojo)."""
    var B = tape.rows(x)
    var x0 = rn_as_shape(tape, ex, x, rn_with_batch(B, spec.sample, "model"))
    var outs = List[Tensor]()
    var h = x0
    var i = 0
    var draw = step * spec.draws  # (as `_model_forward_prepared`)
    var groups = False  # (audit w1251a: as `_model_forward_prepared`: read once a forward)
    comptime if MODEL_CHAIN and not T.HALF:
        groups = topology.chain_any()
    while i < topology.layer_stop():  # driver-loop: over layers
        var k = spec.kinds[i]
        comptime if MODEL_CHAIN and not T.HALF:
            # lane w1218 (THE SEQUENTIAL'S CHAIN): as `_model_forward_prepared`'s; the group's answer has the value's
            # own shape, which is every layer's of the group (the tail's view of the last layer's shape is free).
            # Lane w1223 (THE GROUP IN TRAINING): where a gradient flows to the group's entry the launch is recorded
            # as the chain's node (`_chain_group`), in a build with the chain's backward; without it such a group
            # stays its layers
            if (groups and topology.chain_at(i) > 0 and i + topology.chain_at(i) <= topology.layer_stop()
                    and (MODEL_CHAIN_TRAIN or not tape.requires_grad(h))):
                var grouped = topology.chain_at(i)
                h = _chain_group(tape, ex, h, topology.chain_table(i))
                for g in range(grouped - 1):  # small-loop(a group's layers: at most six)
                    outs.append(h)
                i += grouped - 1
                k = _LAYER_IN_CHAIN
        var xa = SPEC2_ARGS * i
        comptime if T.HALF:
            # fp16-infer-1: a float16-compute layer's float32 input is read as a binary16 copy
            if topology.half_cast(i):
                comptime if T.AMP:
                    # lane mixed-precision: the training cast is a tape node (its gradient is rounded)
                    h = amp_cast(tape, ex, h, topology.amp_kind())
                else:
                    h = _half_cast_copy(tape, ex, h)
        if k == LAYER_LINEAR:
            var fi = spec.in_width[i]
            var fo = spec.arg0[i]
            var off = spec.param_off[i]
            var w = _param(tape, ex, P, Gr, off, fi, fo, train)
            var bias: Optional[Tensor] = None
            if spec.arg1[i] == 1:
                bias = Optional[Tensor](_param(tape, ex, P, Gr, off + fi * fo, 1, fo, train))
            var amp_done = False
            comptime if T.AMP:
                if amp_half_takes(topology.amp_plan(), i):
                    # lane mixed-precision2: the half-precision product with 16-bit operands (autograd/amp_half.mojo)
                    h = amp_half_linear(tape, ex, topology.amp_plan(), i, h, w, bias)
                    h = rn_as_shape(tape, ex, h, rn_with_batch(B, spec.out_shape[i], "model"))
                    amp_done = True
                    if amp_half_fuses(topology.amp_plan(), i):
                        outs.append(h)  # the ReLU layer i + 1 rode in the node
                        i += 1
                else:
                    _amp_linear_params(tape, ex, topology, i, w, bias)
            if not amp_done:
                var act = topology.activation(i)
                h = tape.linear(ex, h, w, bias, act)
                h = rn_as_shape(tape, ex, h, rn_with_batch(B, spec.out_shape[i], "model"))
                if act != 0:
                    outs.append(h)
                    i += 1
        elif k == LAYER_RELU:
            h = tape.relu(ex, h)
        elif k == LAYER_SIGMOID:
            h = tape.sigmoid(ex, h)
        elif k == LAYER_TANH:
            h = tape.tanh(ex, h)
        elif k == LAYER_SOFTMAX:
            h = tape.softmax(ex, h)
        elif k == LAYER_LAYER_NORM:
            var d = spec.in_width[i]
            var off = spec.param_off[i]
            var weight = _param(tape, ex, P, Gr, off, 1, d, train)
            var lbias = zero_bias(tape, ex, d, train) if ln_bare(spec, i) else _param(tape, ex, P, Gr, off + d, 1, d,
                                                                                      train)
            h = layer_norm(tape, ex, h, weight, lbias, spec.farg[i])
        elif k == LAYER_DROPOUT:
            if train and spec.farg[i] > Float32(0):
                comptime if HAS_DROPOUT:
                    h = tape.dropout(ex, h, spec.farg[i], seed, draw)
                else:
                    raise Error("model fit: Dropout is not available in this build")
            draw += 1
        elif k == LAYER_RESIDUAL:
            var src = x0 if spec.arg0[i] == -1 else outs[spec.arg0[i]]
            h = tape.add(ex, h, src)
        elif k == LAYER_RESHAPE or k == LAYER_FLATTEN:
            h = tape.view_nd(ex, h, rn_with_batch(B, spec.out_shape[i], "model"))
        elif k == LAYER_PERMUTE:
            var axes = List[Int]()
            axes.append(0)
            for j in range(spec.in_shape[i].ndim):  # small-loop(ndim: the sample rank, at most 7): shape metadata, no data
                axes.append(spec.xargs[xa + j] + 1)
            h = tape.permute(ex, h, axes)
        elif k == LAYER_CONV2D:
            var oc = spec.arg0[i]
            var ks = spec.arg1[i]
            var c = conv_in_per_group(spec, i)
            var groups = conv_groups(spec, i)
            var off = spec.param_off[i]
            var wd = List[Int]()
            wd.append(oc)
            wd.append(c)
            wd.append(ks)
            wd.append(ks)
            var w2 = _param(tape, ex, P, Gr, off, oc, c * ks * ks, train)
            var w4 = tape.view_nd(ex, w2, rn_shape(wd, "model"))
            if spec.xargs[xa + 4] == 1:
                var bd = List[Int]()
                bd.append(oc)
                var b2 = _param(tape, ex, P, Gr, off + oc * c * ks * ks, 1, oc, train)
                var b1 = tape.view_nd(ex, b2, rn_shape(bd, "model"))
                h = rankn_conv2d(tape, ex, h, w4, Optional[Tensor](b1), spec.xargs[xa + 2], spec.xargs[xa + 3],
                                 groups, conv_dilation(spec, i))
            else:
                h = rankn_conv2d(tape, ex, h, w4, None, spec.xargs[xa + 2], spec.xargs[xa + 3], groups,
                                 conv_dilation(spec, i))
        elif k == LAYER_MAXPOOL2D:
            h = rankn_max_pool2d(tape, ex, h, spec.arg0[i], spec.arg1[i])
        elif k == LAYER_AVGPOOL2D:
            h = rankn_avg_pool2d(tape, ex, h, spec.arg0[i], spec.arg1[i])
        elif k == LAYER_CONV1D:
            var oc = spec.arg0[i]
            var ks = spec.arg1[i]
            var c = conv_in_per_group(spec, i)
            var groups = conv_groups(spec, i)
            var off = spec.param_off[i]
            var wd = List[Int]()
            wd.append(oc)
            wd.append(c)
            wd.append(ks)
            var w2 = _param(tape, ex, P, Gr, off, oc, c * ks, train)
            var w3 = tape.view_nd(ex, w2, rn_shape(wd, "model"))
            if spec.xargs[xa + 4] == 1:
                var bd = List[Int]()
                bd.append(oc)
                var b2 = _param(tape, ex, P, Gr, off + oc * c * ks, 1, oc, train)
                var b1 = tape.view_nd(ex, b2, rn_shape(bd, "model"))
                h = rankn_conv1d(tape, ex, h, w3, Optional[Tensor](b1), spec.xargs[xa + 2], spec.xargs[xa + 3],
                                 groups, conv_dilation(spec, i))
            else:
                h = rankn_conv1d(tape, ex, h, w3, None, spec.xargs[xa + 2], spec.xargs[xa + 3], groups,
                                 conv_dilation(spec, i))
        elif k == LAYER_MAXPOOL1D:
            h = rankn_max_pool1d(tape, ex, h, spec.arg0[i], spec.arg1[i], spec.xargs[xa + 2])
        elif k == LAYER_AVGPOOL1D:
            h = rankn_avg_pool1d(tape, ex, h, spec.arg0[i], spec.arg1[i], spec.xargs[xa + 2])
        elif k == LAYER_ADAPTIVE_AVGPOOL1D:
            var length = spec.in_shape[i].d[1]
            if spec.arg0[i] == 1:
                # the global mean of each (sample, channel) row: one blocked fold over the length
                # (the (B C, L) matrix view), parallel over rows and blocks
                h = tape.mean(ex, h, 1)
            elif length % spec.arg0[i] != 0:
                # lane w716a: PyTorch's windows floor(o L / S) .. ceil((o + 1) L / S), which may overlap (the adaptive
                # bodies the 2-D layer and the session's operation run: the windows' bounds are the kernel's, from
                # one descriptor of six words). An output that divides the length pays this one remainder a forward
                h = nn_adaptive_avg_pool1d(tape, ex, h, spec.arg0[i])
            else:
                # output_size divides the length: equal windows, an average pool
                var win = length // spec.arg0[i]
                h = rankn_avg_pool1d(tape, ex, h, win, win, 0)
        elif k == LAYER_BRANCH:
            h = x0 if spec.arg0[i] == -1 else outs[spec.arg0[i]]
        elif k == LAYER_CONCAT:
            var parts = List[Tensor]()
            for j in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): tensor handles, no data
                var v = spec.xargs[xa + j]
                if v == CONCAT_UNUSED:
                    continue
                parts.append(x0 if v == -1 else outs[v])
            # the sample's axis f (0: the first axis, the channels), after the batch axis
            h = rankn_concat(tape, ex, parts, Int(spec.farg[i]) + 1)
        # nn-attention begin
        elif nn_attention_is(k):
            var msrc = nn_attention_source(k, spec.xargs, i)
            var mem = h if msrc == NN_MHA_SELF else (x0 if msrc == -1 else outs[msrc])
            h = nn_attention_forward(tape, ex, k, spec.xargs, i, spec.farg[i], spec.in_shape[i], P, Gr,
                                     spec.param_off[i], h, mem, train, seed, draw, lengths)
            draw += 1
        # nn-attention end
        elif is_block(k):
            var other: Optional[Tensor] = None
            if k == LAYER_MULTIPLY:
                other = Optional[Tensor](x0 if spec.arg0[i] == -1 else outs[spec.arg0[i]])
            h = block_forward(tape, ex, k, spec.xargs, i, spec.farg[i], spec.in_shape[i], P, Gr,
                              spec.param_off[i], h, other, train, lengths, topology.blocks())
        h = rn_as_shape(tape, ex, h, rn_with_batch(B, spec.out_shape[i], "model"))
        comptime if T.HALF:
            # fp16-infer-1: the layer's one rounding point (the half plan fuses no activation, so i is layer i)
            if topology.half_round(i):
                comptime if T.AMP:
                    h = amp_cast(tape, ex, h, topology.amp_kind())  # lane mixed-precision: a cast node
                else:
                    _half_round_inplace(tape, ex, h)
        outs.append(h)
        i += 1
    # the (B, outputs) result is read densely by the loss and the prediction copy
    tape.materialize(ex, h)
    return h


def _model_step_record(spec: ModelSpec) -> StepRecord:
    """THE STEP RECORD of a Sequential's layers (lane w1223; autograd/program_step_record.mojo `StepRecord`: the one
    description of a step that every pass reads; for a captured Program autograd/program_optimize.mojo `step_record`
    makes it from the operations' declarations, here it is made from the model's own description). Values: 0 the
    batch, 1 + i layer i's output; nodes: the layers.

      last[v]     the last layer that reads the value: the layer after it (every layer reads the value before it), a
                  residual or a branch that names it, a block that reads it (`block_reads`: a multiply, an attention's
                  key source), a concatenation that joins it (the readers `_absorbed_activation` looks for; lane
                  w1218's `_output_read_later` walked them once a layer of a group: this is its one walk); the layer
                  count for the model's answer
      flows[v]    True: a superset, as the record's contract allows (a model trains every parameter it holds, and a
                  caller may ask the gradient of the batch); which value a gradient does flow through at a run is the
                  tape's own word (`Tape.requires_grad`), read where a group is launched
      written[v]  False: no layer writes a layer's output in place
      provable    False: nothing is said of what a layer keeps, so no storage is planned from this record (`fate`
                  stays STEP_RETAIN): it is read for the groups alone
    Host words over the description, once a call that makes a topology, in a build with the experiment's define."""
    var n = spec.n_layers()
    var record = StepRecord(1, n, 0)
    record.last[0] = 0
    record.flows[0] = True
    for i in range(n):  # driver-loop: over layers (description metadata)
        record.last[1 + i] = i
        record.flows[1 + i] = True
    for j in range(n):  # driver-loop: over layers: what each one reads
        var kj = spec.kinds[j]
        record.last[j] = max(record.last[j], j)  # (the value before it: the batch, or layer j - 1's output)
        if kj == LAYER_RESIDUAL or kj == LAYER_BRANCH:
            var named = spec.arg0[j]
            if named < j:
                var at = 0 if named < 0 else 1 + named
                record.last[at] = max(record.last[at], j)
        if is_block(kj):
            for i in range(j):  # driver-loop: over the layers before it (description metadata)
                if block_reads(kj, spec.xargs, j, i):
                    record.last[1 + i] = max(record.last[1 + i], j)
        if kj == LAYER_CONCAT:
            for q in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): metadata, no data
                var joined = spec.xargs[SPEC2_ARGS * j + q]
                if joined >= 0 and joined < j:
                    record.last[1 + joined] = max(record.last[1 + joined], j)
    if n > 0:
        record.last[n] = n  # (the model's answer: to the step's end)
    return record^


def _layer_chain_word(spec: ModelSpec, i: Int) -> Int:
    """Lane w1218 (THE SEQUENTIAL'S CHAIN): the step word layer i DECLARES when it is one elementwise map
    (autograd/import_ops.mojo `chain_step_word`), or -1. ReLU, Sigmoid and Tanh: the forward's `Tape.relu`,
    `Tape.sigmoid`, `Tape.tanh` are one OP_AG_UNARY_FWD launch of the tape kind each: the chain's CHAIN_TAPE step of
    that kind, no float. A block layer: what autograd/model_blocks.mojo `block_chain_word` says of it."""
    var k = spec.kinds[i]
    if k == LAYER_RELU:
        return chain_step_word(CHAIN_TAPE, RELU, 0, CHAIN_AT_SAME, 0)
    if k == LAYER_SIGMOID:
        return chain_step_word(CHAIN_TAPE, SIGMOID, 0, CHAIN_AT_SAME, 0)
    if k == LAYER_TANH:
        return chain_step_word(CHAIN_TAPE, TANH, 0, CHAIN_AT_SAME, 0)
    if is_block(k):
        return block_chain_word(k, spec.xargs, i)
    return -1


def _chain_group[E: Exec](mut tape: Tape, mut ex: E, x: Tensor, table: Args) raises -> Tensor:
    """Lane w1218 (THE SEQUENTIAL'S CHAIN): the layers of one group as ONE launch of the chain's kernel on x: `table`
    holds the step count and the step words (the plan's, made once a call); this run's matrix view, x's words and the
    output's storage are bound here, as autograd/chain_api.mojo binds them for a Program's chain. The answer has x's
    shape and carries no gradient (the forward asks only where none flows). Compiled with the experiment's define."""
    comptime if MODEL_CHAIN:
        var shape = tape.shape_of(x)
        var n = shape.count()
        var a = table
        a.i1 = tape.rows(x)
        a.i2 = tape.cols(x)
        if n < 1 or a.i1 * a.i2 != n:
            raise Error("model: internal: a group of elementwise layers was handed a tensor without a matrix view")
        a.p1 = tape.value_of(ex, x)
        var output = tape.reserve(ex, n)
        a.p0 = output
        ex.launch[OP_IMP_CHAIN_FWD](a, n)
        if not tape.requires_grad(x):
            return tape.variable_nd(ex, output, shape, False)
        # lane w1223 (THE GROUP IN TRAINING; the note above MODEL_CHAIN_TRAIN): a gradient flows to x: the launch is
        # recorded as the chain's node over its one operand, with the words autograd/chain_api.mojo `_chain_answer`
        # keeps for a Program's chain: the launch's own (the step words, the matrix view, x's words in slot 1), the
        # operands that want a gradient (operand 0: bit 0) and each operand's slot (operand 0: slot 1). No partials:
        # the operand has the output's shape, so its gradient is one launch and no fold.
        comptime if MODEL_CHAIN_TRAIN:
            var saved = a
            saved.p0 = dummy_ptr()
            saved.i9 = 1
            saved.i10 = 1
            return tape.custom_nd(ex, [x], output, shape, CHAIN_TAG, saved)
        else:
            raise Error("model: internal: a group of elementwise layers on a gradient's way is not in this build")
    else:
        raise Error("model: a group of elementwise layers as one launch is not in this build")


def _absorbed_activation(spec: ModelSpec, i: Int) -> Int:
    """The tape activation code (RELU, SIGMOID, TANH or SOFTMAX) of the
    activation layer right after Linear layer i, when tape.linear can take
    it into the same node; 0 when there is none or a Residual layer reads
    layer i's pre-activation output."""
    if i + 1 >= spec.n_layers():
        return 0
    for j in range(i + 1, spec.n_layers()):  # driver-loop: over layers
        var kj = spec.kinds[j]
        if (kj == LAYER_RESIDUAL or kj == LAYER_BRANCH) and spec.arg0[j] == i:
            return 0
        if is_block(kj) and block_reads(kj, spec.xargs, j, i):
            return 0
        if kj == LAYER_CONCAT:
            for q in range(SPEC2_ARGS):  # small-loop(SPEC2_ARGS: six layer arguments): metadata, no data
                if spec.xargs[SPEC2_ARGS * j + q] == i:
                    return 0
    var nk = spec.kinds[i + 1]
    if nk == LAYER_RELU:
        return RELU
    if nk == LAYER_SIGMOID:
        return SIGMOID
    if nk == LAYER_TANH:
        return TANH
    if nk == LAYER_SOFTMAX:
        return SOFTMAX
    return 0


def _fused_codes(cfg: FitConfig) -> Bool:
    """True when the batch target is the (B, 1) class codes and the loss is
    one softmax_cross_entropy node (the default build, cross_entropy on
    class codes)."""
    return cfg.loss == LOSS_CROSS_ENTROPY and cfg.target == TARGET_CODES


# lm_head (lane neural-blocks-3-lm)
def _token_ids[E: Exec](
    mut ex: E, Y: CastIn, N: Int, T: Int, dst: FP, what: String, vocab: Int, mut cfg: FitConfig,
) raises:
    """dst (N * T float values) = the int32 token ids of Y (N, T), exactly (OP_ONE_HOT's code-value form).

    ADMISSION (2026-12-16; once a fit, never per batch): the ids are searched on the executor for one outside
    [0, vocab) (the embedding's first-bad search, one two-word read-back). An id equal to compile's ignore_index (or,
    when compile gave none, torch's default -100) is ignored as torch ignores it: the head takes its masked form for
    this fit (cfg.token_ignore, autograd/lm_head_ignore.mojo), the mean over the kept tokens. Any other id outside
    the vocabulary is refused, naming its value and position, before a batch is trained: no kernel reads past the
    head's rows for it."""
    # lane verify-fix (2026-12-04): a strided int32 view (`ids[:, 1:]`, the next-token targets of a window) is read
    # through upload_cast_i32: one upload of its span and one OP_CAST_I32 launch (the same int32 words); C order stays
    # one plain upload. It was refused ("C-contiguous int32 token ids"), which bindings/mojolearn/tests/
    # test_language_model_boundary.py (a strided y equals its copy) and lanes sequence-language-model /
    # sequence-composed-state contradict. Bits unchanged.
    if Y.count() != N * T or Y.kind != CAST_KIND_SIGNED or Y.itemsize != 4:
        raise Error(what + " must be the (n_samples, " + String(T) + ") int32 token ids")
    var ids = ex.alloc(N * T)
    upload_cast_i32(ex, ids, Y, what)
    var n = N * T
    var cw = embedding_check_words(n)
    var sa = ex.alloc(cw)
    var sb = ex.alloc(cw)
    var found = embedding_first_bad(ex, ids, n, vocab, sa, sb, ids)
    if found[0] >= 0:
        var ignore = cfg.ignore_index if cfg.token_ignore else -100
        if found[1] == ignore:
            # the ignored id met: every other id must be a token
            var keep = ex.alloc(n)
            var ka = Args()
            ka.p0 = ids
            ka.p1 = keep
            ka.i2 = ignore
            ex.launch[OP_SOX_IDS_KEEP](ka, n)
            found = embedding_first_bad(ex, keep, n, vocab, sa, sb, ids)
            ex.free(keep)
            if found[0] < 0 and not cfg.token_ignore:
                cfg.token_ignore = True
                cfg.ignore_index = ignore
        if found[0] >= 0:
            ex.free(sa)
            ex.free(sb)
            ex.free(ids)
            raise Error("ValueError: " + what + ": token id " + String(found[1]) + " at position " + String(found[0])
                        + " is outside [0, " + String(vocab) + ") and is not ignore_index")
    ex.free(sa)
    ex.free(sb)
    var oh = Args()
    oh.p0 = ids
    oh.p1 = dst
    oh.i0 = 1
    oh.i1 = 1
    ex.launch[OP_ONE_HOT](oh, N * T)
    ex.free(ids)


def model_step_class_targets[E: Exec](mut ex: E, Y: CastIn, N: Int, TW: Int, target: Int, O: Int, dY: FP,
                                      ignore_on: Bool = False, ignore: Int = -100) raises:
    """A training step's classification target words (lane p090n-step): Y holds the batch's N class indices as
    C-ordered float32 values (the binding's own copy), each a whole number from 0 to classes - 1 (the model's
    outputs for cross_entropy and nll, 2 for bce_with_logits). dY receives the words the fit's codes give: the
    index values themselves for a (N, 1) target (fused cross_entropy, bce_with_logits: OP_ONE_HOT's i1 = 1 words
    are the codes as floats) and the one-hot rows for nll (OP_ONE_HOT's float-index form, i1 = 2, as a streamed
    nll fit makes them).

    Lane care-2-neural (2026-12-02): the indices are admitted on the device, in the one OP_ONE_HOT launch that
    writes these words (its i1 = 3 / 4 forms), not by a host loop over the batch's rows (docs/plans/
    GPU_PATH_HOST_LOOPS.md: a bounds check over values is a data loop). dY holds N TW + 1 zero-filled words: the
    last is the flag word an index that is not admitted is stored into. The caller queues its download before
    the existing setup `ex.sync()` of the fit loop and refuses there (model_step_class_refuse), before any batch
    is trained: the step adds no synchronization, and nothing the caller holds has changed when it refuses (a
    continuing session's buffers are first written by the batch loop).

    (lane w695) `ignore_on`: a row whose index is `ignore` (compile's ignore_index, torch's -100 by default) is no
    class: admitted as the code -1 the masked class-code cross-entropy leaves out (OP_ONE_HOT i3 / f0), never refused.
    Armed by the caller only where that masked body reads these codes (a (N, 1) target of a weighted or masked
    cross_entropy / nll); the first verify run (local-units-r9) refused identity.sequential-compile-class-weight.ignore
    "y must hold class indices from 0 to 1 ... got -100.0"."""
    if Y.count() != N or Y.kind != CAST_KIND_FLOAT or Y.itemsize != 4 or not Y.is_c_order():
        raise Error("model step: the class indices must be N C-contiguous float32 values")
    var oh = Args()
    oh.p2 = dY.unsafe_offset(N * TW)  # the flag word
    oh.i0 = TW
    oh.i2 = 2 if target == TARGET_CODE_VALUES else O
    if ignore_on and TW == 1:
        oh.i3 = 1
        oh.f0 = Float32(ignore)
    if TW == 1:
        # the values uploaded in place, then admitted and rewritten in place (each thread its own word)
        ex.upload(dY, FP(unsafe_from_address=Y.addr), N)
        oh.p0 = dY
        oh.p1 = dY
        oh.i1 = 3
        ex.launch[OP_ONE_HOT](oh, N)
        return
    var dC = ex.alloc_unfilled(N)
    ex.upload(dC, FP(unsafe_from_address=Y.addr), N)
    oh.p0 = dC
    oh.p1 = dY
    oh.i1 = 4
    ex.launch[OP_ONE_HOT](oh, N * TW)


def model_step_class_refuse(flag: Float32, target: Int, O: Int) raises:
    """The step's refusal of a class index OP_ONE_HOT's i1 = 3 / 4 form did not admit (model_step_class_targets):
    `flag` is the flag word read after the setup sync, 0 when every index was admitted."""
    if flag != Float32(0):
        var classes = 2 if target == TARGET_CODE_VALUES else O
        raise Error("ValueError: y must hold class indices from 0 to " + String(classes - 1)
                    + " (one a sample); got " + String(flag))


def _fit_loss[E: Exec](
    mut tape: Tape, mut ex: E, cfg: FitConfig, spec: ModelSpec, P: FP, Gr: FP, y_out: Tensor, target: Tensor,
    train: Bool, ctc_dims: Tuple[Int, Int], rt: Int = 0, kept_dst: Int = 0,
) raises -> Tensor:
    """The batch loss of the fit and validation loops: model_loss, or the token cross-entropy, where `y_out` is
    the final lm_head layer's input (the forward stopped before it) and the fused op is the head. `ctc_dims` is
    the ctc output's (T, C), resolved once per fit by model_ctc_dims ((0, 0) for every other loss)."""
    if cfg.loss == LOSS_TOKEN_CROSS_ENTROPY:
        var i = spec.n_layers() - 1
        return block_lm_head_loss(tape, ex, spec.xargs, i, spec.in_shape[i], P, Gr, spec.param_off[i], y_out,
                                  target, train, rt, cfg.token_ignore, cfg.ignore_index)
    # nn-losses-2 begin
    if cfg.loss == LOSS_CTC:
        return ctc_loss(tape, ex, y_out, target, ctc_dims[0], ctc_dims[1], ctc_blank_of(cfg.huber_delta), cfg.reduction,
                        ctc_zero_infinity_of(cfg.huber_delta))
    # nn-losses-2 end
    # nn-unet-2: dice and dice_ce are dispatched at the end of model_loss's code chain, past every older loss's test
    # (lane w600a: `kept_dst`, a masked or weighted cross_entropy's two curve words, `_fit_batch_backward`)
    return model_loss(tape, ex, cfg, y_out, target, kept_dst)


def model_token_loss[E: Exec](
    mut tape: Tape, mut ex: E, spec: ModelSpec, P: FP, Gr: FP, x: Tensor, codes: Tensor, train: Bool,
    seed: UInt64, step: Int, rt: Int = 0,
) raises -> Tensor:
    """The token cross-entropy of a model ending in lm_head as the fit records it: the forward stops before
    the head (`_ModelForwardTopology.stop`) and the fused head and loss run on its input. codes holds one
    class value per token, B * (the head input's rows per sample). `rt` as model_forward's (lane p090n-kinds2:
    a tied head's table and gradient buffer, the block kinds' runtime); a tied head's gradient is folded into
    its table's by the caller (BlockKindRuntime.fold_ties) after the backward."""
    var i = spec.n_layers() - 1
    if spec.version != SPEC2_VERSION or spec.kinds[i] != LAYER_LM_HEAD:
        raise Error("model: token_cross_entropy needs a model ending in an lm_head layer")
    var topology = _ModelForwardTopology(spec)
    topology.stop = i
    topology.set_blocks(rt)  # p090n-kinds2: one field store a call
    var h = _model_forward_prepared(tape, ex, spec, P, Gr, x, train, seed, step, topology)
    return block_lm_head_loss(tape, ex, spec.xargs, i, spec.in_shape[i], P, Gr, spec.param_off[i], h, codes, train,
                              rt)
# end lm_head


def model_loss[E: Exec](
    mut tape: Tape, mut ex: E, cfg: FitConfig, pred: Tensor, target: Tensor, kept_dst: Int = 0,
) raises -> Tensor:
    """The batch loss under cfg.reduction: the mean over every element (mse,
    l1, smooth_l1, huber, bce_with_logits, kl_div 'mean'), over the rows
    (cross_entropy, nll, kl_div 'batchmean'), or the sum. Every loss but
    cross_entropy is one Tape.loss_reduced node: the loss body of
    autograd/loss_ops.mojo / autograd/nn_losses.mojo folded in the leaf
    chain, one launch forward and one backward for the prediction (lane
    nn-losses: bce_with_logits and huber were compositions of up to twelve
    tape operations, a second copy of those bodies; mse was three)."""
    if cfg.loss == LOSS_CROSS_ENTROPY:
        if cfg.huber_delta < Float32(0):  # lane w1369: CrossEntropyLoss(label_smoothing=), its scalar word
            return _smoothed_cross_entropy(tape, ex, cfg, pred, target)
        if _fused_codes(cfg):
            # target holds the (B, 1) codes as float values
            if cfg.masked or len(cfg.class_weight) > 0:
                # lane w600a (merging w601a): ignore_index (its class dropped, its rows' codes -1:
                # autograd/nn_losses3.mojo nn_ignore_class_drop) and / or configure(weight=) (one weight a class of
                # classes_, the ignored label no class, so no entry to drop): THE ONE class-code cross-entropy body,
                # torch's weighted mean over the kept targets (NaN when their weights sum to 0). One length test a
                # call for every other fit; the default keeps softmax_cross_entropy (the same row body, one launch
                # fewer)
                var weighted = len(cfg.class_weight) > 0
                var wp = FP(unsafe_from_address=cfg.class_weight_dev) if weighted else dummy_ptr()
                return tape.cross_entropy_classes(ex, pred, target, 1 if cfg.reduction == REDUCTION_SUM else 0, True,
                                                  -1, weighted, wp, 0, kept_dst)
            if cfg.reduction == REDUCTION_SUM:
                return cross_entropy(tape, ex, pred, target, REDUCTION_SUM)
            return tape.softmax_cross_entropy(ex, pred, target)
        var ce = tape.cross_entropy(ex, pred, target)
        if cfg.reduction == REDUCTION_SUM:
            return tape.scale(ex, ce, Float32(tape.rows(pred)))
        return ce
    # nn-losses: the elementwise loss kind of the code. nn-unet-2: this chain was model_loss_kind (its only caller
    # was this line); it is inlined so the dice codes take its final branch, where the refusal of a code with no
    # elementwise kind was: every older loss makes the same compares in the same order as before (and no call).
    var kind: Int
    if cfg.loss == LOSS_MSE:
        kind = LS_MSE
    elif cfg.loss == LOSS_BCE_WITH_LOGITS:
        kind = LS_BCE_LOGITS
        if len(cfg.class_weight) > 0:  # lane w1369: BCEWithLogitsLoss(weight=)
            return _output_weighted_loss(tape, ex, cfg, pred, target, kind, cfg.huber_delta)
    elif cfg.loss == LOSS_HUBER:
        kind = LS_HUBER
    elif cfg.loss == LOSS_L1:
        kind = LS_MAE
    elif cfg.loss == LOSS_SMOOTH_L1:
        kind = LS_SMOOTH_L1
    elif cfg.loss == LOSS_NLL:
        kind = LS_NLL
    elif cfg.loss == LOSS_KL_DIV:
        kind = LS_KL_DIV
        if cfg.huber_delta == KL_LOG_TARGET:  # lane w1369: KLDivLoss(log_target=True), its scalar word
            return slo_kl_div_log_target(tape, ex, pred, target, cfg.reduction)
    else:
        return _seg_model_loss(tape, ex, cfg, pred, target)
    var averaged = cfg.reduction != REDUCTION_SUM
    return tape.loss_reduced(ex, pred, target, kind, cfg.huber_delta, averaged, ls_per_row(kind, cfg.reduction))


# lane w1369 begin: the loss objects' options the fused bodies have no form for, composed of the Session losses' bodies
def _smoothed_cross_entropy[E: Exec](
    mut tape: Tape, mut ex: E, cfg: FitConfig, pred: Tensor, target: Tensor,
) raises -> Tensor:
    """CrossEntropyLoss(label_smoothing=eps), eps the scalar word's negative: (1 - eps) the class loss and eps / C the
    sum over the classes, with the fit's class weights and ignored rows (codes -1, as the fused form reads them):
    autograd/ce_classes_body.mojo, the body of Session.cross_entropy(label_smoothing=)."""
    var eps = -cfg.huber_delta
    var weight: Optional[Tensor] = None
    if len(cfg.class_weight) > 0:
        weight = Optional[Tensor](_loss_weight_row(tape, ex, cfg))
    if _fused_codes(cfg):
        return slo_cross_entropy_classes(tape, ex, pred, target, False, cfg.reduction, True, -1, weight, None, eps, 0)
    return slo_soft_cross_entropy(tape, ex, pred, target, cfg.reduction, None, weight, eps)


def _loss_weight_row[E: Exec](mut tape: Tape, mut ex: E, cfg: FitConfig) raises -> Tensor:
    """The loss object's weights, uploaded once a fit, as a (1, outputs) constant."""
    return tape.variable(ex, FP(unsafe_from_address=cfg.class_weight_dev), 1, len(cfg.class_weight), False)


def _output_weighted_loss[E: Exec](
    mut tape: Tape, mut ex: E, cfg: FitConfig, pred: Tensor, target: Tensor, kind: Int, delta: Float32,
) raises -> Tensor:
    """BCELoss / BCEWithLogitsLoss / MultiLabelSoftMarginLoss with weight=, one weight an output: each element's loss
    times its output's weight, then the mean over every element or the sum (PyTorch's: the weights rescale, they do not
    normalize). MultiLabelSoftMarginLoss's sum adds each sample's mean over the classes."""
    var terms = tape.multiply(ex, tape.loss_terms(ex, pred, target, kind, delta), _loss_weight_row(tape, ex, cfg))
    if cfg.reduction != REDUCTION_SUM:
        return tape.mean(ex, terms)
    var total = tape.sum(ex, terms)
    if cfg.loss == LOSS_MULTILABEL_SOFT_MARGIN:
        return tape.scale(ex, total, identical_div(Float32(1), Float32(len(cfg.class_weight))))
    return total
# lane w1369 end


# lane p090n-optim begin
def _elem_kind_p090n(cfg: FitConfig) -> Int:
    """The elementwise kind of a loss past dice_ce (autograd/nn_losses2.mojo; multilabel_soft_margin is
    bce_with_logits' body); poisson_nll's variant is its scalar word, 0 to 3."""
    if cfg.loss == LOSS_BCE:
        return LS_BCE
    if cfg.loss == LOSS_POISSON_NLL:
        return LS_POISSON_LOG + Int(cfg.huber_delta)
    if cfg.loss == LOSS_SOFT_MARGIN:
        return LS_SOFT_MARGIN
    if cfg.loss == LOSS_MULTILABEL_SOFT_MARGIN:
        return LS_BCE_LOGITS
    return LS_HINGE_EMBEDDING
# lane p090n-optim end


# nn-unet-2 begin
def _seg_model_loss[E: Exec](
    mut tape: Tape, mut ex: E, cfg: FitConfig, pred: Tensor, target: Tensor,
) raises -> Tensor:
    """dice or dice_ce on the model's (B, C, *spatial) output (check_fit admitted the model and the target): C is
    the output's second axis, S the pixels of a sample, read from the output's rank-N shape (no spec, no data)."""
    if cfg.loss != LOSS_DICE and cfg.loss != LOSS_DICE_CE:
        # lane p090n-optim: the elementwise losses past dice_ce, where the refusal of an unknown code was (dice and
        # dice_ce make the same compares as before)
        if cfg.loss < LOSS_BCE or cfg.loss > LOSS_LAST:
            # lane p090n-loss2: multi_margin and the masked cross_entropy / nll, past every older code (this branch
            # was the refusal of an unknown code; every older loss makes the same compares as before)
            if cfg.loss > LOSS_LAST:
                if cfg.loss == LOSS_MULTI_MARGIN and len(cfg.class_weight) > 0:  # lane w1369: MultiMarginLoss(weight=)
                    return nn_multi_margin_loss(tape, ex, pred, target, cfg.huber_delta, cfg.margin_p, cfg.reduction,
                                                Optional[Tensor](_loss_weight_row(tape, ex, cfg)))
                return nn_loss3_model_loss(tape, ex, cfg.loss, cfg.reduction, cfg.huber_delta, cfg.margin_p, pred,
                                           target, cfg.class_weight_dev, len(cfg.class_weight))
            raise Error("model: loss code " + String(cfg.loss) + " is not an elementwise loss")
        var kind = _elem_kind_p090n(cfg)
        var delta = Float32(1) if kind == LS_BCE_LOGITS else cfg.huber_delta
        # lane w1369: poisson_nll's scalar word is its variant, and what its body reads is PoissonNLLLoss's eps
        if cfg.loss == LOSS_POISSON_NLL:
            delta = cfg.poisson_eps
        elif len(cfg.class_weight) > 0:
            return _output_weighted_loss(tape, ex, cfg, pred, target, kind, delta)
        var averaged = cfg.reduction != REDUCTION_SUM
        if cfg.loss == LOSS_MULTILABEL_SOFT_MARGIN and not averaged:
            # MultiLabelSoftMarginLoss sums each sample's mean over the classes: the mean over every element
            # times the rows
            var mean = tape.loss_reduced(ex, pred, target, kind, delta, True, False)
            return tape.scale(ex, mean, Float32(tape.rows(pred)))
        return tape.loss_reduced(ex, pred, target, kind, delta, averaged, False)
    var sh = tape.shape_of(pred)
    if sh.ndim < 3:
        raise Error("model fit: dice and dice_ce take (channels, height, width) logits per sample")
    var C = sh.d[1]
    var S = sh.count() // (sh.d[0] * C)
    if cfg.loss == LOSS_DICE:
        return seg_dice_loss(tape, ex, pred, target, C, S, cfg.reduction)
    return seg_dice_ce_loss(tape, ex, pred, target, C, S, cfg.reduction)
# nn-unet-2 end


# nn-losses begin


def model_curve_factor(cfg: FitConfig, rows: Int) -> Float32:
    """The factor of a batch's loss in the epoch's curve word (the curve is the words' sum over the fit's rows):
    the batch's rows for a mean, 1 for a sum (the curve is then the summed loss per sample)."""
    return Float32(1) if cfg.reduction == REDUCTION_SUM else Float32(rows)
# nn-losses end


def epoch_lr(lr: Float32, sched: Int, sched_step: Int, gamma: Float32, epoch: Int) -> Float32:
    """The learning rate of zero-based epoch `epoch` under schedule `sched`
    (SCHED_CONSTANT, SCHED_STEP: lr gamma^(epoch // sched_step),
    SCHED_EXPONENTIAL: lr gamma^epoch). A per-epoch host scalar computed in
    Mojo; model_fit and the operation session's optimizers
    (autograd/ops_api.mojo) both take it from here, so the same schedule
    gives the same word."""
    if sched == SCHED_CONSTANT:
        return lr
    var k = epoch // sched_step if sched == SCHED_STEP else epoch
    if k == 0:
        return lr
    return Float32(Float64(lr) * identical_pow64(Float64(gamma), Float64(k)))


def model_epoch_lr(cfg: FitConfig, base: Float32, epoch: Int) raises -> Float32:
    """The rate of zero-based epoch `epoch` of cfg's per-epoch schedule from the base rate `base` (cfg.lr, or a
    parameter group's own rate: one schedule scales every group, as a torch scheduler scales each group's
    initial rate). reduce_on_plateau's rate is the fit's state, not this value."""
    if cfg.sched == NN_SCHED_MULTI_STEP:
        # torch MultiStepLR: lr gamma^k, k the milestones passed (epoch_lr's exponential form at epoch k)
        return epoch_lr(base, SCHED_EXPONENTIAL, 1, cfg.sched_gamma, nn_multi_step_count(cfg.sched_args, epoch))
    if cfg.sched > NN_SCHED_MULTI_STEP and cfg.sched != NN_SCHED_PLATEAU:
        return nn_epoch_lr(cfg.sched, base, cfg.sched_args, epoch)
    return epoch_lr(base, cfg.sched, cfg.sched_step, cfg.sched_gamma, epoch)


# ---------------------------------------------------------------- resumable state
# The state a fit carries from one epoch to the next beyond the parameters
# and the two optimizer buffers: one int64 word each, floats by their bits.
# `model_fit_state` writes it at the end of every fit; with `resume` it
# starts from it, so 2 + 2 epochs give the words of 4 epochs (the epoch
# index keys the shuffle (mlp_epoch_key) and the schedule, the step counter
# keys the optimizer's bias correction and the dropout masks).
comptime FIT_STATE_WORDS = 16 + SOURCE_PART_WORDS + AMP_STATE_WORDS
comptime FS_VALID = 0     # 1 once a fit has written the state
comptime FS_EPOCH = 1      # epochs completed: the next epoch's index
comptime FS_STEP = 2       # optimizer steps completed
comptime FS_STALL = 3      # early stopping: epochs without improvement
comptime FS_BEST = 4       # early stopping: the best epoch loss (float64 bits)
comptime FS_PW1 = 5        # OptState.pw1, beta1^t (float32 bits)
comptime FS_PW2 = 6        # OptState.pw2, beta2^t (float32 bits)
comptime FS_MU = 7         # OptState.mu_prod (float32 bits)
comptime FS_OPT = 8        # the optimizer kind the buffers belong to
comptime FS_NPARAMS = 9    # the parameter count they cover
comptime FS_SEED_LO = 10   # the fit's seed, low 32 bits
comptime FS_SEED_HI = 11   # the fit's seed, high 32 bits
# lane nn-optim: reduce_on_plateau's state (autograd/nn_optim.mojo NnPlateau), kept across resume
comptime FS_PL_LR = 12     # the current rate (float64 bits; 0: not started, the compiled lr)
comptime FS_PL_BEST = 13   # the best monitored loss (float64 bits)
comptime FS_PL_BAD = 14    # epochs without improvement
comptime FS_PL_COOL = 15   # cooldown epochs left
# lane stream-fits (2026-11-25): a streamed fit's batch source part (autograd/batch_source.mojo source_part_store:
# the consumed position and the source's binding words, SOURCE_PART_WORDS words), so Sequential.save and a resume
# in a fresh process continue on the same next batch; all 0 after a fit on arrays
comptime FS_SOURCE = 16
# lane mixed-precision (2026-12-07): the GradScaler's state of a fit compiled with grad_scaler=True (autograd/amp.mojo
# AMP_STATE_WORDS: [1 once written, the scale (float32 bits), the growth tracker, the skipped optimizer steps]), so a
# resume, a train_step after a fit and a saved checkpoint continue the scale; all 0 for every other fit. With the
# scaler, FS_PW1 / FS_PW2 hold the products of the TAKEN optimizer steps (a skipped step advances neither).
comptime FS_AMP = FS_SOURCE + SOURCE_PART_WORDS
# THE ARRAY POSITION (lane dist-train, 2026-12-07). An ARRAY fit has no batch source, so its source part's present
# word (FS_SOURCE) stays 0 and `source_part_load` reads "no source" without looking further; three of the part's
# other words, all 0 after every fit before this lane (old checkpoints carry 0), hold the array fit's data position
# when a periodic checkpoint (Sequential.fit(checkpoint_every=)) is taken inside an epoch:
#   FS_ARRAY_BATCH   the next batch of epoch FS_EPOCH (0: an epoch boundary, as every state before)
#   FS_ARRAY_PART    the float32 bits of the epoch's curve words of the batches already trained (their sum)
#   FS_ARRAY_SHARDS  the logical shards the state was trained with (0: the one-batch body; information only)
# The epoch's row order is keyed by (seed, FS_EPOCH) and the dropout masks by the step counter, so a resume continues
# at batch FS_ARRAY_BATCH with no step lost or repeated; the parameters, optimizer state and every later word equal
# an uninterrupted run's bit for bit. The split epoch's loss_curve_ word adds the saved partial sum to the rest's
# blocked sum (the same rows' mean folded in two parts).
comptime FS_ARRAY_BATCH = FS_SOURCE + 2
comptime FS_ARRAY_PART = FS_SOURCE + 3
comptime FS_ARRAY_SHARDS = FS_SOURCE + 4

# lane p090n-step (2026-12-01): the parts of a stepped call (model_step_state), Sequential's public training step.
# Each is the fit's own batch body on one batch of the caller's rows, read in place:
comptime STEP_PART_STEP = 0    # train_step: forward, loss, backward and the optimizer step
comptime STEP_PART_GRADS = 1   # loss_and_grads: forward, loss and backward; the gradient goes to the caller, no step
comptime STEP_PART_APPLY = 2   # apply_gradients: the optimizer step from the caller's gradient (no batch)
# lane p090n-bytelm (2026-12-01): evaluate: the batch's loss in inference mode (the validation batch body: no dropout,
# a batch norm's running statistics), no backward and no step; nothing of the training state changes
comptime STEP_PART_EVAL = 3
# lane p090n-resident (2026-12-01): the model's training session (sequence/model_train_session_device.mojo). Two
# parts that run no model: SETTLE writes the session's parameters and optimizer buffers into the model's arrays and
# ends the session; DROP ends it without writing (the model's fields were replaced under it). The dispatch serves
# both; model_step_state refuses them.
comptime STEP_PART_SETTLE = 4
comptime STEP_PART_DROP = 5
# lane w914: loss_and_grads(input_grad=True): STEP_PART_GRADS, and the gradient of the batch's inputs (N x n_inputs) after the
# parameters' in `step_grads`
comptime STEP_PART_GRADS_X = 6
# the session words of a step request (autograd/model_descriptor.mojo FIT_SESSION_MARK) resolve to these four
# addresses, read by the stepped instance in place (`session` below): the parameters and the three optimizer buffers
comptime SESSION_P = 0
comptime SESSION_M = 1
comptime SESSION_V = 2
comptime SESSION_W = 3
# amp-fix (2026-12-08): the fifth word, the address of the session's AmpSession (autograd/amp_half.mojo: the scaler's
# cell and the half plan's buffers kept between steps, read back when the session settles), 0 for none (a request
# made without the store, the native step suite's). Only the AMP instance of the loop reads it.
comptime SESSION_A = 4
comptime SESSION_WORDS = 5
# the device buffers a session holds in the store (SESSION_P .. SESSION_W); the AmpSession is the store's host record
comptime SESSION_BUFFERS = 4

comptime IP64 = Pointer[Int64, MutUntrackedOrigin]


def _f32_word(v: Float32) -> Int64:
    return Int64(bitcast[DType.uint32](v))


def _word_f32(w: Int64) -> Float32:
    return bitcast[DType.float32](UInt32(w & Int64(0xFFFFFFFF)))


# ---------------------------------------------------------------- fit / predict
def model_fit[E: Exec](
    mut ex: E, spec: ModelSpec, cfg: FitConfig, X: CastIn, Y: CastIn, N: Int, Pio: FP, curve: FP,
    loop_words: Int = 0,
) raises -> Int:
    """`model_fit_state` from a fresh start, the optimizer state discarded.
    `loop_words`: as `model_fit_state`'s."""
    var m = List[Float32](length=spec.n_params, fill=Float32(0))
    var v = List[Float32](length=spec.n_params, fill=Float32(0))
    var w = List[Float32](length=spec.n_params if nn_opt_keeps_third(cfg.opt.kind, cfg.opt.flags) else 1,
                          fill=Float32(0))
    var st = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    var n_iter = model_fit_state(
        ex, spec, cfg, X, Y, N, Pio, curve, FP(unsafe_from_address=Int(m.unsafe_ptr())),
        FP(unsafe_from_address=Int(v.unsafe_ptr())), IP64(unsafe_from_address=Int(st.unsafe_ptr())),
        curve, False, loop_words=loop_words, Wio=Int(w.unsafe_ptr()),
    )
    _ = m^
    _ = v^
    _ = w^
    _ = st^
    return n_iter


def model_fit_state[E: Exec](
    mut ex: E, spec: ModelSpec, cfg_in: FitConfig, X: CastIn, Y: CastIn, N: Int, Pio: FP, curve: FP,
    Mio: FP, Vio: FP, St: IP64, curve_prev: FP, resume: Bool,
    validation: Optional[FitValidation] = None, codes_dev: Int = 0, lengths: Optional[FP] = None,
    target_lengths: Optional[FP] = None, loop_words: Int = 0, Wio: Int = 0, plan: Int = 0,
) raises -> Int:
    """Train the model (the loop is `_model_fit_state`, documented there).

    `plan` (lane dist-train): 0, or the address of a FitPlan (autograd/model_fit_plan.mojo): devices and logical
    shards, a periodic checkpoint. A plan, or a resume whose state stands inside an epoch (THE ARRAY POSITION), runs
    the loop's PLANNED instance; every other fit runs the instances it ran before (one compare a fit).

    nn-blocks-zerocost (2026-11-25): an optimizer with parameter groups (Sequential.compile(param_groups=),
    autograd/nn_pgseq.mojo) is decided here, once per fit, as the loop's instance: the ungrouped instance's epoch
    and batch loop is the loop as it was (no per-epoch or per-batch test).

    `Wio` (lane stream-fits): the address of the third optimizer state buffer (n_params float32, `optimizer_w_`)
    when the optimizer keeps one (autograd/nn_optim.mojo nn_opt_keeps_third: centered RMSprop), else 0."""
    if plan != 0 or (resume and St[unsafe_offset=FS_ARRAY_BATCH] != 0):
        return _dispatch_planned_fit_state[E](
            ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation, codes_dev,
            lengths, target_lengths, loop_words, Wio, plan)
    return _dispatch_fit_state[E, False](
        ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation, codes_dev,
        lengths, target_lengths, loop_words, Wio, 0, 0, 0)


def model_fit_state_source[E: Exec](
    mut ex: E, spec: ModelSpec, cfg_in: FitConfig, mut stream: BatchSource, max_steps: Int, Pio: FP, curve: FP,
    Mio: FP, Vio: FP, St: IP64, curve_prev: FP, resume: Bool, loop_words: Int, Wio: Int, source_out: Int,
    validation: Optional[FitValidation] = None, plan: Int = 0,
) raises -> Int:
    """Sequential.fit(source=) (lane stream-fits, 2026-11-25): the fit loop's STREAMED instance
    (`_model_fit_state[..., streamed=True]`), chosen once per fit like the grouped one, so a fit on arrays runs the
    instance it ran before. The batches come from `stream` (autograd/batch_source.mojo, kept by the caller and set
    at the position to train from): one loop iteration (one `loss_curve_` word, the mean loss of its rows) is the
    rest of
    the source's current epoch, at most `max_steps` batches in the whole call when > 0, and the next batch is read
    ahead after each step is queued. Every batch is padded to the model's sequence length; the lengths field masks
    the recurrent layers. The schedule's epoch is the SOURCE's epoch, so a run stopped mid-epoch and resumed rates
    every batch as the uninterrupted run does. St receives the source part (FS_SOURCE: the consumed position and the
    source's binding words) and source_out (2 int64 words) the consumed position for the handle.

    Lane stream-fits-2: `validation` (validation_data arrays, as the array fit's) is evaluated, monitored (early
    stopping with n_iter_no_change, reduce_on_plateau) and restored (restore_best_weights) at the end of every PASS
    over the source, the iteration that trains an epoch's last batch; an iteration cut by `steps` mid-pass has no
    validation word (NaN) and no decision. Monitoring starts afresh each call, as for arrays. Early stopping and
    reduce_on_plateau without validation data are refused: a pass split across calls has two partial training
    means, so the training loss is not a monitor a resume repeats. Losses: the dense ones, cross_entropy and
    bce_with_logits on a class index a record, nll (its one-hot target made on the executor from the class index,
    one launch a batch) and token_cross_entropy (each record's target row holds its token ids); ctc is refused (a
    target row holds no target length).

    `plan` (lane driver-gaps, 2026-12-08): 0, or a FitPlan with devices and logical shards
    (`Sequential.fit(source=, devices=, logical_shards=)`): the streamed PLANNED instance, chosen here once a fit
    (one compare; a source fit without devices runs the instance it ran before). Each batch the source gives rank 0
    is split into the array fit's logical shards (THE DEVICE-COUNT RULE); ranks 1.. receive their shard rows from
    rank 0 device to device."""
    var address = Int(Pointer(to=stream))
    if plan != 0:
        return _dispatch_planned_fit_state[E, True, False](
            ex, spec, cfg_in, CastIn.f32_c(0, 1, 1), CastIn.f32_c(0, 1, 1), stream.n, Pio, curve,
            Mio, Vio, St, curve_prev, resume, validation, 0, None, None, loop_words, Wio, plan,
            address, max_steps, source_out)
    return _dispatch_fit_state[E, True](
        ex, spec, cfg_in, CastIn.f32_c(0, 1, 1), CastIn.f32_c(0, 1, 1), stream.n, Pio, curve,
        Mio, Vio, St, curve_prev, resume, validation, 0, None, None, loop_words, Wio, address, max_steps, source_out)


def model_step_state[E: Exec](
    mut ex: E, spec: ModelSpec, cfg_in: FitConfig, X: CastIn, Y: CastIn, N: Int, Pio: FP, Mio: FP, Vio: FP,
    St: IP64, resume: Bool, lengths: Optional[FP], target_lengths: Optional[FP], Wio: Int, part: Int,
    step_loss: Int, step_grads: Int, session: Int = 0, plan: Int = 0,
) raises -> Int:
    """Sequential's public training step (lane p090n-step, 2026-12-01): the fit loop's STEPPED instance
    (`_model_fit_state[..., stepped=True]`), chosen once a call like the streamed one, so a fit runs the instances it
    ran before. One call trains the caller's N rows as ONE batch, read in place: exactly the batch body of
    `fit(X, y, epochs=1, batch_size=N, shuffle=False)` (the same forward with the same dropout key, loss, backward
    and optimizer step), so its words are that fit's. The training state St carries the step counter, the
    optimizer's running products, the seed and the schedule's epoch exactly as a fit leaves them: a fit with
    resume=True after steps continues from them, and steps after a fit continue its state. A step never ends an
    epoch: St[FS_EPOCH] (the schedule's epoch and the curve's length) and the loss curve are left as they are, and
    nothing is monitored.

    cfg_in comes from the fit's options with batch N, one epoch and no shuffle; `resume` continues St (else
    cfg_in.init chooses a seeded start or the parameters in Pio). `part` (STEP_PART_*):
    - STEP_PART_STEP: forward, loss, backward, optimizer step; the batch's loss to `step_loss` (one float32).
    - STEP_PART_GRADS: forward, loss, backward; the loss to `step_loss`, the gradient (n_params float32, in the
      parameters' order; zero on a batch norm's running statistics) to `step_grads`. No step: the optimizer
      buffers and the step counter stay; the parameters change only in a batch norm's running statistics, as
      the forward of a step updates them.
    - STEP_PART_APPLY: the optimizer step from the gradient at `step_grads` (n_params float32), as a step applies
      the gradient it computed (then STEP_PART_GRADS followed by STEP_PART_APPLY gives the words of one
      STEP_PART_STEP). X and Y are not read (N is 1).
    - STEP_PART_EVAL (lane p090n-bytelm): the batch's loss in inference mode to `step_loss`, as the fit evaluates a
      validation batch (`_model_forward_prepared` with train False, `_fit_loss`); no backward, no step, no
      gradient (`step_grads` is not read).

    Several batches (lane p090n-resident, Sequential.train_steps): with STEP_PART_STEP and cfg_in.batch B < N, the
    N rows are N / B consecutive batches of B rows (N a multiple of B), trained in one call with no host read
    between them: batch k is rows [k B, (k + 1) B), read in place, and its loss goes to word k of `step_loss`. These
    are the batches of `fit(X, y, epochs=1, batch_size=B, shuffle=False)` and the steps of N / B train_step calls,
    word for word (the same step counter, dropout keys and per-step rates); no epoch ends. Every other part trains
    one batch (B = N).

    `session` (lane p090n-resident): 0, or the address of SESSION_WORDS words (SESSION_P .. SESSION_W, and since
    amp-fix SESSION_A, the session's AmpSession: the scaler's cell and the half plan kept between steps) where the
    model's training session holds its parameters and optimizer buffers (sequence/model_train_session_device.mojo;
    on the host column the model's own arrays). They are then the call's training state, read and written in place:
    Pio, Mio, Vio and Wio are neither uploaded nor downloaded (they are stale while the session holds the state; the
    binding writes them back when the model is read, STEP_PART_SETTLE). St stays the caller's array.

    `plan` (lane driver-gaps, 2026-12-08): 0, or a FitPlan with devices and logical shards
    (`train_step(devices=, logical_shards=)`, `train_steps(...)`): the stepped PLANNED instance, chosen here once a
    call (one compare; a step without devices runs the instance it ran before). Each batch is the array fit's
    logical shards (THE DEVICE-COUNT RULE), its loss word the shards' folded curve words over the batch's rows.
    The plan's `held` set (the training session's) keeps the replicas placed between calls."""
    if part < STEP_PART_STEP or (part > STEP_PART_EVAL and part != STEP_PART_GRADS_X):
        raise Error("model step: unknown step part " + String(part))
    # (the two parts without a gradient named, not the three with one: a train_step compares once; lane w927a)
    if (part != STEP_PART_APPLY and step_loss == 0) or (
        part != STEP_PART_STEP and part != STEP_PART_EVAL and step_grads == 0
    ):
        raise Error("model step: null loss or gradient buffer")
    if cfg_in.batch >= 1 and cfg_in.batch < N and (part != STEP_PART_STEP or N % cfg_in.batch != 0):
        # lane p090n-resident: only train_steps runs several batches, and they are whole
        raise Error("model step: several batches are whole batches of train_steps only")
    if plan != 0:
        if part != STEP_PART_STEP:
            raise Error("ValueError: devices= applies to train_step and train_steps; loss_and_grads, "
                        + "apply_gradients and evaluate run on one device")
        return _dispatch_planned_fit_state[E, False, True](
            ex, spec, cfg_in, X, Y, N, Pio, Pio, Mio, Vio, St, Pio, resume, Optional[FitValidation](), 0, lengths,
            target_lengths, 0, Wio, plan, 0, 0, 0, part, step_loss, step_grads, session)
    return _dispatch_fit_state[E, False, True](
        ex, spec, cfg_in, X, Y, N, Pio, Pio, Mio, Vio, St, Pio, resume, Optional[FitValidation](), 0, lengths,
        target_lengths, 0, Wio, 0, 0, 0, part, step_loss, step_grads, session)


def _dispatch_fit_state[E: Exec, streamed: Bool, stepped: Bool = False](
    mut ex: E, spec: ModelSpec, cfg_in: FitConfig, X: CastIn, Y: CastIn, N: Int, Pio: FP, curve: FP,
    Mio: FP, Vio: FP, St: IP64, curve_prev: FP, resume: Bool,
    validation: Optional[FitValidation], codes_dev: Int, lengths: Optional[FP],
    target_lengths: Optional[FP], loop_words: Int, Wio: Int, stream_address: Int, max_steps: Int,
    source_out: Int, part: Int = 0, step_loss: Int = 0, step_grads: Int = 0, session: Int = 0,
) raises -> Int:
    """Select the minibatch update once for this array, streamed or stepped fit (lane p090n-step: `stepped` and
    its three words, the step's part and its loss and gradient addresses, 0 for every fit; lane p090n-resident:
    `session`, model_step_state's, 0 for every fit)."""
    # lane mixed-precision: compile(autocast=, grad_scaler=) runs the AMP instance of the loop (one test a call, none
    # a batch). amp-fix (2026-12-08, THE IDENTICAL-BUILD RULE, autograd/amp_words.mojo nn_amp_admit_build): every
    # build compiles the AMP instance; an identical build refuses autocast here (its words) and trains the scaler
    # alone, whose kernels are all identical ones
    if cfg_in.amp.on():
        nn_amp_admit_build(cfg_in.amp.kind)
        nn_amp_admit_fit(cfg_in.amp, cfg_in.opt.kind, cfg_in.groups.on(), cfg_in.opt.kind == NN_OPT_ADAFACTOR,
                         cfg_in.opt.kind == NN_OPT_LAMB, nn_opt2_kind(cfg_in.opt.kind))
        # lane mixed-precision2: autocast with param_groups (the grouped instances) and the scaler or autocast
        # with adafactor (the adafactor instances), as the float32 dispatch below selects them (amp-fix: the scaler
        # with param_groups too)
        if cfg_in.opt.kind == NN_OPT_ADAFACTOR:
            if cfg_in.groups.on():
                return _model_fit_state[E, True, streamed, True, stepped, False, _AmpTrainTopology](
                    ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
                    codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out,
                    part, step_loss, step_grads, session)
            return _model_fit_state[E, False, streamed, True, stepped, False, _AmpTrainTopology](
                ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
                codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out,
                part, step_loss, step_grads, session)
        if cfg_in.groups.on():
            return _model_fit_state[E, True, streamed, False, stepped, False, _AmpTrainTopology](
                ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
                codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out,
                part, step_loss, step_grads, session)
        return _model_fit_state[E, False, streamed, False, stepped, False, _AmpTrainTopology](
            ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
            codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out,
            part, step_loss, step_grads, session)
    if cfg_in.opt.kind == NN_OPT_ADAFACTOR:
        if cfg_in.groups.on():
            return _model_fit_state[E, True, streamed, True, stepped](
                ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
                codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out,
                part, step_loss, step_grads, session)
        return _model_fit_state[E, False, streamed, True, stepped](
            ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
            codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out,
            part, step_loss, step_grads, session)
    if cfg_in.groups.on():
        return _model_fit_state[E, True, streamed, False, stepped](
            ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
            codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out,
            part, step_loss, step_grads, session)
    return _model_fit_state[E, False, streamed, False, stepped](
        ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
        codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out,
        part, step_loss, step_grads, session)


def _dispatch_planned_fit_state[E: Exec, streamed: Bool = False, stepped: Bool = False](
    mut ex: E, spec: ModelSpec, cfg_in: FitConfig, X: CastIn, Y: CastIn, N: Int, Pio: FP, curve: FP,
    Mio: FP, Vio: FP, St: IP64, curve_prev: FP, resume: Bool,
    validation: Optional[FitValidation], codes_dev: Int, lengths: Optional[FP],
    target_lengths: Optional[FP], loop_words: Int, Wio: Int, plan: Int,
    stream_address: Int = 0, max_steps: Int = 0, source_out: Int = 0, part: Int = 0, step_loss: Int = 0,
    step_grads: Int = 0, session: Int = 0,
) raises -> Int:
    """Lane dist-train: the PLANNED instance of an array fit (THE FIT PLAN), selected once a fit like the others:
    the same four optimizer instances (Adafactor or not, grouped or not), `planned` True. Lane driver-gaps
    (2026-12-08): the same selection for a fit from a batch source (`streamed`) and a training step (`stepped`),
    their words passed through as `_dispatch_fit_state` passes them."""
    if cfg_in.amp.on():
        # lane w1065: autocast and the scaler over a plan: the AMP topology's instances, admitted as
        # `_dispatch_fit_state` admits them (THE SCALER OVER SHARDS, `_fit_shard_waves`)
        nn_amp_admit_build(cfg_in.amp.kind)
        nn_amp_admit_fit(cfg_in.amp, cfg_in.opt.kind, cfg_in.groups.on(), cfg_in.opt.kind == NN_OPT_ADAFACTOR,
                         cfg_in.opt.kind == NN_OPT_LAMB, nn_opt2_kind(cfg_in.opt.kind))
        return _planned_fit_state[E, streamed, stepped, _AmpTrainTopology](
            ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation, codes_dev, lengths,
            target_lengths, loop_words, Wio, plan, stream_address, max_steps, source_out, part, step_loss, step_grads,
            session)
    return _planned_fit_state[E, streamed, stepped, _ModelForwardTopology](
        ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation, codes_dev, lengths,
        target_lengths, loop_words, Wio, plan, stream_address, max_steps, source_out, part, step_loss, step_grads,
        session)


def _planned_fit_state[E: Exec, streamed: Bool, stepped: Bool, T: _ForwardTopology](
    mut ex: E, spec: ModelSpec, cfg_in: FitConfig, X: CastIn, Y: CastIn, N: Int, Pio: FP, curve: FP,
    Mio: FP, Vio: FP, St: IP64, curve_prev: FP, resume: Bool,
    validation: Optional[FitValidation], codes_dev: Int, lengths: Optional[FP],
    target_lengths: Optional[FP], loop_words: Int, Wio: Int, plan: Int,
    stream_address: Int, max_steps: Int, source_out: Int, part: Int, step_loss: Int, step_grads: Int, session: Int,
) raises -> Int:
    """The planned instance of one forward topology: the four optimizer instances of `_dispatch_planned_fit_state`."""
    if cfg_in.opt.kind == NN_OPT_ADAFACTOR:
        if cfg_in.groups.on():
            return _model_fit_state[E, True, streamed, True, stepped, True, T](
                ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
                codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out, part,
                step_loss, step_grads, session, plan)
        return _model_fit_state[E, False, streamed, True, stepped, True, T](
            ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
            codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out, part,
            step_loss, step_grads, session, plan)
    if cfg_in.groups.on():
        return _model_fit_state[E, True, streamed, False, stepped, True, T](
            ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
            codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out, part,
            step_loss, step_grads, session, plan)
    return _model_fit_state[E, False, streamed, False, stepped, True, T](
        ex, spec, cfg_in, X, Y, N, Pio, curve, Mio, Vio, St, curve_prev, resume, validation,
        codes_dev, lengths, target_lengths, loop_words, Wio, stream_address, max_steps, source_out, part,
        step_loss, step_grads, session, plan)


struct _FitReplica(Movable):
    """Lane dist-train: one rank > 0 of a planned fit on several devices (THE FIT PLAN): its executor's address (the
    dispatch owns the executor for the call) and its device-resident model state, placed ONCE a fit: the parameters
    (copied from rank 0 after every optimizer step), its shard gradient (n_params words and the shard's curve word),
    the training rows and targets (copied once from rank 0's prepared buffers, device to device), its row order, its
    epoch copy or batch buffers, its lengths, and its own tape and topology."""
    var exec: Int
    var P: FP
    var Gs: FP
    var dX: FP
    var dY: FP
    var didx: FP
    var Xp: FP
    var Yp: FP
    var xb: FP
    var yb: FP
    var yc: FP
    var dLen: FP
    var Lp: FP
    var tape: Tape
    var topology: _ModelForwardTopology
    # lane driver-gaps (2026-12-08): the rank's own block-kind runtime (a tied lm_head's gradient buffer, a graph
    # layer's graph and its CSR views, the step entries), on its own executor; `rt` its address (0: the model has
    # none). Set up once the replica list stands (its address must not move: `_fit_set_place`).
    var blocks: BlockKindRuntime
    var rt: Int
    # lane w1065: the rank's mixed-precision state, on its own executor (an empty list, a null pointer and an off plan
    # for a float32 fit): the AMP topology its shards run in the place of `topology`, its copy of the scale (one word,
    # copied from rank 0 with the parameters), its half plan, and whether that plan's weight images trail `P`
    var amp: List[_AmpTrainTopology]
    var scale: FP
    var half: AmpHalfPlan
    var stale: Bool

    def __init__(out self, exec: Int, spec: ModelSpec):
        self.exec = exec
        self.P = dummy_ptr()
        self.Gs = dummy_ptr()
        self.dX = dummy_ptr()
        self.dY = dummy_ptr()
        self.didx = dummy_ptr()
        self.Xp = dummy_ptr()
        self.Yp = dummy_ptr()
        self.xb = dummy_ptr()
        self.yb = dummy_ptr()
        self.yc = dummy_ptr()
        self.dLen = dummy_ptr()
        self.Lp = dummy_ptr()
        self.tape = Tape()
        self.topology = _ModelForwardTopology(spec)
        self.blocks = BlockKindRuntime()
        self.rt = 0
        self.amp = List[_AmpTrainTopology]()
        self.scale = dummy_ptr()
        self.half = AmpHalfPlan()
        self.stale = False


comptime _RepP = MutPointer[_FitReplica, MutUntrackedOrigin]


struct FitReplicaSet(Movable):
    """Lane driver-gaps (2026-12-08): the per-device state of a planned call, in one place: the replicas (ranks
    1 .. D-1, `_FitReplica`), rank 0's shard gradient `Gs0` and its landing buffers `inc` (one a replica, n_params +
    the curve word), and one failure word a rank. A fit makes one for the call and frees it at its end; Sequential's
    training session keeps one for `train_step(devices=)` between calls (autograd/model_fit_plan.mojo `held`), so a
    step places nothing after the session's first. `placed` and the shape words say what it was placed for; a call
    whose shape differs places it again (`fit_replica_set_release`, then `_fit_set_place`)."""
    var reps: List[_FitReplica]
    var inc: List[FP]
    var Gs0: FP
    var fails: List[String]
    var placed: Bool
    var rank0: Int  # the address of rank 0's executor the rank-0 buffers were allocated on
    var n_params: Int
    var rows: Int
    var width: Int
    var target_width: Int
    var shards: Int
    var lens: Bool
    var kinds: List[Int]
    var amp: Int  # lane w1065: the mixed precision it was placed for (_amp_place_word; 0: none)

    def __init__(out self):
        self.reps = List[_FitReplica]()
        self.inc = List[FP]()
        self.Gs0 = dummy_ptr()
        self.fails = List[String]()
        self.placed = False
        self.rank0 = 0
        self.n_params = 0
        self.rows = 0
        self.width = 0
        self.target_width = 0
        self.shards = 0
        self.lens = False
        self.kinds = List[Int]()
        self.amp = 0

    def holds(self, spec: ModelSpec, replicas: Int, np_: Int, bs: Int, D: Int, TW: Int, L: Int, lens: Bool,
              rank0: Int, amp: Int) -> Bool:
        """Placed for this call's shape (one comparison of the layer codes: model structure, once a call)."""
        return (self.placed and len(self.reps) == replicas and self.n_params == np_ and self.rows == bs
                and self.width == D and self.target_width == TW and self.shards == L and self.lens == lens
                and self.rank0 == rank0 and self.amp == amp and self.kinds == spec.kinds)


def _amp_place_word(amp: AmpConfig) -> Int:
    """What a replica set's mixed-precision state is placed for: 0 none, else autocast's dtype and the scaler."""
    if not amp.on():
        return 0
    return 1 + 2 * amp.kind + (1 if amp.scaler else 0)


# Removed (audit-driver, 2026-12-08; a refusal, not an experiment): `_planned_layers_admit`, the refusal of the fused block kinds
# (transformer_block, mamba1/2/3_block) with devices=, is gone with its reason. Their tuned kernels' process-wide
# state is now one entry a device context, placed for every rank before its shards run (`_fit_set_place` ->
# autograd/nn_block_kinds.mojo `nbk_kernels_place` -> autograd/block_step_ops.mojo `block_kernels_place`): the
# fused attention's forward-scan record (was ONE a process), scan cache and scratch, and the Mamba projections' GEMM
# workspace (both appended without a lock before); core/ctx_key.mojo CONCURRENT CONTEXTS. No kernel body changed.
# Every layer kind now trains with devices= (a tied lm_head and the graph layers through each rank's own block-kind
# runtime, as lane driver-gaps made them).


def fit_replica_set_release[E: Exec](mut ex: E, mut set: FitReplicaSet) raises:
    """Free a set's device state: each replica's tape and buffers on its own executor, rank 0's on `ex` (the
    executor the set was placed with); every queue drained first, so no queued launch reads a freed buffer. The set is
    empty (not placed) after."""
    if not set.placed:
        return
    ex.sync()
    for r in range(len(set.reps)):  # driver-loop: over the set's replica devices (release, once)
        var rex = Pointer[E, MutUntrackedOrigin](unsafe_from_address=set.reps[r].exec)
        rex[].sync()
        if set.reps[r].rt != 0:
            set.reps[r].blocks.release(rex[])  # lane driver-gaps: the rank's block-kind runtime
            set.reps[r].rt = 0
        set.reps[r].tape.release(rex[])
        amp_half_close(set.reps[r].half, rex[])  # lane w1065 (off, and nothing to free, for a float32 fit)
        var bufs: List[FP] = [set.reps[r].P, set.reps[r].Gs, set.reps[r].dX, set.reps[r].dY, set.reps[r].didx,
                              set.reps[r].Xp, set.reps[r].Yp, set.reps[r].xb, set.reps[r].yb, set.reps[r].yc,
                              set.reps[r].dLen, set.reps[r].Lp, set.reps[r].scale]
        for k in range(len(bufs)):  # small-loop(the replica's thirteen buffer words)
            if bufs[k] != dummy_ptr():
                rex[].free(bufs[k])
    for k in range(len(set.inc)):  # driver-loop: over the landing buffers (one a replica device)
        ex.free(set.inc[k])
    if set.Gs0 != dummy_ptr():
        ex.free(set.Gs0)
    set.reps.clear()
    set.inc.clear()
    set.fails.clear()
    set.Gs0 = dummy_ptr()
    set.placed = False


def _fit_replica_amp[E: Exec](
    mut ex: E, mut rep: _FitReplica, mut rex: E, spec: ModelSpec, amp: AmpConfig, amp_cell: FP, bs: Int, token: Bool,
) raises:
    """Lane w1065: one replica's mixed-precision state, on its executor `rex`: the AMP topology, the scale's copy
    (with the scaler) and the half plan, whose images its first shard makes. The replica stands at its last address."""
    rep.amp.append(_AmpTrainTopology(spec))
    if token:
        rep.amp[0].set_stop(spec.n_layers() - 1)
    rep.amp[0].set_blocks(rep.rt)
    var scale = 0
    if amp.scaler:
        # a replica's cell is this one word, where a cell's scale stands: scaling a loss reads nothing else of it
        comptime assert AMP_CELL_SCALE == 0, "a replica's scale word stands where a cell's does"
        rep.scale = rex.alloc(1)
        rex.sync()
        fit_peer_copy(ex, amp_cell, rex, rep.scale, 1)
        scale = Int(rep.scale)
    _amp_half_open_plan(rep.half, rex, spec, rep.amp[0].layer_stop(), amp.kind, bs)
    rep.amp[0].amp_setup(amp.kind, scale, rep.half.address())
    rep.stale = True


def _fit_set_place[E: Exec](
    mut ex: E, mut set: FitReplicaSet, replicas: List[Int], spec: ModelSpec, P: FP, dX: FP, dY: FP, dLen: FP,
    N: Int, D: Int, SW: Int, TW: Int, bs: Int, np_: Int, L: Int, epoch_gather: Bool, expand: Bool, has_lens: Bool,
    token: Bool, from_rank0: Bool, amp: AmpConfig, amp_cell: FP, has_blocks: Bool = False, graph: Int = 0,
) raises:
    """Lane driver-gaps: place `set` for this call (module of THE FIT PLAN): the replicas (`_fit_replicas_place`),
    rank 0's shard gradient and one landing buffer a replica, one failure word a rank, and the shape it holds.
    `has_blocks` (a fused block kind, a tied lm_head or a graph layer): each replica's own block-kind runtime
    on its own executor (its tied head's gradient buffer, the call's graph `graph` handed to it), set up after the
    replica list stands, so the addresses its topology and rules read never move; and (audit-driver) every rank's
    entries in the fused block kernels' per-context stores, placed here once (`nbk_kernels_place`), so the ranks'
    threads only read those stores while their shards run. `amp` (lane w1065; off for a float32 fit): each replica's
    AMP topology and half plan on its own executor, and its copy of the scale (`amp_cell`, rank 0's cell; unread
    without the scaler)."""
    _fit_replicas_place(ex, set.reps, replicas, spec, P, dX, dY, dLen, N, D, SW, TW, bs, np_, epoch_gather, expand,
                        has_lens, token, from_rank0)
    if has_blocks:
        nbk_kernels_place(ex, spec.kinds)  # audit-driver: rank 0's context (its shards run beside the replicas')
    if has_blocks or amp.on():
        var rp = rebind[_RepP](set.reps.unsafe_ptr())
        for r in range(len(set.reps)):  # driver-loop: over the plan's replica devices (their runtimes, once)
            var rex = Pointer[E, MutUntrackedOrigin](unsafe_from_address=rp[unsafe_offset=r].exec)
            if has_blocks:
                nbk_kernels_place(rex[], spec.kinds)  # audit-driver: this rank's context
                nbk_runtime_setup(rp[unsafe_offset=r].blocks, rex[], spec.kinds, spec.xargs, spec.param_off,
                                  LAYER_LM_HEAD, True)
                rp[unsafe_offset=r].rt = Int(MutPointer(to=rp[unsafe_offset=r].blocks))
                rp[unsafe_offset=r].topology.set_blocks(rp[unsafe_offset=r].rt)
                if graph != 0:
                    nbk_graph_input(rp[unsafe_offset=r].rt, graph)
            if amp.on():
                _fit_replica_amp(ex, rp[unsafe_offset=r], rex[], spec, amp, amp_cell, bs, token)
            rex[].sync()
    set.amp = _amp_place_word(amp)
    set.Gs0 = ex.alloc(np_ + 1)
    for r in range(len(set.reps)):  # driver-loop: over the plan's replica devices (placement, once)
        set.inc.append(ex.alloc(np_ + 1))
    set.fails = List[String](length=1 + len(set.reps), fill=String())
    set.placed = True
    set.rank0 = Int(Pointer(to=ex))
    set.n_params = np_
    set.rows = bs
    set.width = D
    set.target_width = TW
    set.shards = L
    set.lens = has_lens
    set.kinds = spec.kinds.copy()
    ex.sync()


def _fit_replicas_place[E: Exec](
    mut ex: E, mut reps: List[_FitReplica], replicas: List[Int], spec: ModelSpec, P: FP, dX: FP, dY: FP, dLen: FP,
    N: Int, D: Int, SW: Int, TW: Int, bs: Int, np_: Int, epoch_gather: Bool, expand: Bool, has_lens: Bool,
    token: Bool, from_rank0: Bool = False,
) raises:
    """Lane dist-train: ranks 1 .. D-1's state, placed once a fit after rank 0's setup has drained: buffers on each
    rank's device and rank 0's prepared rows, targets, lengths and parameters copied device to device (no host
    round trip). # driver-loop: over the plan's replica devices.

    `from_rank0` (lane driver-gaps): a fit from a batch source or a training step. Rank 0 holds only the current
    batch, so a replica holds only its parameters and one shard's rows (bs words a row of inputs, targets and
    lengths), filled from rank 0 before each wave (`_fit_shard_waves`); no epoch copy, no row order."""
    for r in range(len(replicas)):  # driver-loop: over the plan's replica devices (placement, once a fit)
        var rex = Pointer[E, MutUntrackedOrigin](unsafe_from_address=replicas[r])
        var rep = _FitReplica(replicas[r], spec)
        if token:
            rep.topology.stop = spec.n_layers() - 1
        rep.P = rex[].alloc(np_)
        rep.Gs = rex[].alloc(np_ + 1)  # zeroed: a batch norm's state words have no gradient and stay 0
        rep.yb = rex[].alloc(bs * TW)
        if from_rank0:
            rep.xb = rex[].alloc(bs * D)
            if has_lens:
                rep.Lp = rex[].alloc(bs)
            rex[].sync()
            fit_peer_copy(ex, P, rex[], rep.P, np_)
            reps.append(rep^)
            continue
        rep.dX = rex[].alloc(N * D)
        rep.dY = rex[].alloc(N * SW)
        rep.didx = rex[].alloc(N)
        if epoch_gather:
            rep.Xp = rex[].alloc(N * D)
            rep.Yp = rex[].alloc(N * SW)
        else:
            rep.xb = rex[].alloc(bs * D)
            if expand:
                rep.yc = rex[].alloc(bs)
        if has_lens:
            rep.dLen = rex[].alloc(N)
            rep.Lp = rex[].alloc(N)
        rex[].sync()
        fit_peer_copy(ex, P, rex[], rep.P, np_)
        fit_peer_copy(ex, dX, rex[], rep.dX, N * D)
        fit_peer_copy(ex, dY, rex[], rep.dY, N * SW)
        if has_lens:
            fit_peer_copy(ex, dLen, rex[], rep.dLen, N)
        reps.append(rep^)


def _fit_replicas_epoch[E: Exec](
    mut reps: List[_FitReplica], cfg: FitConfig, epoch: Int, e: Int, N: Int, D: Int, SW: Int,
    epoch_gather: Bool, has_lens: Bool,
) raises:
    """Lane dist-train: each replica's epoch setup, the launches rank 0's loop makes (the row order keyed by the
    seed and the epoch, the epoch copy, the lengths in the epoch's order) on its own device: the same words."""
    var rp = rebind[_RepP](reps.unsafe_ptr())
    for r in range(len(reps)):  # driver-loop: over the plan's replica devices
        var rex = Pointer[E, MutUntrackedOrigin](unsafe_from_address=rp[unsafe_offset=r].exec)
        if cfg.shuffle:
            rex[].launch[OP_MLP_PERM](mlp_perm_args(N, mlp_epoch_key(cfg.seed, epoch), rp[unsafe_offset=r].didx), N)
        elif e == 0:
            var ia = Args()
            ia.p0 = rp[unsafe_offset=r].didx
            rex[].launch[OP_SEQ_IOTA](ia, N)
        if cfg.shuffle or e == 0:
            if epoch_gather:
                gather_epoch(rex[], rp[unsafe_offset=r].dX, rp[unsafe_offset=r].dY, rp[unsafe_offset=r].didx, N, D, SW, rp[unsafe_offset=r].Xp, rp[unsafe_offset=r].Yp)
            if has_lens:
                var gl = Args()
                gl.p0 = rp[unsafe_offset=r].dLen
                gl.p1 = rp[unsafe_offset=r].didx
                gl.p2 = rp[unsafe_offset=r].Lp
                gl.p3 = rp[unsafe_offset=r].dLen
                gl.p4 = rp[unsafe_offset=r].Lp
                gl.i0 = N
                gl.i1 = 1
                gl.i2 = 0
                gl.i3 = 0
                rex[].launch[OP_GATHER_ROWS](gl, N)


def _fit_shard_rows[E: Exec](
    mut rex: E, r: _RepP, at: Int, rows: Int, D: Int, SW: Int, TW: Int, epoch_gather: Bool, expand: Bool,
) raises -> Tuple[FP, FP]:
    """Lane dist-train: a replica's shard rows [at, at + rows) of the epoch order, the forms rank 0's batch takes
    (an epoch copy's slice, or one gather launch; an expanded fit's one-hot rows from its codes); (x, y)."""
    var xs = r[].xb
    var ys = r[].yb
    var codes = r[].yc
    if epoch_gather:
        xs = r[].Xp.unsafe_offset(at * D)
        if expand:
            codes = r[].Yp.unsafe_offset(at)
        else:
            ys = r[].Yp.unsafe_offset(at * TW)
    else:
        var gx = Args()
        gx.p0 = r[].dX
        gx.p1 = r[].didx
        gx.p2 = r[].xb
        gx.p3 = r[].dY
        gx.p4 = r[].yb
        if expand:  # an if, never a pointer ternary
            gx.p4 = r[].yc
        gx.i0 = rows
        gx.i1 = D
        gx.i2 = at
        gx.i3 = SW
        rex.launch[OP_GATHER_ROWS](gx, rows * (D + SW))
    if expand:
        var bo = Args()
        bo.p0 = codes
        bo.p1 = r[].yb
        bo.i0 = TW
        bo.i1 = 2
        rex.launch[OP_ONE_HOT](bo, rows * TW)
    return (xs, ys)


def _fit_shard_waves[E: Exec, T: _ForwardTopology](
    mut ex: E, mut set: FitReplicaSet, mut tape: Tape,
    topology: T,
    spec: ModelSpec, cfg: FitConfig, P: FP, Gr: FP, Sv: FP, ranges: List[Int], xb: FP, yb: FP, lens0: FP,
    off: Int, B: Int, D: Int, TW: Int, SW: Int, np_: Int, step: Int, L: Int, token: Bool, ctc: Bool,
    ctc_dims: Tuple[Int, Int], curve_word: FP, epoch_gather: Bool, expand: Bool, has_lens: Bool,
    from_rank0: Bool = False, rt0: Int = 0, scratch0: Int = 0,
) raises:
    """Lane dist-train: one minibatch of a planned fit with logical shards (THE DEVICE-COUNT RULE).

    The batch's B rows are S = min(L, B) logical shards, shard s the rows [B s / S, B (s + 1) / S); shard s runs on
    rank s mod D in waves of D (one host thread per rank, every device at once), each the fit's own batch body
    (`_fit_batch_backward`: forward, the fit's loss and backward on the shard's rows, dropout keyed by step L + s)
    into its rank's shard gradient. After each wave rank 0 folds the wave's shards in ascending order into Gr: Gr
    starts at 0, then Gr += w_s g_s (one scale launch, one accumulate launch: DistributedProgram's `fold`, w_s =
    rows_s / B for a mean loss by autograd/loss_fold.mojo, 1 for reduction='sum') and the batch's curve word += the
    shard's. A rank > 0's gradient and curve word come to rank 0 device to device (`fit_peer_copy`). A batch norm's
    running statistics are logical shard 0's (PyTorch DistributedDataParallel's broadcast_buffers: the buffers of
    the first replica), saved into Sv after the first wave. The caller then steps the optimizer on rank 0 and copies
    the parameters to the other ranks.

    `set` (lane driver-gaps): the call's per-device state (FitReplicaSet: the replicas, rank 0's shard gradient Gs0,
    the landing buffers and the failure words). `from_rank0` (a fit from a batch source, a training step): rank 0
    holds the batch's rows (xb, yb, lens0); before each wave every replica in it receives its shard's rows from rank 0
    device to device (inputs, targets, lengths: rows x (D + TW + 1) words, the data a data-parallel step moves),
    where an array fit's replica gathers them from its own copy of the epoch. The same rows, so the same bits.

    `rt0` / `scratch0` (lane driver-gaps): rank 0's block-kind runtime and its rules scratch (0: the model has none);
    each replica runs with its own (`_FitReplica.blocks`). With a tied lm_head each shard's head gradient is folded
    into its own shard gradient (`fold_ties`) before the weighted fold: the one-device body folds it into the batch's
    gradient after the backward, and the fold is linear.

    THE SCALER OVER SHARDS (lane w1065; `T` _AmpTrainTopology). Each shard's loss is multiplied by the ONE scale
    (rank 0's cell; a replica's copy of it, copied with the parameters), its casts are the shard's own, and Gr is the
    fold of the scaled shard gradients. The caller then unscales Gr once, on rank 0, steps and updates the scale: the
    order of torch's scaler over data-parallel gradients (summed scaled, unscaled once). A shard gradient that is not
    finite makes the fold not finite, so the one flag skips the step for every shard, and the scale backs off. The
    curve words stay unscaled."""
    var shards = min(L, B)
    var mean = cfg.reduction != REDUCTION_SUM
    var fold = LossFold(True, shards, Float32(B))
    _fill(ex, Gr, np_, Float32(0))
    _fill(ex, curve_word, 1, Float32(0))
    var Gs0 = set.Gs0
    var devices = 1 + len(set.reps)
    var exp = Pointer[E, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=ex)))
    var tp = Pointer[Tape, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=tape)))
    var top = Pointer[T, MutUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=topology)))
    var sp = Pointer[ModelSpec, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=spec)))
    var cp = Pointer[FitConfig, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=cfg)))
    var rp = rebind[_RepP](set.reps.unsafe_ptr())
    var ctc_t = ctc_dims[0]
    var ctc_c = ctc_dims[1]
    var base = 0
    # audit-dist (2026-12-07): `failed` holds one word a rank, made once a fit by the caller (was a List built every
    # wave of every batch); each wave clears the words of its ranks (an empty String allocates nothing)
    var fails = rebind[MutPointer[String, MutUntrackedOrigin]](set.fails.unsafe_ptr())
    while base < shards:  # driver-loop: over the fixed logical shard waves
        var active = min(devices, shards - base)
        for rank in range(active):  # driver-loop: over the wave's ranks (clear their failure words)
            fails[unsafe_offset=rank] = String()
        if from_rank0:
            # lane driver-gaps: each replica of the wave receives its shard's rows from rank 0 (the batch rank 0
            # read: a source's upload, a step's caller rows), device to device; the copy drains rank 0's queue, which
            # also orders the previous wave's fold before this wave's landing copies (as rank 0's drain below)
            for rank in range(1, active):  # driver-loop: over the wave's replica ranks (their shard rows)
                var s = base + rank
                var lo = B * s // shards
                var hi = B * (s + 1) // shards
                var rex = Pointer[E, MutUntrackedOrigin](unsafe_from_address=rp[unsafe_offset=rank - 1].exec)
                fit_peer_copy(ex, xb.unsafe_offset(lo * D), rex[], rp[unsafe_offset=rank - 1].xb, (hi - lo) * D)
                fit_peer_copy(ex, yb.unsafe_offset(lo * TW), rex[], rp[unsafe_offset=rank - 1].yb, (hi - lo) * TW)
                if has_lens:
                    fit_peer_copy(ex, lens0.unsafe_offset(lo), rex[], rp[unsafe_offset=rank - 1].Lp, hi - lo)

        def task(rank: Int) {imm exp, imm tp, imm top, imm sp, imm cp, imm rp, imm fails, imm base, imm shards,
                             imm B, imm D, imm TW, imm SW, imm np_, imm step, imm L, imm token, imm ctc,
                             imm ctc_t, imm ctc_c, imm off, imm P, imm Gs0, imm xb, imm yb, imm lens0, imm has_lens,
                             imm epoch_gather, imm expand, imm devices, imm from_rank0, imm rt0, imm scratch0}:
            try:
                var dims = (ctc_t, ctc_c)
                var s = base + rank
                var lo = B * s // shards
                var hi = B * (s + 1) // shards
                var key = step * L + s  # the dropout key is logical: independent of the device count
                if rank == 0:
                    var blens = Optional[FP]()
                    if has_lens:
                        blens = Optional[FP](lens0.unsafe_offset(lo))
                    _fit_batch_backward[E, False, T](tp[], exp[], sp[], cp[], P, Gs0, xb.unsafe_offset(lo * D), yb.unsafe_offset(lo * TW),
                                                  hi - lo, D, TW, blens, key, top[], token, ctc, dims,
                                                  Gs0.unsafe_offset(np_), Gs0.unsafe_offset(np_), rt0, scratch0)
                    if rt0 != 0:
                        # lane driver-gaps: a tied head's gradient into this shard's (rank 0's runtime)
                        MutPointer[BlockKindRuntime, MutUntrackedOrigin](unsafe_from_address=rt0)[].fold_ties(
                            exp[], Gs0)
                    # audit-dist: the drain orders the previous wave's fold (it scales the landing buffers in place)
                    # before this wave's peer copies overwrite them; with one device there are none, and rank 0's
                    # own queue orders its shards and folds: no drain a shard (was L drains a batch)
                    if devices > 1:
                        exp[].sync()
                else:
                    var r = rp.unsafe_offset(rank - 1)
                    var rex = Pointer[E, MutUntrackedOrigin](unsafe_from_address=r[].exec)
                    var blens = Optional[FP]()
                    var rows = (r[].xb, r[].yb)  # from_rank0: the shard's rows, copied before the wave
                    if from_rank0:
                        if has_lens:
                            blens = Optional[FP](r[].Lp)
                    else:
                        rows = _fit_shard_rows(rex[], r, off + lo, hi - lo, D, SW, TW, epoch_gather, expand)
                        if has_lens:
                            blens = Optional[FP](r[].Lp.unsafe_offset(off).unsafe_offset(lo))
                    var rscratch = r[].blocks.scratch_address() if r[].rt != 0 else 0
                    comptime if T.AMP:
                        if r[].stale:
                            # lane w1065: the half Linears' images from this rank's parameters, once a step
                            amp_half_refresh(r[].half, rex[], r[].P)
                            r[].stale = False
                        _fit_batch_backward[E, False, _AmpTrainTopology](
                            r[].tape, rex[], sp[], cp[], r[].P, r[].Gs, rows[0], rows[1], hi - lo, D, TW, blens, key,
                            r[].amp[0], token, ctc, dims, r[].Gs.unsafe_offset(np_), r[].Gs.unsafe_offset(np_),
                            r[].rt, rscratch)
                    else:
                        _fit_batch_backward[E, False, _ModelForwardTopology](r[].tape, rex[], sp[], cp[], r[].P, r[].Gs, rows[0], rows[1],
                                                  hi - lo, D, TW, blens, key, r[].topology, token, ctc, dims,
                                                  r[].Gs.unsafe_offset(np_), r[].Gs.unsafe_offset(np_), r[].rt, rscratch)
                    if r[].rt != 0:
                        r[].blocks.fold_ties(rex[], r[].Gs)  # lane driver-gaps: the rank's own tied head
                    rex[].sync()
            except err:
                fails[unsafe_offset=rank] = String(err)

        if active == 1:
            task(0)
        else:
            host_parallelize(task, active)
        for rank in range(active):  # driver-loop: propagate every failed shard
            if set.fails[rank].byte_length() > 0:
                raise Error("Sequential.fit: logical shard " + String(base + rank) + ": " + set.fails[rank])
        if base == 0:
            # the running statistics of logical shard 0 (rank 0 ran it in this wave and no other shard yet)
            var so = 0
            for r in range(len(ranges) // 2):  # driver-loop: over state ranges (at most one a batch-norm layer)
                _copy(ex, Sv.unsafe_offset(so), P.unsafe_offset(ranges[2 * r]), ranges[2 * r + 1])
                so += ranges[2 * r + 1]
        for rank in range(active):  # driver-loop: the fixed logical fold, ascending shard order
            var s = base + rank
            var rows = B * (s + 1) // shards - B * s // shards
            var w = fold.weight[E](Float32(rows)) if mean else Float32(1)
            var src = Gs0
            if rank > 0:
                var rex = Pointer[E, MutUntrackedOrigin](unsafe_from_address=rp[unsafe_offset=rank - 1].exec)
                fit_peer_copy(rex[], rp[unsafe_offset=rank - 1].Gs, ex, set.inc[rank - 1], np_ + 1)
                src = set.inc[rank - 1]
            if w != Float32(1):
                var sa = Args()
                sa.p0 = src
                sa.f0 = w
                ex.launch[OP_SCALE](sa, np_)
            var acc = Args()
            acc.p0 = src
            acc.p1 = Gr
            ex.launch[OP_AG_ACCUMULATE](acc, np_)
            var cw = Args()
            cw.p0 = src.unsafe_offset(np_)
            cw.p1 = curve_word
            ex.launch[OP_AG_ACCUMULATE](cw, 1)
        _ = len(set.fails)
        base += active
    _ = len(set.inc)


def _fit_period_checkpoint[E: Exec](
    mut ex: E, plan: Int, St: IP64, cfg: FitConfig, P: FP, s1: FP, s2: FP, s3: FP, three: Bool, np_: Int,
    Pio: FP, Mio: FP, Vio: FP, Wio: Int, curve: FP, curve_prev: FP, dcurve: FP, resume: Bool, start: Int,
    n_done: Int, epoch: Int, next_batch: Int, part: Float32, step: Int, st: OptState, monitor: EpochMonitor,
    validated: Bool, plateau: NnPlateau, plateau_on: Bool, L: Int, amp: Bool, amp_cell: FP,
) raises:
    """Lane dist-train: a periodic checkpoint at a batch boundary (THE ARRAY POSITION; autograd/
    fit_checkpoint_write.mojo writes the file). The fit's result arrays receive the state now, as the end of the
    fit writes them: the parameters and optimizer buffers read back once (rank 0's), the completed epochs' loss
    words, and the training state with the position (epoch `epoch`, next batch `next_batch`, the partial curve
    sum). Once a period, never per batch. `amp` (lane w1065): the AMP instance's period, whose scaler's words are
    written as its end writes them (`amp_cell`'s; cleared for autocast alone, a null cell)."""
    # (lane w1131: every copy queued behind the steps that write it, one wait for all; a wait of its own each before)
    ex.download_async(Pio, P, np_)
    ex.download_async(Mio, s1, np_)
    ex.download_async(Vio, s2, np_)
    if three:
        ex.download_async(FP(unsafe_from_address=Wio), s3, np_)
    if resume and start > 0:
        unsafe_memcpy(dest=curve, src=curve_prev, count=start)
    if n_done > 0:
        ex.download_async(curve.unsafe_offset(start), dcurve, n_done)
    ex.sync()
    St[unsafe_offset=FS_VALID] = 1
    St[unsafe_offset=FS_EPOCH] = Int64(epoch)
    St[unsafe_offset=FS_STEP] = Int64(step)
    St[unsafe_offset=FS_STALL] = Int64(0 if validated else monitor.stall)
    St[unsafe_offset=FS_BEST] = bitcast[DType.int64](Float64(1.0e308) if validated else monitor.best)
    St[unsafe_offset=FS_PW1] = _f32_word(st.pw1)
    St[unsafe_offset=FS_PW2] = _f32_word(st.pw2)
    St[unsafe_offset=FS_MU] = _f32_word(st.mu_prod)
    St[unsafe_offset=FS_OPT] = Int64(cfg.opt.kind)
    St[unsafe_offset=FS_NPARAMS] = Int64(np_)
    St[unsafe_offset=FS_SEED_LO] = Int64(cfg.seed & UInt64(0xFFFFFFFF))
    St[unsafe_offset=FS_SEED_HI] = Int64(cfg.seed >> 32)
    St[unsafe_offset=FS_PL_LR] = bitcast[DType.int64](plateau.lr) if plateau_on else Int64(0)
    St[unsafe_offset=FS_PL_BEST] = bitcast[DType.int64](plateau.best) if plateau_on else Int64(0)
    St[unsafe_offset=FS_PL_BAD] = Int64(plateau.bad) if plateau_on else Int64(0)
    St[unsafe_offset=FS_PL_COOL] = Int64(plateau.cool) if plateau_on else Int64(0)
    source_part_store(ProgramTrainingSource(), St.unsafe_offset(FS_SOURCE))
    St[unsafe_offset=FS_ARRAY_BATCH] = Int64(next_batch)
    St[unsafe_offset=FS_ARRAY_PART] = _f32_word(part) if next_batch > 0 else Int64(0)
    St[unsafe_offset=FS_ARRAY_SHARDS] = Int64(L)
    if amp and amp_cell != dummy_ptr():
        var cw = List[Float32]()
        amp_cell_read(ex, amp_cell, cw)
        model_amp_state_write(St, cw)
    elif amp:
        _amp_state_clear(St)
    var pp = Pointer[FitPlan, MutUntrackedOrigin](unsafe_from_address=plan)
    var hook = Pointer[FitCheckpointHook, MutUntrackedOrigin](unsafe_from_address=pp[].hook)
    hook[].n_run = start + n_done
    fit_checkpoint_call(pp[].hook)


def _fit_opt_skip(St: IP64, resume: Bool, counted: Int) -> Int:
    """amp-fix (2026-12-08): the optimizer steps a scaled fit SKIPPED before this call: `counted` (the optimizer steps
    the position counts, rate_first - 1) less the TRUE step count the state carries (autograd/amp_words.mojo
    AMP_PART_TAKEN), or the skipped count an older state carries (flags without AMP_PART_TAKEN; 0 for every state
    whose fits never skipped a step). 0 for a fit that does not resume. Clamped to [0, counted] (a resume with another
    accumulation_steps counts its position anew). Once a call, host words."""
    if not resume:
        return 0
    var w3 = Int(St[unsafe_offset=FS_AMP + 3])
    var skip = counted - w3 if (Int(St[unsafe_offset=FS_AMP]) & AMP_PART_TAKEN) != 0 else w3
    return max(0, min(skip, counted))


def _fit_taken_store(St: IP64, taken: Int, skip: Int):
    """amp-fix: a fit without the scaler carries the optimizer's TRUE step count forward (`taken`) when steps were
    skipped before it (skip > 0), else clears the form (the fourth word 0: no step skipped; every state whose fits
    never skipped keeps its words 0, as before). The scaler's own words (AMP_PART_SCALER, the scale, the tracker) are
    the caller's. Host words, once a call (and once a periodic checkpoint)."""
    if skip > 0:
        St[unsafe_offset=FS_AMP] = St[unsafe_offset=FS_AMP] | Int64(AMP_PART_TAKEN)
        St[unsafe_offset=FS_AMP + 3] = Int64(taken)
    else:
        St[unsafe_offset=FS_AMP] = St[unsafe_offset=FS_AMP] & Int64(AMP_PART_SCALER)
        St[unsafe_offset=FS_AMP + 3] = 0


def _amp_state_clear(St: IP64):
    """An AMP fit without the scaler clears the scaler's words of the training state (the true step count, when an
    earlier scaled fit skipped steps, stays: `_fit_taken_store`)."""
    St[unsafe_offset=FS_AMP] = St[unsafe_offset=FS_AMP] & Int64(AMP_PART_TAKEN)
    St[unsafe_offset=FS_AMP + 1] = 0
    St[unsafe_offset=FS_AMP + 2] = 0


def model_amp_state_write(St: IP64, cw: List[Float32]):
    """lane mixed-precision: the scaler's state and the taken steps' products from the cell's words `cw` into the
    training state, at a scaled fit's end (amp-fix: also the store's settle of a device training session, which keeps
    the cell on the device between steps, sequence/model_train_session_device.mojo): the products, the scale, the
    tracker and the optimizer's TRUE step count (the cell's taken count, AMP_PART_TAKEN). One body."""
    St[unsafe_offset=FS_PW1] = _f32_word(cw[AMP_CELL_PW1])
    St[unsafe_offset=FS_PW2] = _f32_word(cw[AMP_CELL_PW2])
    St[unsafe_offset=FS_MU] = _f32_word(cw[AMP_CELL_MU])  # lane mixed-precision2: NAdam's product of the taken steps
    St[unsafe_offset=FS_AMP] = Int64(AMP_PART_SCALER | AMP_PART_TAKEN)
    St[unsafe_offset=FS_AMP + 1] = _f32_word(cw[AMP_CELL_SCALE])
    St[unsafe_offset=FS_AMP + 2] = Int64(amp_word_int(cw, AMP_CELL_TRACKER))
    St[unsafe_offset=FS_AMP + 3] = Int64(amp_word_int(cw, AMP_CELL_TAKEN))


@always_inline
def _amp_scaled_step[E: Exec](
    mut ex: E, cfg: FitConfig, lr: Float32, P: FP, Gr: FP, s1: FP, s2: FP, s3: FP, n: Int, cell: FP, lamb: NnLamb,
    opt2: Bool, part: Int,
) raises:
    """lane mixed-precision2 (the AMP instance's scaled fits only): GradScaler.step for the fit's one parameter group
    (RAdam / Adadelta when `opt2`, LAMB, every op_opt kind including NAdam), skipped on the device when a gradient was
    not finite, then GradScaler.update (not after apply_gradients, as the first lane's step). Adafactor's per-tensor
    steps are the loop's (amp_adafactor_update)."""
    if opt2:
        amp_step2(ex, cfg.opt, lr, P, Gr, s1, s2, n, cell)
    elif cfg.opt.kind == NN_OPT_LAMB:
        amp_step_lamb(ex, cfg.opt, lr, P, Gr, s1, s2, n, cell, lamb)
    else:
        amp_step(ex, cfg.opt, lr, P, Gr, s1, s2, s3, n, cell)
    if part != STEP_PART_APPLY:
        amp_update(ex, cell, cfg.amp)


@always_inline
def _fit_batch_backward[E: Exec, keep_loss: Bool, T: _ForwardTopology](
    mut tape: Tape, mut ex: E, spec: ModelSpec, cfg: FitConfig, P: FP, Gr: FP, xb: FP, yb: FP, B: Int, D: Int,
    TW: Int, blens: Optional[FP], step: Int, topology: T, token: Bool, ctc: Bool,
    ctc_dims: Tuple[Int, Int], curve_word: FP, loss_word: FP, rt: Int = 0, rules_scratch: Int = 0, kept_dst: Int = 0,
    x_grad: Int = 0,
) raises:
    """One training batch's forward, loss and backward into Gr, the body of `_model_fit_state`'s batch loop (moved
    here unchanged by lane p090n-step, so the fit and the stepped call run one body): the batch's rows xb (B, D)
    and target rows yb (B, TW) are recorded on the tape in training mode (dropout keyed by the fit's seed and
    `step`), the loss is the fit's loss (_fit_loss), the backward runs the model's rules, and `curve_word`
    receives the batch's curve word (the loss times its rows for a mean, model_curve_factor). With `keep_loss`
    (the stepped instance only) `loss_word` also receives the loss itself, before the backward. `rt` and
    `rules_scratch` are the block kinds' runtime and its rules scratch (lane p090n-blocks; 0 for a model without
    block kinds or tied heads); the caller folds a tied head's gradient after this returns. `x_grad` (lane w914, the
    stepped instance only): where the gradient of the batch's inputs is written (B x D), `dummy_ptr()`'s address when it
    is not asked (a fit gives none and reads none)."""
    tape.reset()
    var x: Tensor
    comptime if keep_loss:  # (the stepped instance alone; every fit compiles the line it had)
        # lane w914: the batch's inputs are a differentiable leaf when their gradient is asked, written at x_grad; else the
        # leaf they were (lane w927a: the same one record call, no branch in the batch loop)
        x = tape.variable_maybe_into(ex, xb, FP(unsafe_from_address=x_grad), B, D, x_grad != Int(dummy_ptr()))
    else:
        x = tape.variable(ex, xb, B, D, False)
    var target = tape.variable(ex, yb, B, TW, False)
    var out = _model_forward_prepared(tape, ex, spec, P, Gr, x, True, cfg.seed, step, topology, blens)
    # lane ag-pass6-fold (PASS6 idea H(1)): the loss's own fold
    # launch stores the batch's curve word mul(loss, B), the word
    # tape.scale stores; cross-entropy's loss is not a fold
    # output (a scale of one), so it keeps the two launches below
    if cfg.loss != LOSS_CROSS_ENTROPY and not token and not ctc:  # nn-losses-2: ctc's curve word is the scale below
        tape.arm_fold_word(curve_word, model_curve_factor(cfg, B))
    var loss = _fit_loss(tape, ex, cfg, spec, P, Gr, out, target, True, ctc_dims, rt, kept_dst)
    var word_done = tape.disarm_fold_word(loss)
    if kept_dst != 0:
        # lane w600a: a masked or class-weighted cross_entropy's curve words are the loss op's own fold, written at
        # kept_dst ([kept terms' sum, kept weights' sum]: the epoch divides their sums, torch's mean over the epoch's
        # kept targets); the scale and copy below are not run for it (two launches fewer)
        word_done = True
    comptime if keep_loss:
        # lane p090n-step: the batch's loss as the loss op wrote it (train_step and loss_and_grads return it)
        _copy(ex, loss_word, tape.value(loss), 1)
    comptime if T.AMP:
        # lane mixed-precision (the AMP instance only; T is _ModelForwardTopology, AMP False, for every other fit):
        # GradScaler.scale(loss) when the scaler is on, then the backward with the cast nodes' rule. The loss and
        # its curve word stay unscaled (the product is a new node; `loss` is unchanged).
        var root = loss
        if topology.amp_cell() != 0:
            root = amp_scale_loss(tape, ex, loss, FP(unsafe_from_address=topology.amp_cell()))
        tape.backward_scalar_with_rules(ex, root, AmpRules(ModelRules(rules_scratch)))
        if not word_done:
            var scaled_word = tape.scale(ex, loss, model_curve_factor(cfg, B))
            _copy(ex, curve_word, tape.value(scaled_word), 1)
        return
    if spec.version == SPEC2_VERSION:
        # the rank-N lanes' custom tags (conv2d, pools) beside NeuralRules; lane neural-blocks:
        # ModelRules is RankNRules plus the import family (the block activations, the attention
        # mask, the embedding's ids) and the recurrent layer's rules; RankNRules' tags unchanged
        tape.backward_scalar_with_rules(ex, loss, ModelRules(rules_scratch))
    else:
        tape.backward_scalar_with_rules(ex, loss, NeuralRules())
    if not word_done:
        # the batch's loss times its rows, for the epoch's weighted mean
        var weighted = tape.scale(ex, loss, model_curve_factor(cfg, B))
        _copy(ex, curve_word, tape.value(weighted), 1)


def _model_fit_state[
    E: Exec, grouped: Bool, streamed: Bool, adafactor: Bool = False, stepped: Bool = False, planned: Bool = False,
    T: _ForwardTopology = _ModelForwardTopology,
](
    mut ex: E, spec: ModelSpec, cfg_in: FitConfig, X: CastIn, Y: CastIn, N: Int, Pio: FP, curve: FP,
    Mio: FP, Vio: FP, St: IP64, curve_prev: FP, resume: Bool,
    validation: Optional[FitValidation], codes_dev: Int, lengths: Optional[FP],
    target_lengths: Optional[FP], loop_words: Int, Wio: Int, stream_address: Int, max_steps: Int,
    source_out: Int, part: Int = 0, step_loss: Int = 0, step_grads: Int = 0, session: Int = 0, plan: Int = 0,
) raises -> Int:
    """Train the model on X (N, n_inputs) and Y; returns the epochs run.

    `loop_words` (lane alm-neural, 2026-11-24): the address of the fit
    loop's record words (sequence/fit_loop_words.mojo), or 0. The loop
    region is the epoch loop: the clock is read once before epoch 0's first
    launch (after the uploads, allocations and tapes) and once after the
    first existing `ex.sync()` that follows the loop (the validation
    readback's, else the parameter readback's): no synchronization added,
    nothing inside the loop; its iterations are the epochs executed in
    this call (before a restore of the best epoch).

    X and Y are the caller's arrays as they are (core/cast_in.mojo): any
    accepted dtype in C or Fortran order, cast to row-major float32 on the
    executor (autograd/cast_ops.mojo upload_cast; float32 C order is the
    plain upload). Y is (N, out) for TARGET_DENSE, or N C-contiguous int32
    class codes (their bits in float32 words) for TARGET_CODES (one-hot
    target) and TARGET_CODE_VALUES (the codes as the (N, 1) float target). Pio holds the starting
    parameters when cfg.init is False and receives the trained ones;
    curve[0:epochs run] receives each epoch's mean loss (the batch losses
    weighted by their row counts, a blocked fold, divided by N).

    Each epoch draws its row order on the executor (the MLP's keyed
    permutation, OP_MLP_PERM with mlp_epoch_key) or keeps the identity
    order; each batch gathers its rows, records the forward and the loss,
    runs backward into the gradient vector and one optimizer step
    (sequence/recurrent.mojo opt_step). With patience > 0 training stops
    after `patience` epochs whose loss did not improve on the best by more
    than tol (one word read back per epoch).

    Mio and Vio (n_params each) receive the optimizer's two state buffers
    (the momentum buffer, or Adam's first and second moments) and St the
    FIT_STATE_WORDS counters. With `resume` they are also the starting
    state: training continues at epoch St[FS_EPOCH] and step St[FS_STEP]
    with the first fit's seed, Pio holds the parameters (cfg.init must be
    False), curve_prev holds the St[FS_EPOCH] earlier epochs' losses and
    curve receives all of them, the earlier ones first. Without `resume`,
    curve[0:epochs run] receives this fit's.

    `codes_dev` (lane migrate-neural-2): the N class codes already in an
    executor buffer (the label sort wrote them there); Y is then not read.
    The codes feed the same one-hot launch, so the same words.

    `lengths` (lane seq-blocks-3): N float32 sequence lengths on the host, one
    a row, for the recurrent layers (model_lengths_check admits them). They
    are uploaded once, gathered in each epoch's row order with one launch and
    read by every batch's recurrent layers (autograd/model_blocks.mojo
    block_recurrent: packed-sequence steps).

    `streamed` (lane stream-fits): the instance of `model_fit_state_source`;
    `stream_address` is its BatchSource, `max_steps` its batch cap (0: none)
    and `source_out` its two position words. Every `comptime if streamed`
    below is that instance's only difference; the array instances
    (streamed False) compile the loop as it was.

    `stepped` (lane p090n-step): the instance of `model_step_state`, one
    batch of the caller's N rows read in place (no gathered copy), its
    `part` and its loss and gradient addresses (documented there). Every
    `comptime if stepped` below is that instance's only difference in the
    loops; the fits' instances (stepped False) compile them as they were.
    The setup's tests of `no_batch` run once a call.

    `session` (lane p090n-resident, the stepped instance only; 0 for every
    fit): model_step_state's. The parameters and the optimizer buffers are
    the session's, used in place on every column and for every layer
    kind (lane p090n-bytelm2: the block kinds' and the lm_head's device
    views take storage the executor does not own as a non-owning view,
    autograd/block_step_ops.mojo _view, so nothing is copied). The fits
    pay one Bool test a call for it (`on_session`).

    `T` (lane mixed-precision): the forward's topology. _ModelForwardTopology
    for every fit, step and session compiled without autocast or
    grad_scaler: every `comptime if T.AMP` below is absent from that
    instance, which compiles the loop as it was. _AmpTrainTopology is the
    AMP instance (autograd/amp.mojo), chosen once a call by
    _dispatch_fit_state: the autocast casts in the forward, the loss scale
    before the backward, the unscale after it, the gated step and the scale
    update, all on the executor with nothing read back inside the loop.

    `planned` (lane dist-train, 2026-12-07): the instance of a fit with a FitPlan (`plan`, autograd/model_fit_plan.mojo
    THE FIT PLAN) or one resumed inside an epoch (THE ARRAY POSITION), an array fit only. Every
    `comptime if planned` below is its only difference; the other instances compile the loop as they were. With L
    logical shards each batch is `_fit_shard_waves` (THE DEVICE-COUNT RULE) instead of the one-batch body; with
    `every` a checkpoint is written every `every` batches (`_fit_period_checkpoint`); a resumed state's
    FS_ARRAY_BATCH starts the first epoch at that batch.

    THE DEVICE-COUNT RULE (identical). With logical_shards L the fit's bits depend on L, never on the device count
    D (1 <= D <= L): the shards, their rows, their dropout keys (step L + s), the fold order (ascending shard) and
    each shard's arithmetic are the same whichever rank runs a shard, every rank runs the same kernels, and the one
    optimizer step runs on rank 0. So fit(devices=[0], logical_shards=L) on one GPU, on two, or on the CPU library
    (devices=(0,)) give the same parameters, and a checkpoint taken on D devices resumes on any other D' <= L with
    the same bits (the checkpoint holds no device id; FS_ARRAY_SHARDS records L). A fit WITHOUT devices is the
    one-batch body: one backward over the whole batch, a different fold of the same gradient, so it equals the
    planned fit only for L = 1 (one shard, weight 1, the same dropout key) up to the sign of an exactly zero
    gradient word (the fold adds it to +0). Changing L changes the fold: the run continues, its bits differ from an
    uninterrupted run with the old L. This is DistributedProgram's rule (autograd/distributed_program.mojo: logical
    microbatches never depend on GPU count).
    """
    var stream = Pointer[BatchSource, MutUntrackedOrigin](unsafe_from_address=stream_address)
    var cfg = cfg_in.copy()
    var start = 0
    var step = 0
    # the generic EpochMonitor block (autograd/epoch_monitor.mojo, lane rnn-parity-c): scikit-learn's
    # `loss > best - tol` stall rule, the one the recurrent estimators' rnn_fit runs; FS_STALL / FS_BEST resume it
    var monitor = EpochMonitor(Float64(cfg.tol), cfg.patience)
    var st = OptState()
    var plateau = NnPlateau(Float64(cfg.lr))
    if resume:
        if cfg.init:
            raise Error("model fit: resuming continues from the saved parameters (init must be 0)")
        if St[unsafe_offset=FS_VALID] != 1 or Int(St[unsafe_offset=FS_OPT]) != cfg.opt.kind or Int(St[unsafe_offset=FS_NPARAMS]) != spec.n_params:
            # AGENTS.md part 2: a refusal names the supported alternative (lane audit-o2): a model that has
            # parameters but no fit of its own (load_state_dict, params_) trains them with a fresh optimizer through
            # fit without resume, which starts from them
            raise Error("model fit: resume needs the training state of an earlier fit of this model "
                        + "with the same optimizer; to train the current parameters with a fresh optimizer state, "
                        + "fit without resume")
        start = Int(St[unsafe_offset=FS_EPOCH])
        step = Int(St[unsafe_offset=FS_STEP])
        monitor = EpochMonitor.resumed(Float64(cfg.tol), cfg.patience, bitcast[DType.float64](St[unsafe_offset=FS_BEST]),
                                       Int(St[unsafe_offset=FS_STALL]))
        st.pw1 = _word_f32(St[unsafe_offset=FS_PW1])
        st.pw2 = _word_f32(St[unsafe_offset=FS_PW2])
        st.mu_prod = _word_f32(St[unsafe_offset=FS_MU])
        cfg.seed = (UInt64(St[unsafe_offset=FS_SEED_HI]) << 32) | UInt64(St[unsafe_offset=FS_SEED_LO])
        if St[unsafe_offset=FS_PL_LR] != 0:
            plateau.lr = bitcast[DType.float64](St[unsafe_offset=FS_PL_LR])
            plateau.best = bitcast[DType.float64](St[unsafe_offset=FS_PL_BEST])
            plateau.bad = Int(St[unsafe_offset=FS_PL_BAD])
            plateau.cool = Int(St[unsafe_offset=FS_PL_COOL])
        if start < 0 or step < 0 or start + cfg.epochs >= MODEL_MAX_ROWS:
            raise Error("model fit: the saved epoch and step counters are out of range")
    # lane dist-train: the planned instance's words (THE FIT PLAN), read once a fit; 0 for every other instance
    var plan_shards = 0
    var plan_every = 0
    var start_batch = 0
    var part_carry = Float32(0)
    comptime if planned:
        if plan != 0:
            var pp = Pointer[FitPlan, MutUntrackedOrigin](unsafe_from_address=plan)
            plan_shards = pp[].logical_shards
            plan_every = pp[].every
            if plan_shards < 0 or plan_every < 0 or (plan_shards == 0 and len(pp[].replicas) > 0):
                raise Error("RuntimeError: mojolearn core: damaged fit plan words")
            if plan_shards > 0 and 1 + len(pp[].replicas) > plan_shards:
                raise Error("ValueError: Sequential.fit requires 1 <= devices <= logical_shards")
            if plan_every > 0 and pp[].hook == 0:
                raise Error("RuntimeError: mojolearn core: a periodic checkpoint without its writer")
            comptime if streamed or stepped:
                # lane driver-gaps: a source fit keeps its position in the source part and a step ends no epoch; their
                # plan is devices and logical shards only (the member refuses checkpoint_every there first)
                if plan_every > 0 or plan_shards < 1:
                    raise Error("ValueError: checkpoint_every applies to a fit on arrays; a fit from a source or a "
                                + "training step takes devices and logical_shards")
        comptime if not streamed and not stepped:
            if resume:
                start_batch = Int(St[unsafe_offset=FS_ARRAY_BATCH])
                part_carry = _word_f32(St[unsafe_offset=FS_ARRAY_PART])
                if start_batch < 0:
                    raise Error("model fit: the saved batch position is out of range")
    check_fit(spec, cfg, N)
    # lane p090n-loss2: a labels fit whose labels held ignore_index trains the masked form of its loss, a code past
    # every older one (model_loss reaches it at the end of its chain): one Bool test a call, nothing a batch
    # lane w600a (S2): a fit compiled with weight= (per-class weights) trains the same masked form, its target rows
    # weighted by class (autograd/nn_losses3.mojo nn_masked_class_loss): one length test a call when unweighted
    var weighted = len(cfg.class_weight) > 0
    if weighted:
        # lane w1369: a weight an output of the elementwise classification losses, on one row of outputs a sample
        if (cfg.loss == LOSS_BCE or cfg.loss == LOSS_BCE_WITH_LOGITS or cfg.loss == LOSS_MULTILABEL_SOFT_MARGIN
                or cfg.loss == LOSS_MULTI_MARGIN):
            if spec.version == SPEC2_VERSION and spec.out_shape[spec.n_layers() - 1].ndim != 1:
                raise Error("ValueError: Sequential.fit: the loss's weight= weighs the outputs of a model with one row "
                            + "of outputs a sample; flatten() the output first")
        elif (cfg.loss != LOSS_CROSS_ENTROPY and cfg.loss != LOSS_NLL) or cfg.target != TARGET_CODES:
            # (lane w650: the weight is the loss object's, CrossEntropyLoss(weight=) / NLLLoss(weight=); the texts only)
            raise Error("ValueError: Sequential.fit: a loss weight= weights the classes of CrossEntropyLoss or NLLLoss "
                        + "on class labels (one label a sample)")
        if len(cfg.class_weight) != spec.out_features():
            raise Error("ValueError: Sequential.fit: the loss's weight= holds " + String(len(cfg.class_weight))
                        + " weights; the model scores " + String(spec.out_features()) + " classes (one weight a "
                        + "class, as torch's weight)")
    # lane w600a (merging w601a): cross_entropy keeps its code and its class-code target, and model_loss runs the ONE
    # class-code body (Tape.cross_entropy_classes) for a masked or weighted fit; nll's masked form is its own code
    if (cfg.masked or weighted) and cfg.loss == LOSS_NLL:
        cfg.loss = LOSS_NLL_IGNORE
    var cw_dev = dummy_ptr()
    if weighted:
        # uploaded ONCE a fit (the executor's words; host or device), read by every batch's loss in place
        cw_dev = ex.alloc(len(cfg.class_weight))
        ex.upload(cw_dev, FP(unsafe_from_address=Int(cfg.class_weight.unsafe_ptr())), len(cfg.class_weight))
        cfg.class_weight_dev = Int(cw_dev)
    var D = spec.n_inputs
    var O = spec.out_features()
    var np_ = spec.n_params
    var bs = cfg.batch if cfg.batch < N else N
    # lane w1359: an unshuffled fit's batches, as a step's (lane p090n-step), are the rows as they lie, read in place: no
    # order words, no permuted copy, no gather (an array fit's and a step's word; a streamed fit's rows are its source's)
    var in_place = not cfg.shuffle
    comptime if stepped:
        in_place = True
    # lane stream-fits: the third optimizer state buffer (centered RMSprop's momentum buffer, optimizer_w_)
    var three = nn_opt_keeps_third(cfg.opt.kind, cfg.opt.flags)
    if three and Wio == 0:
        raise Error("model fit: centered RMSprop keeps a third optimizer state buffer; its address is missing")
    var has_lens = Bool(lengths)
    var pad = 0  # streamed: every batch padded to the model's sequence length
    var dX = dummy_ptr()
    # lane p090n-step: apply_gradients reads no batch (the gradient is the caller's); False for every fit
    var no_batch = False
    comptime if stepped:
        no_batch = part == STEP_PART_APPLY
    # lane p090n-resident: the model's training session (docstring); False for every fit, decided once a call
    var sess = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=session)
    var on_session = False
    var session_opt = False  # the optimizer buffers are the session's too (not for evaluate's scratch state)
    comptime if stepped:
        on_session = session != 0
        session_opt = on_session and part != STEP_PART_EVAL
    comptime if streamed:
        if (cfg.patience > 0 or cfg.sched == NN_SCHED_PLATEAU) and not validation:
            raise Error("ValueError: Sequential.fit(source=) monitors validation_data for early stopping "
                        + "(n_iter_no_change) and reduce_on_plateau: a pass over the source split across calls has "
                        + "two partial training means, so the training loss is not a monitor a resume repeats")
        if cfg.loss == LOSS_CTC:
            raise Error("ValueError: Sequential.fit(source=) does not train the ctc loss: it reads each sample's "
                        + "label sequence AND its target length, and a source's target row holds no target length")
        var steps = model_sequence_steps(spec, "Sequential.fit(source=)")
        var F = stream[].width
        if steps > 0:
            # a recurrent layer reads the padded sequences, masked by each record's length
            if steps < stream[].max_len or D != steps * F:
                raise Error("ValueError: Sequential.fit(source=): the model reads sequences of " + String(steps)
                            + " steps of " + String(D // steps if steps > 0 else D) + " features; the source's "
                            + "records have up to " + String(stream[].max_len) + " steps of " + String(F))
            pad = steps
            has_lens = True
        elif stream[].min_len != stream[].max_len or D != stream[].max_len * F:
            raise Error("ValueError: Sequential.fit(source=): a model without recurrent layers reads records of one "
                        + "length, " + String(D) + " values each; the source's records have "
                        + String(stream[].min_len) + " to " + String(stream[].max_len) + " steps of " + String(F)
                        + " features")
        else:
            pad = stream[].max_len
    else:
        if not no_batch:  # once a call (lane p090n-step: True for every fit)
            if X.rows != N or X.cols != D:
                raise Error("model fit: X must be (n_samples, " + String(D) + ")")
            dX = ex.alloc_unfilled(N * D)  # (the cast writes it whole)
            upload_cast(ex, dX, X)
    var dLen = dummy_ptr()
    var Lp = dummy_ptr()
    comptime if streamed:
        if has_lens:
            Lp = ex.alloc(bs)  # the batch's lengths, uploaded with it
            if validation and not validation.value().lengths:
                raise Error("ValueError: Sequential.fit(source=): the records are masked by their lengths, so "
                            + "validation_data takes (X, y, lengths)")
    else:
        if has_lens:
            # lane rnn-parity-c: validation rows carry their own lengths (validation_data=(X, y, lengths)), checked
            # below
            if validation and not validation.value().lengths:
                raise Error("ValueError: model fit: with lengths, validation_data takes (X, y, lengths)")
            if Int(lengths.value()) >= 0:  # (lane w1198: lengths in a slot were checked there by the member)
                model_lengths_check(spec, lengths.value(), N, "fit")
            dLen = ex.alloc(N)
            ex.take(dLen, lengths.value(), N)
            Lp = dLen  # (the rows as they lie: an unshuffled fit's order and a step's)
            if not in_place:
                Lp = ex.alloc(N)
    # the batch target's width: the outputs, or 1 for the class codes of the
    # fused cross-entropy (no one-hot target)
    var TW = 1 if _fused_codes(cfg) else O
    # lm_head (lane neural-blocks-3-lm): one token id per row of the head's input sample
    var token = cfg.loss == LOSS_TOKEN_CROSS_ENTROPY
    if token:
        TW = spec.in_shape[spec.n_layers() - 1].rows()
    # nn-losses-2 begin: ctc's batch target is the packed (N, 2 + S) rows; Y is the (N, S) float32 labels, checked
    # on the host with the target lengths (and the input lengths) before anything is uploaded
    var ctc = cfg.loss == LOSS_CTC
    # (lane w1183) or, labels on the executor (float32 or int32) or target lengths in a slot (an address below 0): cast and
    # packed there, and the packed rows checked there, before a batch reads them
    var ctc_there = False
    var ctc_S = 0
    # (T, C) of the ctc output, resolved once per fit (lane nn-integrate: _fit_loss resolved it every batch)
    var ctc_dims = (0, 0)
    if ctc and not no_batch:  # lane p090n-step: apply_gradients reads no labels
        var dims = model_ctc_dims(spec)
        ctc_dims = dims
        if validation:
            raise Error("ValueError: model fit: validation_data with the ctc loss is not supported")
        if not target_lengths:
            raise Error("ValueError: model fit: the ctc loss needs target_lengths, one a sample")
        if has_lens and spec.sample.d[0] != dims[0]:
            raise Error("ValueError: model fit: with lengths, ctc needs one output step per input step ("
                        + String(spec.sample.d[0]) + " input steps, " + String(dims[0]) + " output steps)")
        if Y.rows != N or (Y.kind != CAST_KIND_FLOAT and not Y.there) or Y.itemsize != 4 or not Y.is_c_order():
            raise Error("model fit: ctc targets must be the (n_samples, max target length) C-contiguous float32 labels")
        ctc_S = Y.cols
        ctc_there = Y.there or Int(target_lengths.value()) < 0
        if not ctc_there:
            ctc_admit(FP(unsafe_from_address=Y.addr), target_lengths.value(), lengths, N, ctc_S, dims[0], dims[1],
                      ctc_blank_of(cfg.huber_delta))
        TW = ctc_S + 2
    elif target_lengths:
        raise Error("ValueError: model fit: target_lengths apply to the ctc loss")
    # nn-losses-2 end
    # THE STORED TARGET WIDTH (lane audit-tfix4, 2026-12-06). A loss that reads one-hot rows of class codes (nll, the
    # masked cross_entropy / nll of ignore_index, multi_margin: TARGET_CODES and not the fused cross_entropy) trains on
    # (B, O) rows, but the array fit made them for the WHOLE fit once, N x O words on the device (and nv x O for
    # validation): a 63,490-row fit of 63,488 classes asked Metal for 16 GB (test_sequential_native_buffers, from
    # 8a405c4cf7). Such a fit now keeps the N codes as float values (SW = 1, OP_ONE_HOT's i1 = 1 words) and expands
    # each batch's gathered codes to its (B, O) rows in one OP_ONE_HOT launch (its i1 = 2 form), as the streamed fit
    # already did (`one_hot`, `yc`): memory N x O -> N + bs x O, one launch a batch more for those fits only, the same
    # 0/1 words in the same rows (bits unchanged on every column: the loss reads identical target words). The stepped
    # instance keeps its caller's batch as it was (model_step_class_targets admits and expands one batch of rows).
    var expand = False
    comptime if not streamed and not stepped:
        # LOOP-NEURAL (2026-12-06): only when the whole fit's N x TW one-hot words pass the gather-epoch memory rule
        # (gather_epoch_fits: over GATHER_EPOCH_MAX_BYTES, 1 GiB); below it they are made once a fit, as at
        # f2ed0dbf1e, and no batch pays the extra launch. A memory rule, not a shape rule.
        expand = (cfg.target == TARGET_CODES and not _fused_codes(cfg) and not token and not ctc
                  and not gather_epoch_fits(N, TW))
    var SW = 1 if expand else TW
    var dY = dummy_ptr()
    var step_classes = False  # lane care-2-neural: a step's class indices are admitted on the device (flag word)
    comptime if streamed:
        # lane stream-fits: the targets come with each batch (one row of floats a record): a dense loss reads O
        # words a record; cross_entropy and bce_with_logits read one class index, admitted once a fit
        if stream[].spec.target != BS_FIELD_TARGETS:
            raise Error("ValueError: Sequential.fit(source=) needs the source's target='targets'")
        if token:
            # lane stream-fits-2: a record's target row is its token ids (float32 words, whole numbers below the
            # head's vocabulary): the words _token_ids makes from an array's int32 ids
            if stream[].twidth != TW:
                raise Error("ValueError: Sequential.fit(source=): token_cross_entropy reads " + String(TW)
                            + " token ids a record; the source's targets have width " + String(stream[].twidth))
            # whole numbers >= 0, as the array fit admits int32 ids (the head reads them against its vocabulary)
            _ = batch_source_class_scan(stream[], 0, "Sequential.fit(source=)")
        elif cfg.target == TARGET_DENSE:
            if stream[].twidth != TW:
                raise Error("ValueError: Sequential.fit(source=): the model has " + String(TW) + " outputs; the "
                            + "source's targets have width " + String(stream[].twidth))
        else:
            if stream[].twidth != 1:
                raise Error("ValueError: Sequential.fit(source=): a classification loss reads one class index a "
                            + "record (targets of width 1); the source's targets have width "
                            + String(stream[].twidth))
            batch_source_check_classes(stream[], 2 if cfg.target == TARGET_CODE_VALUES else O,
                                       "Sequential.fit(source=)")
    else:
        comptime if stepped:
            # lane care-2-neural: one more zero-filled word, the class-index flag (model_step_class_targets)
            dY = ex.alloc(N * TW + 1)
        else:
            dY = ex.alloc(N * SW)
        if no_batch:
            pass  # lane p090n-step: apply_gradients reads no targets (one test a call; False for every fit)
        elif token:
            _token_ids(ex, Y, N, TW, dY, "model fit: y", _x(spec.xargs, spec.n_layers() - 1, 0), cfg)
        # nn-losses-2 begin: the target rows, one pack launch once per fit
        elif ctc:
            var dLab = ex.alloc(N * ctc_S)
            upload_cast(ex, dLab, Y)  # (host float32 labels: the one upload)
            var dTL = ex.alloc(N)
            ex.take(dTL, target_lengths.value(), N)
            var in_lens = Optional[FP](dLen) if has_lens else Optional[FP]()
            ctc_pack_targets(ex, dY, dLab, dTL, in_lens, N, ctc_S, ctc_dims[0])
            ex.free(dLab)
            ex.free(dTL)
            if ctc_there:
                var words = embedding_check_words(N * TW)
                var flags = ex.alloc(N * TW)
                var scratch_a = ex.alloc(words)
                var scratch_b = ex.alloc(words)
                ctc_refuse_fit_rows(ex, dY, N, TW, ctc_dims[0], ctc_dims[1], ctc_blank_of(cfg.huber_delta), flags,
                                    scratch_a, scratch_b)
                ex.free(flags)
                ex.free(scratch_a)
                ex.free(scratch_b)
        # nn-losses-2 end
        elif cfg.target == TARGET_CODES or cfg.target == TARGET_CODE_VALUES:
            comptime if stepped:
                # lane p090n-step: a step's class indices (the binding's float32 copy), expanded to the fit's target
                # words (lane care-2-neural: and admitted in that launch; refused after the setup sync below)
                # (lane w695) compile's ignore_index admitted as the ignored code where the masked class-code loss
                # reads the codes (`model_step_class_targets`' note); every other step reads the same words as before
                var ignore_on = ((cfg.loss == LOSS_CROSS_ENTROPY or cfg.loss == LOSS_NLL)
                                 and (cfg.masked or len(cfg.class_weight) > 0))
                model_step_class_targets(ex, Y, N, TW, cfg.target, O, dY, ignore_on, cfg.ignore_index)
                step_classes = True
            else:
                # the codes' int32 bits travel in float32 words (op_one_hot reads them)
                var dC: FP
                if codes_dev != 0:
                    dC = FP(unsafe_from_address=codes_dev)
                else:
                    if Y.count() != N or Y.kind != CAST_KIND_SIGNED or Y.itemsize != 4 or not Y.is_c_order():
                        raise Error("model fit: the class codes must be N C-contiguous int32")
                    dC = ex.alloc(N)
                    ex.upload(dC, FP(unsafe_from_address=Y.addr), N)
                # (SW = 1 for an expanded fit: the codes as float values, expanded a batch at a time below)
                var oh = Args()
                oh.p0 = dC
                oh.p1 = dY
                oh.i0 = SW
                oh.i1 = 1 if (cfg.target == TARGET_CODE_VALUES or SW == 1) else 0
                ex.launch[OP_ONE_HOT](oh, N * SW)
        else:
            if Y.rows != N or Y.cols != O:
                raise Error("model fit: y must have " + String(O) + " outputs per row")
            upload_cast(ex, dY, Y)
    # lane p090n-resident: the session's parameters in place (lane p090n-bytelm2: for every layer kind and column)
    var P = FP(unsafe_from_address=sess[unsafe_offset=SESSION_P]) if on_session else ex.alloc(np_)
    if cfg.init:
        model_init_params(ex, spec, P, cfg.seed)
    elif not on_session:
        ex.upload(P, Pio, np_)
    var Gr = ex.alloc(np_)
    # Lane seq-blocks-3: state words (a batch norm's running statistics) live in the parameter vector, so
    # checkpoints, state_dict and the digest carry them, but the optimizer must not move them: their gradient
    # words are zero (filled once; no rule writes them) and each step restores them from Sv after opt_step,
    # undoing a weight decay. Two copy launches a state range a step; none for a model without state.
    var ranges = model_state_ranges(spec)
    var n_state = 0
    for r in range(len(ranges) // 2):  # driver-loop: over state ranges (description metadata)
        n_state += ranges[2 * r + 1]
    var Sv = dummy_ptr()
    if n_state > 0:
        Sv = ex.alloc(n_state)  # (Gr's state words are the zeros `alloc` filled: one fill, not two)
    # lane p090n-resident: the session's optimizer buffers in place (s3 only when the optimizer keeps it)
    var s1 = FP(unsafe_from_address=sess[unsafe_offset=SESSION_M]) if session_opt else ex.alloc(np_)
    var s2 = FP(unsafe_from_address=sess[unsafe_offset=SESSION_V]) if session_opt else ex.alloc(np_)
    # (lane w1359: no third buffer, no n_params words allocated and filled a call for one: the slot names s1, never read)
    var s3 = s1
    if three:
        s3 = FP(unsafe_from_address=sess[unsafe_offset=SESSION_W]) if session_opt else ex.alloc(np_)
    else:
        comptime if grouped:
            # a parameter group's own flags may ask for the third buffer where compile's do not: storage of its own then
            # (named s1, its update would read and write one word as two)
            for g in range(cfg.groups.groups()):  # driver-loop: over parameter groups (once per fit)
                if nn_opt_keeps_third(cfg.groups.cfgs[g].kind, cfg.groups.cfgs[g].flags):
                    s3 = ex.alloc(np_)
                    break
    if resume:
        # the optimizer buffers where the earlier fit left them (s3 is read only by centered RMSprop, which saves
        # it: nn_opt_keeps_third, lane stream-fits)
        if session_opt:
            pass  # lane p090n-resident: the session holds them, used in place above
        else:
            ex.upload(s1, Mio, np_)
            ex.upload(s2, Vio, np_)
            if three:
                ex.upload(s3, FP(unsafe_from_address=Wio), np_)
    elif cfg.opt.kind == NN_OPT_ADAGRAD and cfg.opt.f2 != Float32(0) and not grouped:
        # torch Adagrad's initial_accumulator_value: the sum starts there (one fill a fit)
        _fill(ex, s2, np_, cfg.opt.f2)
    # lane nn-optim: LAMB's buffers and tensor table, once a fit (nothing for the other optimizers)
    var af_update = dummy_ptr()
    var af_scales = dummy_ptr()
    var af_parts = dummy_ptr()
    comptime if adafactor:
        if len(cfg.af_tensors) == 0:
            raise Error("model fit: Adafactor needs the model's parameter shapes")
        var max_size = 1
        var max_parts = 1
        for j in range(len(cfg.af_tensors)):  # driver-loop: over parameter shapes, once per fit
            var tensor = cfg.af_tensors[j]
            var size = af_elements(tensor[1], tensor[2])
            max_size = max(max_size, size)
            max_parts = max(max_parts, adafactor_partial_words(size))
        af_update = ex.alloc(max_size)
        af_scales = ex.alloc(4)
        af_parts = ex.alloc(max_parts)
    var lamb = NnLamb(ex, cfg.opt, cfg.tensor_offs, np_)
    # lane p090n-optim: compile's training words and radam / adadelta, resolved once a fit (autograd/nn_optim.mojo
    # NnTrainLane; off, allocating nothing, for every fit compiled without them). With accumulation_steps k > 1 the
    # optimizer steps are counted apart from the batches: `rate_first` is the first optimizer step of this call,
    # from the position it starts at (arrays: an epoch's start; a source: its pending position, which must start a
    # group). With k = 1 it is step + 1, the batch counter's, as before.
    var lane_batches = (N + bs - 1) // bs
    comptime if streamed:
        lane_batches = stream[].n_batches
    # (lane w995: the clip reads the parameter tensors, cfg.tensor_offs as NnLamb above: clip_grad_norm_ in the
    # contract's order, the one a bound optimizer's step and the optimizers over arrays take)
    var lane = NnTrainLane(ex, cfg.opt.kind, cfg.clip_norm, cfg.clip_value, cfg.accum, np_, lane_batches,
                           cfg.tensor_offs)
    var rate_first = step + 1
    if lane.accum > 1:
        rate_first = lane.first_step(start, 0)
        comptime if planned:
            # lane dist-train: a resume inside an epoch starts at its saved batch, which must start a group (a
            # periodic checkpoint is taken only at a group's end: the period is a multiple of accumulation_steps)
            if plan_every > 0 and plan_every % lane.accum != 0:
                raise Error("ValueError: Sequential.fit: checkpoint_every=" + String(plan_every)
                            + " must be a multiple of accumulation_steps=" + String(lane.accum)
                            + " (a checkpoint inside a group would lose its accumulated gradient)")
            if start_batch > 0:
                if start_batch % lane.accum != 0:
                    raise Error("ValueError: model fit: the saved position stands at batch " + String(start_batch)
                                + ", inside a group of accumulation_steps=" + String(lane.accum) + " batches")
                rate_first = lane.first_step(start, start_batch)
        comptime if streamed:
            if max_steps > 0:
                raise Error("ValueError: model fit: accumulation_steps > 1 trains whole groups of batches; "
                            + "steps= would stop inside one. Fit whole passes over the source")
            var at = stream[].pending()
            if at[1] % lane.accum != 0:
                raise Error("ValueError: model fit: the source stands at batch " + String(at[1])
                            + ", inside a group of accumulation_steps=" + String(lane.accum)
                            + " batches; resume from a pass's start")
            rate_first = lane.first_step(at[0], at[1])
    # amp-fix (2026-12-08): the optimizer steps a scaled fit skipped before this call (0 unless a state written by a
    # scaled fit that skipped steps is resumed; one read of two state words a call). Every optimizer's step count t is
    # the TRUE count, the counted step less these (`t_opt - opt_skip`, `step - opt_skip` below: Adagrad's lr_decay,
    # NAdam's mu, RAdam's rectification, Adafactor's t, the groups' products), so a resume without the scaler steps
    # at the t torch's optimizer state holds; the schedules and the dropout keys keep the counted step (torch's
    # scheduler counts its calls). `opt_counted` follows the last optimizer step's counted t, for the state's true
    # count at the end (a fit without the scaler carries it forward, _fit_taken_store).
    var opt_skip = _fit_opt_skip(St, resume, rate_first - 1)
    var opt_counted = rate_first - 1
    var best_counted = opt_counted
    # nn-blocks-pgseq begin: the parameter groups, resolved once a fit (nothing without groups): each group's
    # running products from the step count, LAMB's per-run tables, adagrad's starting sums per group
    pgseq_admit_fit(cfg.groups, cfg.sched)
    # Adafactor uses the step count directly and has no beta products to replay on resume.
    # (lane p090n-optim: rate_first - 1 is `step` unless accumulation_steps > 1, then the optimizer steps taken;
    # amp-fix: less the skipped ones, the products of the taken steps)
    var pg_state = PgSeqState(cfg.groups, 0 if adafactor else rate_first - 1 - opt_skip)
    var pg_lamb = PgSeqLamb(ex, cfg.groups)
    var pg_rates = List[Float32](length=cfg.groups.groups(), fill=Float32(0))
    comptime if grouped:  # the loop's instance (model_fit_state)
        if not resume:
            pgseq_fill_accumulators(ex, cfg.groups, s2)
    # nn-blocks-pgseq end
    var didx = dummy_ptr()
    var xb = dummy_ptr()  # a batch's rows: a buffer of their own only where a batch is uploaded or gathered (below)
    var yb = dummy_ptr()
    # lane stream-fits-2: a streamed nll fit uploads each batch's class indices here and makes yb's one-hot rows
    var one_hot = False
    var yc = dummy_ptr()
    comptime if streamed:
        if cfg.target == TARGET_CODES and not _fused_codes(cfg):
            one_hot = True
            yc = ex.alloc(bs)
    if expand:
        # the array fit's expanded targets (THE STORED TARGET WIDTH): the batch's gathered codes, then yb's rows
        yc = ex.alloc(bs)
    # AUTOGRAD_GATHER_EPOCH (autograd/data.mojo, lane ag-pass5-composed): one
    # gather an epoch into a permuted copy when it fits; each batch is then
    # a slice of it (xb and yb point into the copy). The same words.
    var Xp = dummy_ptr()
    var Yp = dummy_ptr()
    var epoch_gather = False
    var n_batches = (N + bs - 1) // bs
    var sliced = in_place  # a batch is a slice of Xp and Yp: the epoch's copy, or the rows themselves
    comptime if streamed:
        n_batches = stream[].n_batches  # xb, yb (and Lp) receive each batch's upload
        xb = ex.alloc(bs * D)
        yb = ex.alloc(bs * TW)
    else:
        epoch_gather = gather_epoch_fits(N, D + SW)
        comptime if stepped:
            # lane p090n-step: the one batch is the caller's rows, read in place (no gathered copy)
            epoch_gather = False
        if in_place:
            Xp = dX
            Yp = dY
            comptime if not stepped:
                # the words a gather stores (op_gather_rows flushes as it loads): whatever layer reads the rows first, an
                # unshuffled fit trains on the words a shuffled one does, as its replicas' gathered rows are. Two launches a
                # fit, on its own copies, in place of the order's and the gathers'
                flush_rows(ex, dX, N * D)
                flush_rows(ex, dY, N * SW)
        else:
            didx = ex.alloc_unfilled(N)
            if epoch_gather:
                sliced = True
                Xp = ex.alloc_unfilled(N * D)
                Yp = ex.alloc_unfilled(N * SW)
            else:
                xb = ex.alloc_unfilled(bs * D)
        if expand or not sliced:
            yb = ex.alloc_unfilled(bs * TW)
    # lane nn-optim: a per-step schedule's rates for every step this fit can run, filled once (host scalars)
    var per_step = nn_sched_per_step(cfg.sched)
    var step0 = step
    var step_lrs = List[Float32]()
    # lane p090n-optim: the optimizer steps this call can run (the batches, or with accumulation_steps k > 1 the
    # groups), from rate_first (step + 1 unless k > 1)
    var rate_count = cfg.epochs * n_batches
    if lane.accum > 1:
        rate_count = cfg.epochs * lane.per_epoch
    if per_step:
        step_lrs = nn_step_lrs(cfg.sched, cfg.lr, cfg.sched_args, rate_first, rate_count)
    # nn-blocks-pgseq: a per-step schedule's rates for every group, filled once (empty without groups)
    var pg_step_lrs = List[List[Float32]]()
    comptime if grouped:
        if per_step:
            for g in range(cfg.groups.groups()):  # driver-loop: over parameter groups (once per fit)
                pg_step_lrs.append(nn_step_lrs(cfg.sched, cfg.groups.lrs[g], cfg.sched_args, rate_first,
                                               rate_count))
    var plateau_on = cfg.sched == NN_SCHED_PLATEAU
    var dloss = ex.alloc(n_batches)
    # lane w600a: a masked or class-weighted cross_entropy (mean) keeps two curve words a batch, the loss op's own fold
    # [kept terms' sum, kept weights' sum] (autograd/tape.mojo cross_entropy_classes `sums_dst`), and the epoch's word
    # is their sums' quotient: torch's loss over the epoch's kept (weighted) targets, not each batch's mean weighted by
    # all its rows. Decided once a fit; every other fit allocates nothing more and keeps its words
    var kept_curve = ((cfg.masked or len(cfg.class_weight) > 0) and cfg.loss == LOSS_CROSS_ENTROPY
                      and cfg.target == TARGET_CODES and cfg.reduction != REDUCTION_SUM
                      # lane w1369: a smoothed loss is two sums, not one fold of kept terms: its epoch word is the
                      # batches' losses weighted by their rows, as every other loss's
                      and cfg.huber_delta >= Float32(0))
    comptime if planned or stepped:
        kept_curve = False  # (the plan's shards are refused for these fits; a step ends no epoch)
    var dkept = dummy_ptr()
    if kept_curve:
        dkept = ex.alloc(2 * n_batches)
    var dcurve = ex.alloc(cfg.epochs)
    var dstep = dummy_ptr()  # lane p090n-step: the stepped instance's batch loss
    var dxg = dummy_ptr()  # lane w914: the gradient of loss_and_grads' inputs
    # (lane w927: decided once a call, so a batch of train_steps tests what it tested before: `grads_only` in the place of
    # its compare with STEP_PART_GRADS, and `x_grad_at`, the unused slot's address when the inputs' gradient is not asked,
    # which no batch tests: lane w927a)
    var x_grad_at = Int(dxg)
    var grads_only = False
    comptime if stepped:
        dstep = ex.alloc(n_batches)  # lane p090n-resident: one loss word a batch (train_steps runs several)
        grads_only = part == STEP_PART_GRADS or part == STEP_PART_GRADS_X
        if part == STEP_PART_GRADS_X:
            dxg = ex.alloc(N * D)
            x_grad_at = Int(dxg)
    var nv = 0
    var vx = dummy_ptr()
    var vy = dummy_ptr()
    var vexpand = False  # the validation codes are expanded a batch at a time into vyb (THE STORED TARGET WIDTH)
    var VW = TW
    var vyb = dummy_ptr()
    var vloss = dummy_ptr()
    var vcurve = dummy_ptr()
    var best_p = dummy_ptr()
    var best_m = dummy_ptr()
    var best_v = dummy_ptr()
    var best_w = dummy_ptr()  # lane stream-fits: the third buffer's best copy (centered RMSprop)
    var vLen = dummy_ptr()
    var best_step = step
    var best_src_epoch = -1  # lane stream-fits-2: the source epoch whose end the kept (best) pass is
    var best_pw1 = st.pw1
    var best_pw2 = st.pw2
    var best_mu = st.mu_prod
    var restore = False
    if validation:
        var v = validation.value().copy()
        nv = v.x.rows
        if nv < 1 or v.x.cols != D or v.y.rows != nv:
            raise Error("validation_data must have matching nonempty rows and the training input width")
        if v.lengths:
            if not has_lens:
                raise Error("ValueError: model fit: validation lengths need the training lengths (fit(..., lengths=))")
            if Int(v.lengths.value()) >= 0:  # (as the training lengths)
                model_lengths_check(spec, v.lengths.value(), nv, "fit (validation_data)")
            # uploaded once in the validation rows' order (the validation batches never shuffle)
            vLen = ex.alloc(nv)
            ex.take(vLen, v.lengths.value(), nv)
        vx = ex.alloc(nv * D)
        # THE STORED TARGET WIDTH (above) for the validation rows of every fit, streamed too: nv codes as float
        # values and one (bs, O) block expanded a validation batch, not nv x O words
        # (LOOP-NEURAL, 2026-12-06: only past the same memory rule as the training rows, so a validation batch of a
        # fit whose nv x TW words fit pays no extra launch, as at f2ed0dbf1e)
        if cfg.target == TARGET_CODES and not _fused_codes(cfg) and not token and not gather_epoch_fits(nv, TW):
            vexpand = True
            VW = 1
            vyb = ex.alloc(bs * TW)
        vy = ex.alloc(nv * VW)
        upload_cast(ex, vx, v.x)
        if token:
            _token_ids(ex, v.y, nv, TW, vy, "validation y", _x(spec.xargs, spec.n_layers() - 1, 0), cfg)
        elif cfg.target == TARGET_DENSE:
            if v.y.cols != O:
                raise Error("validation targets must have the model's output width")
            upload_cast(ex, vy, v.y)
        else:
            var codes = ex.alloc(nv)
            validation_codes(ex, v.y, v.classes, codes)
            var oh = Args()
            oh.p0 = codes
            oh.p1 = vy
            oh.i0 = VW
            oh.i1 = 1 if (cfg.target == TARGET_CODE_VALUES or VW == 1) else 0
            ex.launch[OP_ONE_HOT](oh, nv * VW)
            ex.free(codes)
        vloss = ex.alloc((nv + bs - 1) // bs)
        vcurve = ex.alloc(cfg.epochs)
        restore = v.restore
        if restore:
            best_p = ex.alloc(np_)
            best_m = ex.alloc(np_)
            best_v = ex.alloc(np_)
            if three:
                best_w = ex.alloc(np_)
        # Validation monitoring starts afresh for each fit call. A resumed
        # call can use a different validation set without stale comparisons.
        monitor.restart()
    var tape = Tape()
    var topology = T(spec)
    if token:
        topology.set_stop(spec.n_layers() - 1)
    # lane mixed-precision: the AMP instance's setup, once a call (absent from every other instance): the refusals,
    # the scaler's cell from the training state (a resumed fit or a step continues the scale), the plan's dtype
    var amp_scaled = False
    var amp_cell = dummy_ptr()
    var amp_best = dummy_ptr()
    var amp_cell_n = AMP_CELL_WORDS  # amp-fix: and a block a parameter group (grad_scaler with param_groups)
    var amp_half = AmpHalfPlan()  # lane mixed-precision2 (empty lists, no allocation; opened by the AMP instance only)
    # audit-amp: the weight images trail P (set at the start and by every optimizer step; read and cleared before a
    # forward; a constant in every instance but the AMP one)
    var amp_stale = True
    # amp-fix: the device training session's AmpSession (SESSION_A; 0 for every fit and a call without a session)
    var amp_session = 0
    comptime if T.AMP:
        # (the refusals ran in _dispatch_fit_state, which chose this instance)
        if on_session:
            amp_session = sess[unsafe_offset=SESSION_A]
        if cfg.amp.scaler:
            comptime if grouped:
                amp_cell_n = amp_cell_words(cfg.groups.groups())
            var live = False
            if amp_session != 0:
                # amp-fix: the session's resident cell, filled once (its first scaled step) and kept: no upload, no
                # read back, no allocation a step after the first (the settle reads it back)
                amp_cell = amp_session_cell(ex, amp_session, amp_cell_n)
                live = AmpSessionRef(unsafe_from_address=amp_session)[].live
            if not live:
                var scale = cfg.amp.init_scale
                var tracker = 0
                if resume and (Int(St[unsafe_offset=FS_AMP]) & AMP_PART_SCALER) != 0:
                    scale = _word_f32(St[unsafe_offset=FS_AMP + 1])
                    tracker = Int(St[unsafe_offset=FS_AMP + 2])
                # the optimizer steps taken before this call: those counted (rate_first - 1) less the skipped ones
                # (amp-fix: opt_skip, from either form of the state); FS_PW1 / FS_PW2 already hold the products of
                # the taken ones (a scaled fit wrote them); each group's from the true count (pg_state)
                comptime if grouped:
                    if amp_session != 0:
                        amp_cell_fill(ex, amp_cell, scale, tracker, opt_skip, rate_first - 1 - opt_skip, st.pw1,
                                      st.pw2, st.mu_prod, pg_state.pw1, pg_state.pw2)
                    else:
                        amp_cell = amp_cell_open_groups(ex, scale, tracker, opt_skip, rate_first - 1 - opt_skip,
                                                        st.pw1, st.pw2, st.mu_prod, pg_state.pw1, pg_state.pw2)
                else:
                    if amp_session != 0:
                        amp_cell_fill(ex, amp_cell, scale, tracker, opt_skip, rate_first - 1 - opt_skip, st.pw1,
                                      st.pw2, st.mu_prod, List[Float32](), List[Float32]())
                    else:
                        amp_cell = amp_cell_open_groups(ex, scale, tracker, opt_skip, rate_first - 1 - opt_skip,
                                                        st.pw1, st.pw2, st.mu_prod, List[Float32](), List[Float32]())
                if amp_session != 0:
                    AmpSessionRef(unsafe_from_address=amp_session)[].live = True
            amp_scaled = True
            if restore:
                amp_best = ex.alloc(amp_cell_n)
                _copy(ex, amp_best, amp_cell, amp_cell_n)
        # lane mixed-precision2: the half plan (a GPU of a fast build: the Linears on the half kernels with 16-bit
        # operands). audit-amp (2026-12-07): its weight images are made lazily, before the first forward that reads
        # them after the call's start or an optimizer step (`amp_stale` below): a call that runs no forward
        # (apply_gradients) narrows nothing, and the step of the call's last batch is not narrowed when no forward
        # follows it (train_step: one narrow a call, was two). Exactly once per step whose weights are read; never
        # stale, because every write of P inside the call (the steps) sets the flag and no forward runs before the
        # test.
        _amp_half_open_plan(amp_half, ex, spec, topology.layer_stop(), cfg.amp.kind, bs, amp_session)
        if amp_session != 0:
            # amp-fix: the session's images are current when no optimizer step ran since their last narrow (a step
            # after evaluate or loss_and_grads narrows nothing; one Bool a call). Not fresh while this call runs (a
            # call that raises after a step leaves them marked stale); its end records the truth
            amp_stale = not AmpSessionRef(unsafe_from_address=amp_session)[].fresh
            AmpSessionRef(unsafe_from_address=amp_session)[].fresh = False
        topology.amp_setup(cfg.amp.kind, Int(amp_cell) if amp_scaled else 0, amp_half.address())
    # p090n-blocks: the block kinds' and tied heads' runtime, only for a description that has them (one scan of
    # the layer codes a fit; a model without them makes no entry and passes 0 everywhere, as before)
    var blocks = BlockKindRuntime()
    var has_blocks = spec.version == SPEC2_VERSION and nbk_runtime_wanted(spec.kinds, spec.xargs, LAYER_LM_HEAD)
    var rt = 0
    var rules_scratch = 0
    if has_blocks:
        nbk_runtime_setup(blocks, ex, spec.kinds, spec.xargs, spec.param_off, LAYER_LM_HEAD, True)
        rt = Int(MutPointer(to=blocks))
        rules_scratch = blocks.scratch_address()
        topology.set_blocks(rt)
    # nf-leftovers-2: fit(graph=) hands its graph to the graph layers through the runtime (one test a fit)
    if cfg.graph != 0:
        _graph_admit(spec, has_blocks)
        nbk_graph_input(rt, cfg.graph)
    var epoch_tape = Tape()
    var word = List[Float32](length=1, fill=Float32(0))
    var inv_n = ftz(identical_div(Float32(1), Float32(N)))
    var n_iter = 0
    var loop_record = FitLoop.empty()
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    comptime if stepped:
        if step_classes:
            # lane care-2-neural: the class-index flag word, read by this sync (no wait added)
            ex.download_async(FP(unsafe_from_address=Int(word.unsafe_ptr())), dY.unsafe_offset(N * TW), 1)
            ex.sync()
            model_step_class_refuse(word[0], cfg.target, O)
        else:
            # lane w1131: a step with no word to read here queues its batch behind its uploads and waits at its end alone
            # (a caller's training loop paid this wait at every step); the planned step's devices start from a drained one
            comptime if planned:
                ex.sync()
    else:
        ex.sync()
    # lane dist-train: the planned instance's per-device state, placed ONCE a fit, after rank 0's setup drained
    # (THE FIT PLAN); nothing for the other instances
    # lane driver-gaps: the call's per-device state (FitReplicaSet: the replicas, rank 0's shard gradient and landing
    # buffers, the failure words), or the training session's kept one (the plan's `held`), reached through `rset`
    var own_set = FitReplicaSet()
    var rset = Pointer[FitReplicaSet, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=own_set)))
    var kept_set = False  # the set is the session's: it stays placed after the call
    var moved = True  # audit-dist: the batch stepped the optimizer (accumulation_steps > 1: only a group's last)
    var part_dev = dummy_ptr()  # the resumed epoch's partial curve sum, one word
    var since_ck = 0
    var validated = False  # validation_data given (the period's monitor words, as the end of the fit writes them)
    comptime if planned:
        if validation:
            validated = True
    comptime if planned:
        if start_batch >= n_batches:
            raise Error("model fit: the saved batch position " + String(start_batch) + " is past the epoch's "
                        + String(n_batches) + " batches")
        if start_batch > 0:
            part_dev = ex.alloc(1)
            var carry = List[Float32](length=1, fill=part_carry)
            ex.upload(part_dev, FP(unsafe_from_address=Int(carry.unsafe_ptr())), 1)
            ex.sync()
            _ = len(carry)
        if plan_shards > 0:
            # a masked loss's denominator is not its rows: refused, never folded wrongly (THE DEVICE-COUNT RULE folds a
            # mean by rows). lane driver-gaps (2026-12-08): a tied lm_head and the graph layers train through each
            # rank's own block-kind runtime; audit-driver (2026-12-08): the fused block kinds too, their tuned
            # kernels' per-context stores placed for every rank by `_fit_set_place` (the kinds' refusal is gone)
            if cfg.masked:
                raise Error("ValueError: Sequential.fit(devices=): the labels hold ignore_index, so a shard's loss "
                            + "is a mean over its valid rows, not its rows; fit without devices")
            if len(cfg.class_weight) > 0 and cfg.loss != LOSS_CROSS_ENTROPY and cfg.loss != LOSS_NLL_IGNORE:
                # lane w1369: the outputs' weights are words of the first device's memory
                raise Error("ValueError: Sequential.fit(devices=): a loss weight= is held by one device; fit without "
                            + "devices")
            if len(cfg.class_weight) > 0:
                # lane w600a (S2): a weighted mean divides by the kept targets' weights, not the rows
                raise Error("ValueError: Sequential.fit(devices=): a loss weight= makes a shard's loss a mean over "
                            + "its targets' weights, not its rows; fit without devices")
            # audit-dist (2026-12-07): token_cross_entropy compiled with ignore_index is a mean over the tokens that
            # are not ignored (autograd/lm_head_ignore.mojo), so a shard's weight is not its rows / B either
            if cfg.token_ignore:
                raise Error("ValueError: Sequential.fit(devices=): token_cross_entropy with ignore_index is a mean "
                            + "over a shard's valid tokens, not its rows; fit without devices")
            var pp = Pointer[FitPlan, MutUntrackedOrigin](unsafe_from_address=plan)
            # lane driver-gaps: a source fit's and a step's replicas receive their rows from rank 0 a wave
            var from_rank0 = False
            comptime if streamed or stepped:
                from_rank0 = True
            if pp[].held != 0:
                # the training session's set: placed by its first step (or again when this call's shape differs)
                rset = Pointer[FitReplicaSet, MutUntrackedOrigin](unsafe_from_address=pp[].held)
                kept_set = True
            if not rset[].holds(spec, len(pp[].replicas), np_, bs, D, TW, plan_shards, has_lens,
                                Int(Pointer(to=ex)), _amp_place_word(cfg.amp)):
                fit_replica_set_release(ex, rset[])
                _fit_set_place(ex, rset[], pp[].replicas, spec, P, dX, dY, dLen, N, D, SW, TW, bs, np_, plan_shards,
                               epoch_gather, expand, has_lens, token, from_rank0, cfg.amp, amp_cell, has_blocks,
                               cfg.graph)
    # lane stream-fits: the streamed instance's batches trained in this call, the iteration's first and end batch,
    # its rows, and the upload words staged since the loop's last wait (autograd/batch_source.mojo THE WAIT)
    var taken = 0
    var staged = 0
    var first_b = 0
    var last_b = n_batches
    var rows_run = N
    var loop_start = fit_loop_start()
    for e in range(cfg.epochs):  # driver-loop: over epochs
        # the absolute epoch index: a resumed fit continues the row orders
        # and the schedule of the fit it resumes
        var epoch = start + e
        comptime if streamed:
            # one iteration is the rest of the source's current epoch, within the call's batch cap; its schedule
            # epoch is the source's, so a run stopped mid-epoch and resumed rates each batch as the uninterrupted
            # run does
            if max_steps > 0 and taken >= max_steps:
                break
            var at = stream[].pending()
            stream[].epoch = at[0]
            stream[].consumed = at[1]
            epoch = at[0]
            first_b = at[1]
            last_b = n_batches
            if max_steps > 0:
                last_b = min(n_batches, first_b + (max_steps - taken))
            rows_run = 0
        else:
            if not in_place:
                ex.launch[OP_MLP_PERM](mlp_perm_args(N, mlp_epoch_key(cfg.seed, epoch), didx), N)
        # the epoch's rate (lane nn-blocks-pgseq: one body, model_epoch_lr, for the fit's rate and each group's)
        var lr = Float32(plateau.lr) if plateau_on else model_epoch_lr(cfg, cfg.lr, epoch)
        comptime if grouped:
            for g in range(cfg.groups.groups()):  # driver-loop: over parameter groups (a rate a group an epoch)
                pg_rates[g] = model_epoch_lr(cfg, cfg.groups.lrs[g], epoch)
        comptime if not streamed:
            # the order changes only when shuffling: an unshuffled fit reads the rows in place (`in_place`)
            if epoch_gather and not in_place:
                gather_epoch(ex, dX, dY, didx, N, D, SW, Xp, Yp)
            if has_lens and not in_place:
                # the lengths in this epoch's row order, one launch (op_gather_rows, one word a row)
                var gl = Args()
                gl.p0 = dLen
                gl.p1 = didx
                gl.p2 = Lp
                gl.p3 = dLen
                gl.p4 = Lp
                gl.i0 = N
                gl.i1 = 1
                gl.i2 = 0
                gl.i3 = 0
                ex.launch[OP_GATHER_ROWS](gl, N)
        comptime if planned and not streamed and not stepped:
            # lane dist-train: a resumed epoch starts at its saved batch (THE ARRAY POSITION); each replica draws
            # the same row order on its own device (lane driver-gaps: a source fit's position is the source's, and a
            # source fit's or a step's replicas hold no epoch: their rows come from rank 0 a wave)
            first_b = start_batch if e == 0 else 0
            if plan_shards > 0:
                _fit_replicas_epoch[E](rset[].reps, cfg, epoch, e, N, D, SW, epoch_gather, has_lens)
        for bi in range(first_b, last_b):  # driver-loop: over batches
            var jb = bi - first_b  # the batch's word of dloss (bi for the array instances)
            var off = bi * bs
            var B = 0
            var loff = off  # the batch's first word of Lp
            comptime if streamed:
                # the batch read ahead after the previous step (or, for the call's first batch, read here), padded
                # to the model's sequence length; the waits bound the host staging (autograd/batch_source.mojo)
                if not stream[].holds(stream[].epoch, bi, pad):
                    stream[].read(stream[].epoch, bi, pad)
                if staged >= BATCH_SOURCE_STAGE_WORDS:
                    ex.sync()
                    staged = 0
                B = stream[].held_rows
                rows_run += B
                loff = 0
                staged += batch_source_upload(ex, stream[], BS_FIELD_STEPS, xb).count()
                if one_hot:
                    # nll: the batch's class indices, then their one-hot rows (op_one_hot's float form)
                    staged += batch_source_upload(ex, stream[], BS_FIELD_TARGETS, yc).count()
                    var oh = Args()
                    oh.p0 = yc
                    oh.p1 = yb
                    oh.i0 = TW
                    oh.i1 = 2
                    ex.launch[OP_ONE_HOT](oh, B * TW)
                else:
                    staged += batch_source_upload(ex, stream[], BS_FIELD_TARGETS, yb).count()
                if has_lens:
                    staged += batch_source_upload(ex, stream[], BS_FIELD_LENGTHS, Lp).count()
            else:
                B = bs if off + bs <= N else N - off
                var codes_at = yc  # an expanded fit's batch codes (THE STORED TARGET WIDTH)
                if sliced:
                    # rows [off, off + B) of the epoch's copy, or in place of the caller's rows (an unshuffled fit's;
                    # lane p090n-step: a step's one batch, lane p090n-resident: batch bi of train_steps)
                    xb = Xp.unsafe_offset(off * D)
                    if expand:
                        codes_at = Yp.unsafe_offset(off)
                    else:
                        yb = Yp.unsafe_offset(off * TW)
                else:
                    # X and Y rows of the batch in one launch (an expanded fit's codes into yc)
                    var gx = Args()
                    gx.p0 = dX
                    gx.p1 = didx
                    gx.p2 = xb
                    gx.p3 = dY
                    gx.p4 = yb
                    if expand:  # an if, never a pointer ternary
                        gx.p4 = yc
                    gx.i0 = B
                    gx.i1 = D
                    gx.i2 = off
                    gx.i3 = SW
                    ex.launch[OP_GATHER_ROWS](gx, B * (D + SW))
                if expand:
                    # the batch's (B, O) one-hot rows from its gathered codes (float values), one launch
                    var bo = Args()
                    bo.p0 = codes_at
                    bo.p1 = yb
                    bo.i0 = TW
                    bo.i1 = 2
                    ex.launch[OP_ONE_HOT](bo, B * TW)
            var blens = Optional[FP]()
            if has_lens:
                blens = Optional[FP](Lp.unsafe_offset(loff))
            comptime if T.AMP:
                # audit-amp: the half Linears' weight images from P before this batch's forward, when a step (or the
                # call's start) left them behind; apply_gradients runs no forward
                if amp_stale and not no_batch:
                    amp_half_refresh(amp_half, ex, P)
                    amp_stale = False
            # the batch's forward, loss and backward: one body for the fit and the stepped call (lane p090n-step
            # moved it into _fit_batch_backward unchanged, an always-inline function)
            comptime if stepped:
                if part == STEP_PART_APPLY:
                    # apply_gradients: the caller's gradient takes the backward's place
                    ex.upload(Gr, FP(unsafe_from_address=step_grads), np_)
                elif part == STEP_PART_EVAL:
                    # lane p090n-bytelm: evaluate: the validation batch body of this loop (inference-mode forward and
                    # the fit's loss), the loss itself to the step's loss word; no backward, no step
                    tape.reset()
                    var ex_x = tape.variable(ex, xb, B, D, False)
                    var ex_target = tape.variable(ex, yb, B, TW, False)
                    var ex_pred = _model_forward_prepared(tape, ex, spec, P, Gr, ex_x, False, cfg.seed, step, topology,
                                                          blens)
                    var ex_loss = _fit_loss(tape, ex, cfg, spec, P, Gr, ex_pred, ex_target, False, ctc_dims, rt)
                    _copy(ex, dstep, tape.value(ex_loss), 1)
                    break
                else:
                    var stepped_plan = False
                    comptime if planned:
                        if plan_shards > 0:
                            # lane driver-gaps: train_step(devices=): the batch as logical shards over the plan's
                            # devices (THE DEVICE-COUNT RULE), rows from rank 0; the loss word is the shards' folded
                            # curve words over the batch's rows (their mean for a mean loss, their sum for a sum)
                            stepped_plan = True
                            _fit_shard_waves[E, T](ex, rset[], tape, topology, spec, cfg,
                                                P, Gr, Sv, ranges, xb, yb, Lp.unsafe_offset(loff), off, B, D, TW, SW, np_, step,
                                                plan_shards, token, ctc, ctc_dims, dloss.unsafe_offset(jb), False, False,
                                                has_lens, True, rt, rules_scratch)
                            _copy(ex, dstep.unsafe_offset(jb), dloss.unsafe_offset(jb), 1)
                            if cfg.reduction != REDUCTION_SUM:
                                var ls = Args()
                                ls.p0 = dstep.unsafe_offset(jb)
                                ls.f0 = ftz(identical_div(Float32(1), Float32(B)))
                                ex.launch[OP_SCALE](ls, 1)
                    if not stepped_plan:
                        _fit_batch_backward[E, True, T](tape, ex, spec, cfg, P, Gr, xb, yb, B, D, TW, blens, step,
                                                        topology, token, ctc, ctc_dims, dloss.unsafe_offset(jb), dstep.unsafe_offset(jb), rt,
                                                        rules_scratch, x_grad=x_grad_at)
                    # (lane driver-gaps: the shard waves folded each shard's tied head already)
                    if has_blocks and not stepped_plan:
                        # p090n-blocks: a tied table's gradient += its head's, before it is returned or read
                        blocks.fold_ties(ex, Gr)
                    comptime if T.AMP:
                        # lane mixed-precision: GradScaler.unscale_ (loss_and_grads returns the unscaled gradient)
                        if amp_scaled:
                            amp_unscale(ex, Gr, np_, amp_cell)
                    if grads_only:
                        comptime if T.AMP:
                            if amp_scaled and part == STEP_PART_GRADS_X:  # lane w914: the inputs' gradient too
                                amp_unscale(ex, dxg, N * D, amp_cell)
                        break  # loss_and_grads: no optimizer step, the step counter stays
            else:
                comptime if planned:
                    if plan_shards > 0:
                        # lane dist-train: the batch as logical shards over the plan's devices (THE DEVICE-COUNT
                        # RULE): Gr receives their fixed fold, dloss + jb their curve words, Sv shard 0's statistics
                        # (lane driver-gaps: a source fit's replicas take their shard rows from rank 0's upload)
                        _fit_shard_waves[E, T](ex, rset[], tape, topology, spec, cfg, P,
                                            Gr, Sv,
                                            ranges, xb, yb,
                                            Lp.unsafe_offset(loff), off, B, D, TW, SW, np_, step, plan_shards, token, ctc,
                                            ctc_dims, dloss.unsafe_offset(jb), epoch_gather, expand, has_lens, streamed, rt,
                                            rules_scratch)
                    else:
                        _fit_batch_backward[E, False, T](tape, ex, spec, cfg, P, Gr, xb, yb, B, D, TW, blens, step,
                                                         topology, token, ctc, ctc_dims, dloss.unsafe_offset(jb), dloss.unsafe_offset(jb), rt,
                                                         rules_scratch)
                        if has_blocks:
                            blocks.fold_ties(ex, Gr)
                else:
                    # (lane w600a: a masked or weighted cross_entropy's two curve words at dkept + 2 jb; 0 otherwise)
                    _fit_batch_backward[E, False, T](tape, ex, spec, cfg, P, Gr, xb, yb, B, D, TW, blens, step,
                                                     topology, token, ctc, ctc_dims, dloss.unsafe_offset(jb), dloss.unsafe_offset(jb), rt,
                                                     rules_scratch, Int(dkept.unsafe_offset(2 * jb)) if kept_curve else 0)
                    if has_blocks:
                        # p090n-blocks: a tied table's gradient += its head's, before the optimizer reads it
                        blocks.fold_ties(ex, Gr)
                comptime if T.AMP:
                    # lane mixed-precision: GradScaler.unscale_, before the accumulation's mean and the clip (torch:
                    # unscale before clip_grad_norm_), the flag kept until the group's step and update
                    if amp_scaled:
                        amp_unscale(ex, Gr, np_, amp_cell)
            step += 1
            var so = 0
            comptime if planned:
                if plan_shards == 0:  # (with shards the waves saved logical shard 0's statistics)
                    for r in range(len(ranges) // 2):  # driver-loop: over state ranges (one a batch-norm layer)
                        _copy(ex, Sv.unsafe_offset(so), P.unsafe_offset(ranges[2 * r]), ranges[2 * r + 1])
                        so += ranges[2 * r + 1]
            else:
                for r in range(len(ranges) // 2):  # driver-loop: over state ranges (at most one a batch-norm layer)
                    _copy(ex, Sv.unsafe_offset(so), P.unsafe_offset(ranges[2 * r]), ranges[2 * r + 1])
                    so += ranges[2 * r + 1]
            var amp_stepped = True  # lane mixed-precision2: an optimizer step ran this batch (the lane's may not)
            if lane.on:
                # lane p090n-optim (autograd/nn_optim.mojo NnTrainLane): the batch joins its accumulation group and,
                # when the group is complete, its mean gradient is clipped and stepped at the optimizer step t_opt
                # (the batch counter unless accumulation_steps > 1). The same three updates as below; radam and
                # adadelta step through nn_opt2_step. A fit with the lane off pays this one Bool test a batch.
                amp_stepped = False
                comptime if planned:
                    moved = False
                if lane.before_step(ex, Gr, np_, bi, n_batches):
                    amp_stepped = True
                    comptime if planned:
                        moved = True
                    var t_opt = step if lane.accum == 1 else lane.step_of(epoch, bi)
                    opt_counted = t_opt  # amp-fix (one store a step)
                    var t_true = t_opt - opt_skip  # amp-fix: the optimizer's own count (0 skipped: t_opt)
                    var lr_t = step_lrs[t_opt - rate_first] if per_step else lr
                    comptime if grouped:
                        if per_step:
                            for g in range(cfg.groups.groups()):  # driver-loop: over parameter groups (a rate a group)
                                pg_rates[g] = pg_step_lrs[g][t_opt - rate_first]
                    comptime if adafactor:
                        comptime if T.AMP:
                            if amp_scaled:
                                # lane mixed-precision2: GradScaler.step(Adafactor): the taken count, w and rho
                                amp_adafactor_prepare(ex, amp_cell, lr_t, -0.8)
                        for j in range(len(cfg.af_tensors)):  # driver-loop: over parameter tensors on the executor
                            var tensor = cfg.af_tensors[j]
                            var off = tensor[0]
                            var rate = lr_t
                            var eps = cfg.opt.eps
                            var decay = cfg.opt.wd
                            comptime if grouped:
                                var group = tensor[3]
                                rate = pg_rates[group]
                                eps = cfg.groups.cfgs[group].eps
                                decay = cfg.groups.cfgs[group].wd
                            var af_done = False
                            comptime if T.AMP:
                                if amp_scaled:
                                    amp_adafactor_update(ex, P.unsafe_offset(off), Gr.unsafe_offset(off), s1.unsafe_offset(off), s2.unsafe_offset(off), tensor[1],
                                                         tensor[2], Float64(rate), Float64(eps), 0.001, 1.0,
                                                         Float64(decay), af_update, af_scales, af_parts, amp_cell)
                                    af_done = True
                            if not af_done:
                                adafactor_update(ex, P.unsafe_offset(off), Gr.unsafe_offset(off), s1.unsafe_offset(off), s2.unsafe_offset(off), tensor[1], tensor[2],
                                                 t_true, Float64(rate), -0.8, Float64(eps), 0.001, 1.0, Float64(decay),
                                                 af_update, af_scales, af_parts)
                        comptime if T.AMP:
                            if amp_scaled and part != STEP_PART_APPLY:
                                amp_update(ex, amp_cell, cfg.amp)
                    elif grouped:
                        var groups_done = False
                        comptime if T.AMP:
                            # amp-fix: GradScaler.step over the parameter groups (each group's block of the cell),
                            # then GradScaler.update
                            if amp_scaled:
                                amp_step_groups(ex, cfg.groups, pg_rates, P, Gr, s1, s2, s3, amp_cell, lamb, pg_lamb)
                                if part != STEP_PART_APPLY:
                                    amp_update(ex, amp_cell, cfg.amp)
                                groups_done = True
                        if not groups_done:
                            pgseq_step(ex, cfg.groups, pg_state, t_true, pg_rates, P, Gr, s1, s2, s3, lamb, pg_lamb)
                    else:
                        var scaled_done = False
                        comptime if T.AMP:
                            # lane mixed-precision: GradScaler.step (skipped on the device when a gradient was not
                            # finite) and GradScaler.update; lane mixed-precision2: every kind (radam and adadelta,
                            # lamb, nadam too)
                            if amp_scaled:
                                _amp_scaled_step(ex, cfg, lr_t, P, Gr, s1, s2, s3, np_, amp_cell, lamb, lane.kind_on,
                                                 part)
                                scaled_done = True
                        if not scaled_done:
                            if lane.kind_on:
                                nn_opt2_step(ex, cfg.opt, t_true, lr_t, P, Gr, s1, s2, np_)
                            else:
                                nn_opt_step(ex, cfg.opt, st, t_true, lr_t, P, Gr, s1, s2, s3, np_, lamb)
            else:
                opt_counted = step  # amp-fix (one store a step)
                var t_true = step - opt_skip  # amp-fix: the optimizer's own count (0 skipped: step)
                var step_lr = step_lrs[step - step0 - 1] if per_step else lr
                comptime if grouped:
                    # nn-blocks-pgseq: one step a run of one group's tensors, each at its group's rate
                    if per_step:
                        for g in range(cfg.groups.groups()):  # driver-loop: over parameter groups (a rate a group)
                            pg_rates[g] = pg_step_lrs[g][step - step0 - 1]
                comptime if adafactor:
                    comptime if T.AMP:
                        if amp_scaled:
                            # lane mixed-precision2: GradScaler.step(Adafactor): the taken count, w and rho
                            amp_adafactor_prepare(ex, amp_cell, step_lr, -0.8)
                    for j in range(len(cfg.af_tensors)):  # driver-loop: over parameter tensors on the executor
                        var tensor = cfg.af_tensors[j]
                        var off = tensor[0]
                        var rate = step_lr
                        var eps = cfg.opt.eps
                        var decay = cfg.opt.wd
                        comptime if grouped:
                            var group = tensor[3]
                            rate = pg_rates[group]
                            eps = cfg.groups.cfgs[group].eps
                            decay = cfg.groups.cfgs[group].wd
                        var af_done = False
                        comptime if T.AMP:
                            if amp_scaled:
                                amp_adafactor_update(ex, P.unsafe_offset(off), Gr.unsafe_offset(off), s1.unsafe_offset(off), s2.unsafe_offset(off), tensor[1], tensor[2],
                                                     Float64(rate), Float64(eps), 0.001, 1.0, Float64(decay),
                                                     af_update, af_scales, af_parts, amp_cell)
                                af_done = True
                        if not af_done:
                            adafactor_update(ex, P.unsafe_offset(off), Gr.unsafe_offset(off), s1.unsafe_offset(off), s2.unsafe_offset(off), tensor[1], tensor[2], t_true,
                                             Float64(rate), -0.8, Float64(eps), 0.001, 1.0, Float64(decay),
                                             af_update, af_scales, af_parts)
                    comptime if T.AMP:
                        if amp_scaled and part != STEP_PART_APPLY:
                            amp_update(ex, amp_cell, cfg.amp)
                elif grouped:
                    var groups_done = False
                    comptime if T.AMP:
                        # amp-fix: GradScaler.step over the parameter groups, then GradScaler.update
                        if amp_scaled:
                            amp_step_groups(ex, cfg.groups, pg_rates, P, Gr, s1, s2, s3, amp_cell, lamb, pg_lamb)
                            if part != STEP_PART_APPLY:
                                amp_update(ex, amp_cell, cfg.amp)
                            groups_done = True
                    if not groups_done:
                        pgseq_step(ex, cfg.groups, pg_state, t_true, pg_rates, P, Gr, s1, s2, s3, lamb, pg_lamb)
                else:
                    var scaled_done = False
                    comptime if T.AMP:
                        # lane mixed-precision: GradScaler.step and GradScaler.update (as in the lane's branch)
                        if amp_scaled:
                            _amp_scaled_step(ex, cfg, step_lr, P, Gr, s1, s2, s3, np_, amp_cell, lamb, False, part)
                            scaled_done = True
                    if not scaled_done:
                        nn_opt_step(ex, cfg.opt, st, t_true, step_lr, P, Gr, s1, s2, s3, np_, lamb)
            if has_blocks:
                # p090n-blocks: the block weights moved in place: the step entries re-check them (both arms; a
                # batch that only joined an accumulation group re-checks unchanged weights)
                blocks.weights_changed(ex)
            so = 0
            for r in range(len(ranges) // 2):  # driver-loop: over state ranges (at most one a batch-norm layer)
                _copy(ex, P.unsafe_offset(ranges[2 * r]), Sv.unsafe_offset(so), ranges[2 * r + 1])
                so += ranges[2 * r + 1]
            comptime if T.AMP:
                # lane mixed-precision2: the half Linears' weight images trail the stepped masters, renewed ONCE per
                # optimizer step (a batch that only joined an accumulation group keeps the step's images; a skipped
                # step narrows unchanged weights); audit-amp: lazily, by the next forward (the batch body and the
                # validation pass), so a step no forward reads is not narrowed
                if amp_stepped:
                    amp_stale = True
            comptime if planned:
                # lane dist-train: the stepped parameters to every other rank, device to device (one copy a rank a
                # batch, queued after the step on rank 0's queue); then a periodic checkpoint inside the epoch.
                # audit-dist (2026-12-07): only after a batch that stepped (dist-train D5: a batch that only joined an
                # accumulation group left the parameters as they were, and its copy was n_params words a replica and
                # a drain of rank 0 for nothing). A replica's own running-statistics words (batch norm) then stay its
                # own until the next step's copy; a training forward reads its batch's statistics, never those
                # words, and the fit keeps logical shard 0's (Sv), so no gradient or parameter changes: bits unchanged.
                if moved:
                    for r in range(len(rset[].reps)):  # driver-loop: over the plan's replica devices
                        var rex = Pointer[E, MutUntrackedOrigin](unsafe_from_address=rset[].reps[r].exec)
                        fit_peer_copy(ex, P, rex[], rset[].reps[r].P, np_)
                        comptime if T.AMP:
                            # lane w1065: the stepped scale beside the parameters; the rank's images trail both
                            if amp_scaled:
                                fit_peer_copy(ex, amp_cell, rex[], rset[].reps[r].scale, 1)
                            rset[].reps[r].stale = True
                        if rset[].reps[r].rt != 0:
                            # lane driver-gaps: the replica's block weights were rewritten (as rank 0's above)
                            rset[].reps[r].blocks.weights_changed(rex[])
                if plan_every > 0:
                    since_ck += 1
                    if since_ck >= plan_every and bi + 1 < last_b:
                        since_ck = 0
                        # the epoch's curve words so far (and a resumed epoch's carried sum), read back once
                        epoch_tape.reset()
                        var sofar = epoch_tape.variable(ex, dloss, 1, jb + 1, False)
                        var total = epoch_tape.sum(ex, sofar)
                        if e == 0 and first_b > 0:
                            total = epoch_tape.add(ex, total, epoch_tape.variable(ex, part_dev, 1, 1, False))
                        ex.download(FP(unsafe_from_address=Int(word.unsafe_ptr())), epoch_tape.value(total), 1)
                        _fit_taken_store(St, opt_counted - opt_skip, opt_skip)  # amp-fix: the true step count
                        _fit_period_checkpoint(ex, plan, St, cfg, P, s1, s2, s3, three, np_, Pio, Mio, Vio, Wio,
                                               curve, curve_prev, dcurve, resume, start, e, epoch, bi + 1, word[0],
                                               step, st, monitor, validated, plateau, plateau_on, plan_shards, T.AMP,
                                               amp_cell)
            comptime if streamed:
                # this batch is consumed (its step is queued); then the next batch is read ahead while the device
                # trains this one. The training state records the consumed position, never the read-ahead.
                taken += 1
                stream[].consumed = bi + 1
                var ahead = stream[].next_position(stream[].epoch, bi)
                stream[].read(ahead[0], ahead[1], pad)
        comptime if stepped:
            # lane p090n-step: a step ends no epoch (no curve word, no monitoring, no plateau decision)
            break
        epoch_tape.reset()
        var parts = epoch_tape.variable(ex, dloss, 1, last_b - first_b, False)
        var inv_rows = inv_n
        comptime if streamed:
            inv_rows = ftz(identical_div(Float32(1), Float32(rows_run)))
        var mean: Tensor
        if not kept_curve:
            mean = epoch_tape.scale(ex, epoch_tape.sum(ex, parts), inv_rows)
        else:
            # lane w600a: the epoch's kept terms over its kept weights (each batch's two fold words, a (batches, 2)
            # block folded along its rows), the quiet NaN when nothing was kept (nn_mean_over_kept): torch's mean
            # over the epoch's targets that count. One fold and one quotient an epoch, nothing a batch
            var pairs = epoch_tape.variable(ex, dkept.unsafe_offset(2 * first_b), last_b - first_b, 2, False)
            var sums = epoch_tape.sum(ex, pairs, AXIS_ROWS)
            var sp = epoch_tape.value(sums)
            mean = nn_mean_over_kept(epoch_tape, ex, epoch_tape.variable(ex, sp, 1, 1, False),
                                     epoch_tape.variable(ex, sp.unsafe_offset(1), 1, 1, False))
        _copy(ex, dcurve.unsafe_offset(e), epoch_tape.value(mean), 1)
        comptime if planned and not streamed:
            # (lane driver-gaps: a source fit's first batch is the source's position, never an array position)
            if e == 0 and first_b > 0:
                # lane dist-train: a resumed epoch's word adds the saved sum of its earlier batches (THE ARRAY
                # POSITION): (saved + this call's words) / N
                epoch_tape.reset()
                var rest = epoch_tape.variable(ex, dloss, 1, last_b - first_b, False)
                var carried = epoch_tape.variable(ex, part_dev, 1, 1, False)
                var whole = epoch_tape.add(ex, epoch_tape.sum(ex, rest), carried)
                _copy(ex, dcurve.unsafe_offset(e), epoch_tape.value(epoch_tape.scale(ex, whole, inv_rows)), 1)
        n_iter = e + 1
        var monitored = dcurve.unsafe_offset(e)
        # lane stream-fits-2: a streamed iteration is watched only when it ends a pass over the source (an iteration
        # cut by the call's step cap mid-pass has no validation word and no decision)
        var watched = True
        comptime if streamed:
            watched = last_b == n_batches
            if nv > 0 and not watched:
                _fill(ex, vcurve.unsafe_offset(e), 1, nan[DType.float32]())
        if nv > 0 and watched:
            comptime if T.AMP:
                # audit-amp: the validation forward reads the images of the epoch's last step
                if amp_stale:
                    amp_half_refresh(amp_half, ex, P)
                    amp_stale = False
            var nb = (nv + bs - 1) // bs
            for vi in range(nb):  # driver-loop: over validation batches
                var off = vi * bs
                var B = min(bs, nv - off)
                tape.reset()
                var x = tape.variable(ex, vx.unsafe_offset(off * D), B, D, False)
                var vt = vy.unsafe_offset(off * VW)
                if vexpand:
                    # the batch's (B, O) one-hot rows from its codes (float values), one launch
                    var vo = Args()
                    vo.p0 = vt
                    vo.p1 = vyb
                    vo.i0 = TW
                    vo.i1 = 2
                    ex.launch[OP_ONE_HOT](vo, B * TW)
                    vt = vyb
                var target = tape.variable(ex, vt, B, TW, False)
                # lane rnn-parity-c: the validation lengths mask the recurrent layers as the training lengths do
                var vlens = Optional[FP]()
                if has_lens:
                    vlens = Optional[FP](vLen.unsafe_offset(off))
                var pred = _model_forward_prepared(tape, ex, spec, P, Gr, x, False, cfg.seed, step, topology, vlens)
                var loss = _fit_loss(tape, ex, cfg, spec, P, Gr, pred, target, False, ctc_dims, rt)
                var weighted = tape.scale(ex, loss, model_curve_factor(cfg, B))
                _copy(ex, vloss.unsafe_offset(vi), tape.value(weighted), 1)
            epoch_tape.reset()
            var parts = epoch_tape.variable(ex, vloss, 1, nb, False)
            var average = epoch_tape.scale(ex, epoch_tape.sum(ex, parts), identical_div(Float32(1), Float32(nv)))
            _copy(ex, vcurve.unsafe_offset(e), epoch_tape.value(average), 1)
            monitored = vcurve.unsafe_offset(e)
        if (cfg.patience > 0 or nv > 0 or plateau_on) and watched:
            ex.download(FP(unsafe_from_address=Int(word.unsafe_ptr())), monitored, 1)  # the epoch's one wait
            var value = Float64(word[0])
            # the generic block's decision (refuses a loss that is not finite before the plateau reads it)
            var improved = monitor.observe(value, e + 1)
            if plateau_on:
                # torch ReduceLROnPlateau.step(loss) on the loss read above (autograd/nn_optim.mojo)
                plateau.epoch_end(value, cfg.sched_args)
            if improved:
                if restore:
                    _copy(ex, best_p, P, np_)
                    _copy(ex, best_m, s1, np_)
                    _copy(ex, best_v, s2, np_)
                    if three:
                        _copy(ex, best_w, s3, np_)
                    best_step = step
                    best_counted = opt_counted  # amp-fix
                    best_pw1 = st.pw1
                    best_pw2 = st.pw2
                    best_mu = st.mu_prod
                    comptime if T.AMP:
                        if amp_scaled:
                            _copy(ex, amp_best, amp_cell, amp_cell_n)  # lane mixed-precision: the scaler too
                    comptime if streamed:
                        best_src_epoch = stream[].epoch  # this pass's source epoch (its end is the kept position)
            if monitor.stop():
                break
        comptime if planned:
            # lane dist-train: a period that ended on the epoch's last batch is written at the epoch's end, once its
            # curve word and monitoring are done (an epoch boundary: the next epoch, batch 0)
            if plan_every > 0 and since_ck >= plan_every:
                since_ck = 0
                _fit_taken_store(St, opt_counted - opt_skip, opt_skip)  # amp-fix: the true step count
                _fit_period_checkpoint(ex, plan, St, cfg, P, s1, s2, s3, three, np_, Pio, Mio, Vio, Wio, curve,
                                       curve_prev, dcurve, resume, start, e + 1, epoch + 1, 0, Float32(0), step, st,
                                       monitor, validated, plateau, plateau_on, plan_shards, T.AMP, amp_cell)
    if validation:
        var v = validation.value().copy()
        ex.sync()
        loop_record = fit_loop_stop(loop_start, n_iter)
        ex.download_async(v.curve, vcurve, n_iter)  # (lane w1131: lands with the parameters, at the one wait below)
        v.result[unsafe_offset=0] = Int64(n_iter)
        v.result[unsafe_offset=1] = Int64(start + monitor.best_epoch)
        if restore:
            _copy(ex, P, best_p, np_)
            _copy(ex, s1, best_m, np_)
            _copy(ex, s2, best_v, np_)
            if three:
                _copy(ex, s3, best_w, np_)
            step = best_step
            opt_counted = best_counted  # amp-fix
            st.pw1 = best_pw1
            st.pw2 = best_pw2
            st.mu_prod = best_mu
            comptime if T.AMP:
                if amp_scaled:
                    _copy(ex, amp_cell, amp_best, amp_cell_n)  # lane mixed-precision
            n_iter = monitor.best_epoch
            comptime if streamed:
                # the source at the best pass's end, so the state's position matches its parameters and counters
                if best_src_epoch >= 0:
                    stream[].epoch = best_src_epoch
                    stream[].consumed = n_batches
    # Removed (lane p090n-bytelm2): the copied form of a session step (block kinds or an lm_head on a
    # device: three to four device-to-device copies of n_params words each way a call) and _views_weights are gone;
    # those kernels now read the session's buffers in place (autograd/block_step_ops.mojo _view).
    # ONE WAIT FOR THE CALL'S ANSWERS (lane w1131): each array is copied behind the work that writes it
    # (`Exec.download_async`) and one `sync` lands them all; each had a wait of its own. A fit's clock still stops at a
    # wait that lands no array (the loop region holds loop work only); a training step has that one wait alone.
    comptime if not stepped:
        if not loop_record.recorded:
            ex.sync()
            loop_record = fit_loop_stop(loop_start, n_iter)
    if not on_session:
        # lane p090n-resident: a session keeps them (one Bool test a call; False for every fit)
        ex.download_async(Pio, P, np_)
        ex.download_async(Mio, s1, np_)
        ex.download_async(Vio, s2, np_)
        if three:
            ex.download_async(FP(unsafe_from_address=Wio), s3, np_)
    comptime if stepped:
        # lane p090n-step: the batch's loss (train_step, loss_and_grads) and the gradient (loss_and_grads); the loss
        # curve is the fits' and stays as it is, and n_iter is 0, so St[FS_EPOCH] stays too (lane p090n-resident:
        # one loss word a batch of train_steps)
        if part != STEP_PART_APPLY:
            ex.download_async(FP(unsafe_from_address=step_loss), dstep, n_batches)
        if grads_only:
            ex.download_async(FP(unsafe_from_address=step_grads), Gr, np_)
        if part == STEP_PART_GRADS_X:  # lane w914: the inputs' gradient after the parameters'
            ex.download_async(FP(unsafe_from_address=step_grads).unsafe_offset(np_), dxg, N * D)
    else:
        if resume and start > 0:
            unsafe_memcpy(dest=curve, src=curve_prev, count=start)
        ex.download_async(curve.unsafe_offset(start), dcurve, n_iter)
    ex.sync()
    comptime if stepped:
        loop_record = fit_loop_stop(loop_start, n_iter)
    fit_loop_publish(loop_words, loop_record)
    St[unsafe_offset=FS_VALID] = 1
    St[unsafe_offset=FS_EPOCH] = Int64(start + n_iter)
    St[unsafe_offset=FS_STEP] = Int64(step)
    # Validation monitoring is per call. Do not compare its loss with a
    # different validation set, or with training loss after a resumed fit.
    St[unsafe_offset=FS_STALL] = Int64(0 if validation else monitor.stall)
    St[unsafe_offset=FS_BEST] = bitcast[DType.int64](Float64(1.0e308) if validation else monitor.best)
    St[unsafe_offset=FS_PW1] = _f32_word(st.pw1)
    St[unsafe_offset=FS_PW2] = _f32_word(st.pw2)
    St[unsafe_offset=FS_MU] = _f32_word(st.mu_prod)
    St[unsafe_offset=FS_OPT] = Int64(cfg.opt.kind)
    St[unsafe_offset=FS_NPARAMS] = Int64(np_)
    St[unsafe_offset=FS_SEED_LO] = Int64(cfg.seed & UInt64(0xFFFFFFFF))
    St[unsafe_offset=FS_SEED_HI] = Int64(cfg.seed >> 32)
    St[unsafe_offset=FS_PL_LR] = bitcast[DType.int64](plateau.lr) if plateau_on else Int64(0)
    St[unsafe_offset=FS_PL_BEST] = bitcast[DType.int64](plateau.best) if plateau_on else Int64(0)
    St[unsafe_offset=FS_PL_BAD] = Int64(plateau.bad) if plateau_on else Int64(0)
    St[unsafe_offset=FS_PL_COOL] = Int64(plateau.cool) if plateau_on else Int64(0)
    # lane stream-fits: the source part (the consumed position and the source's binding words) of a streamed fit;
    # all 0 after a fit on arrays
    comptime if streamed:
        source_part_store(batch_source_fit_saved[E.IS_DEVICE](stream[]), St.unsafe_offset(FS_SOURCE))
        var out = IP64(unsafe_from_address=source_out)
        out[unsafe_offset=0] = Int64(stream[].epoch)
        out[unsafe_offset=1] = Int64(stream[].consumed)
    else:
        source_part_store(ProgramTrainingSource(), St.unsafe_offset(FS_SOURCE))
    comptime if T.AMP:
        # lane mixed-precision: the scaler's state and the taken steps' products, read once a call (after the
        # call's last sync); an AMP fit without the scaler clears the scaler's words. amp-fix: the state's fourth
        # word is the optimizer's TRUE step count (model_amp_state_write); a device training session keeps its cell
        # on the device and the store's settle reads it back (no download, no free a step)
        if amp_scaled:
            if amp_session == 0:
                var cw = List[Float32]()
                amp_cell_read(ex, amp_cell, cw)
                model_amp_state_write(St, cw)
                ex.free(amp_cell)
            if restore:
                ex.free(amp_best)
        else:
            _amp_state_clear(St)
            _fit_taken_store(St, opt_counted - opt_skip, opt_skip)
        amp_half_close(amp_half, ex)  # lane mixed-precision2 (after the call's last sync; a session's stay)
        if amp_session != 0:
            # amp-fix: the images are current for the next step when no optimizer step followed their last narrow
            AmpSessionRef(unsafe_from_address=amp_session)[].fresh = not amp_stale
    else:
        # amp-fix: a fit without the scaler carries the optimizer's true step count forward (host words; all 0 for
        # every state whose fits never skipped a step, as before)
        _fit_taken_store(St, opt_counted - opt_skip, opt_skip)
    comptime if planned:
        # lane dist-train: an epoch boundary (FS_ARRAY_BATCH 0, written above), and the logical shards it was
        # trained with (THE ARRAY POSITION); the replicas' tapes and the call's buffers go with their executors
        comptime if not streamed and not stepped:
            St[unsafe_offset=FS_ARRAY_SHARDS] = Int64(plan_shards)
        # lane driver-gaps: the call's own set is freed here (its tapes and buffers); the training session's set
        # stays placed for the next step and goes with the session (sequence/model_train_session_device.mojo)
        if not kept_set:
            fit_replica_set_release(ex, rset[])
        _ = part_dev
    _ = own_set.placed
    lamb.release(ex)
    lane.release(ex)  # lane p090n-optim
    pg_lamb.release(ex)  # nn-blocks-pgseq
    # p090n-blocks: the runtime's storage and step entries (named here, so it lives to the end of the loop)
    blocks.release(ex)
    tape.release(ex)
    epoch_tape.release(ex)
    if weighted:
        ex.free(cw_dev)  # lane w600a (S2): the per-class weights' one upload of this fit
    _ = len(cfg.class_weight)
    _ = word^
    _ = pg_rates^
    _ = pg_step_lrs^
    _ = pg_state^
    return n_iter


# nn-losses-2 begin
def model_sequence_output(spec: ModelSpec) -> Bool:
    """True when the model ends in a log_softmax whose per-sample output has more than one axis (a sequence of
    log-probabilities, ctc's input)."""
    var last = spec.n_layers() - 1
    return spec.version == SPEC2_VERSION and is_nn_log_softmax(spec.kinds[last]) and spec.out_shape[last].ndim > 1


def model_ctc_dims(spec: ModelSpec) raises -> Tuple[Int, Int]:
    """(T, C) of a ctc model's output: a final log_softmax over the classes of (length, classes) samples."""
    var last = spec.n_layers() - 1
    if spec.version != SPEC2_VERSION or not is_nn_log_softmax(spec.kinds[last]) or spec.out_shape[last].ndim != 2:
        raise Error("model fit: ctc takes (length, classes) log-probabilities per sample: end the model with "
                    + "log_softmax() over (length, classes) samples")
    var o = spec.out_shape[last]
    if log_softmax_axis(spec.xargs[SPEC2_ARGS * last], o) != 1:
        raise Error("model fit: ctc takes log-probabilities over the classes: the final log_softmax must be over the "
                    + "last axis (dim=-1)")
    if o.d[1] < 2:
        raise Error("model fit: ctc needs at least two classes (the blank and one label)")
    return (o.d[0], o.d[1])
# nn-losses-2 end


# nn-unet-2 begin
def model_seg_output(kind: Int, shape: ShapeN) -> Bool:
    """True for a model output that is a convolution's (C, *spatial) logits: the final layer is a conv1d or conv2d
    (a segmentation network's 1 x 1 output convolution) and its sample has a channel axis and spatial axes."""
    # nn-layers-3d: conv3d last, so a conv2d or conv1d output does the same two compares as before
    return (kind == LAYER_CONV2D or kind == LAYER_CONV1D or kind == LAYER_CONV3D) and shape.ndim >= 2


def model_seg_dims(spec: ModelSpec) raises -> Tuple[Int, Int]:
    """(C, S) of a dice model's output: C class channels (the sample's first axis) over S = the product of the
    other axes (the pixels)."""
    var last = spec.n_layers() - 1
    if spec.version != SPEC2_VERSION or not model_seg_output(spec.kinds[last], spec.out_shape[last]):
        raise Error("model fit: dice and dice_ce take (channels, height, width) logits per sample, one channel a "
                    + "class: give input_shape and end the model on a convolution (no flatten, no final Softmax or "
                    + "Sigmoid)")
    var o = spec.out_shape[last]
    return (o.d[0], o.count() // o.d[0])


def _seg_output_admitted(prog: List[Int], kind: Int, shape: ShapeN) -> Bool:
    """parse_model_v2's refusal paths only (decisions-fix-1): True for a final convolution's (C, *spatial) output
    whose description admits it (its last word SPEC2_SEG_OUTPUT)."""
    return model_seg_output(kind, shape) and prog[len(prog) - 1] == SPEC2_SEG_OUTPUT


def _check_seg_fit(spec: ModelSpec, cfg: FitConfig) raises:
    """The refusals of the dice and dice_ce losses, once per fit (check_fit)."""
    _ = model_seg_dims(spec)
    if cfg.target != TARGET_DENSE:
        raise Error("model fit: dice and dice_ce take masks of the output's shape (one channel a class), not "
                    + "class labels")
    if cfg.reduction == REDUCTION_BATCHMEAN:
        raise Error("model fit: dice and dice_ce take reduction='mean' or 'sum'")
# nn-unet-2 end


def _seg_label_dims(spec: ModelSpec) raises -> Tuple[Int, Int]:
    """(C, S) of a model_predict OUT_SEG_ARGMAX output (lane small-fixes-1): C class channels over S pixels of a
    final convolution's (C, *spatial) logits; refuses every other model."""
    var last = spec.n_layers() - 1
    if spec.version != SPEC2_VERSION or not model_seg_output(spec.kinds[last], spec.out_shape[last]):
        raise Error("model predict: per-pixel labels need a segmentation model, one ending in a convolution over "
                    + "(channels, height, width) samples")
    var o = spec.out_shape[last]
    return (o.d[0], o.count() // o.d[0])


def _next_token_dims(spec: ModelSpec) raises -> Tuple[Int, Int]:
    """(length, vocab) of a model_predict OUT_NEXT_TOKEN output (lane p090n-bytelm): the (length, vocab) logits of a
    final lm_head; refuses every other model."""
    var last = spec.n_layers() - 1
    if spec.version != SPEC2_VERSION or spec.kinds[last] != LAYER_LM_HEAD or spec.out_shape[last].ndim != 2:
        raise Error("model predict: next tokens need a language model, one ending in an lm_head layer over "
                    + "(length, features) samples")
    var o = spec.out_shape[last]
    return (o.d[0], o.d[1])


def model_sequence_steps(spec: ModelSpec, operation: String) raises -> Int:
    """The padded sequence length T the model's recurrent layers (and multihead_attention's key_padding_mask) read,
    or 0 when it has none; refuses a model whose layers read sequences of different lengths. (Split out of
    model_lengths_check by lane stream-fits: Sequential.fit(source=) pads every batch to it.)"""
    var T = 0
    for i in range(spec.n_layers()):  # driver-loop: over layers (description metadata)
        if spec.version == SPEC2_VERSION and (spec.kinds[i] == LAYER_RECURRENT or spec.kinds[i] == LAYER_PROJECTED_LSTM):
            var t = spec.in_shape[i].d[0]
            if T != 0 and t != T:
                raise Error("ValueError: " + operation + ": lengths need every recurrent layer to read sequences "
                            + "of one length (" + String(T) + " and " + String(t) + " here)")
            T = t
    # nn-attention begin: multihead_attention's key_padding_mask reads the lengths (of the model input)
    for i in range(spec.n_layers()):  # driver-loop: over layers (description metadata)
        if spec.version == SPEC2_VERSION:
            var t = nn_attention_key_padding_length(spec.kinds[i], spec.xargs, i, spec.sample)
            if t != 0:
                if T != 0 and t != T:
                    raise Error("ValueError: " + operation + ": lengths need the recurrent layers and the "
                                + "key_padding_mask to read sequences of one length (" + String(T) + " and "
                                + String(t) + " here)")
                T = t
    # nn-attention end
    return T


def model_lengths_check(spec: ModelSpec, lengths: FP, N: Int, operation: String) raises:
    """Admission of a Sequential `lengths` argument (lane seq-blocks-3): the model has a recurrent layer, all its
    recurrent layers read sequences of one padded length T, and each of the N float32 lengths is a whole number
    from 1 to T. One comparison a row on the host, before any launch (as the recurrent estimators' admission,
    sequence/ops_impl.mojo rnn_lengths_of)."""
    var T = model_sequence_steps(spec, operation)
    if T == 0:
        raise Error("ValueError: " + operation + ": lengths apply to the recurrent layers (rnn, lstm, gru); this "
                    + "model has none")
    check_recurrent_lengths(lengths, N, T, operation, True)


def model_state_ranges(spec: ModelSpec) -> List[Int]:
    """The parameter vector's state ranges, (offset, words) pairs: words a forward writes and the
    optimizer never updates (a batch norm's running statistics). Empty for most models."""
    var out = List[Int]()
    if spec.version != SPEC2_VERSION:
        return out^
    for i in range(spec.n_layers()):  # driver-loop: over layers (description metadata)
        var k = spec.kinds[i]
        if is_block(k) and spec.param_off[i] >= 0:
            var r = bn_state(k, spec.xargs, i)
            if r[1] > 0:
                out.append(spec.param_off[i] + r[0])
                out.append(r[1])
    return out^


def _predict_split_same(spec: ModelSpec, rows_a: Int, rows_b: Int) -> Bool:
    """True when every Linear of `spec` takes the same split-K decision at
    rows_a and rows_b output rows (rows <= 0: no such chunk, always same)."""
    if rows_a <= 0 or rows_b <= 0:
        return True
    for i in range(spec.n_layers()):  # driver-loop: over layers (shape rule only, no data)
        if spec.kinds[i] != LAYER_LINEAR:
            continue
        var fi = spec.in_width[i]
        var fo = spec.arg0[i]
        if gemm_split_shape(rows_a, fo, fi) != gemm_split_shape(rows_b, fo, fi):
            return False
    return True


def predict_chunk_rows(spec: ModelSpec, N: Int, chunk: Int) -> Int:
    """The rows model_predict runs a chunk: the most rows whose inference
    scratch fits PREDICT_WHOLE_SET_BYTES (all N for most models) when no
    row's GEMM fold can move, else the caller's `chunk` (capped at N; see
    PREDICT_WHOLE_SET_BYTES above)."""
    var bs = chunk if chunk < N else N
    if bs >= N or spec.version == SPEC2_VERSION:
        return bs
    # float32 words a row: every layer's output (absorbed activations
    # counted anyway), LayerNorm's mean and rstd, the output, the transform
    # output and the (N, 2) probabilities (an over-estimate, never under)
    var per_row = 4 * spec.out_features()
    for i in range(spec.n_layers()):  # driver-loop: over layers (scratch estimate, no data)
        per_row += spec.out_width[i] + 2
    var cap = PREDICT_WHOLE_SET_BYTES // (4 * per_row)
    if cap <= bs:
        return bs
    var c = N if cap >= N else cap
    var old_tail = N - (N // bs) * bs
    var new_tail = N - (N // c) * c
    if not (
        _predict_split_same(spec, bs, c)
        and _predict_split_same(spec, bs, new_tail)
        and _predict_split_same(spec, bs, old_tail)
    ):
        return bs
    return c


def _layers_write_whole(spec: ModelSpec) -> Bool:
    """Whether every layer of `spec` is of a kind whose inference forward writes every word of each buffer it takes from
    the tape before a kernel reads it, so that the tape may hand it storage that is not zeros (`Tape.take_unfilled`):
    Linear (one GEMM over rows x cols, its activation in the same launch or in place), the activations and Softmax (one
    launch over rows x cols, or over the rows, each whole), LayerNorm (the output, the rows' means and scales; its two
    backward buffers are read by no inference), Dropout (the identity), Residual (one launch over the output), Reshape
    and Flatten (views). Every other kind keeps the filled storage until its own reading says so. One pass over the
    layer codes a call."""
    for i in range(spec.n_layers()):  # driver-loop: over layers (description metadata)
        var k = spec.kinds[i]
        if k == LAYER_LINEAR or k == LAYER_RELU or k == LAYER_SIGMOID or k == LAYER_TANH or k == LAYER_SOFTMAX:
            continue
        if k == LAYER_LAYER_NORM or k == LAYER_DROPOUT or k == LAYER_RESIDUAL or k == LAYER_RESHAPE or k == LAYER_FLATTEN:
            continue
        return False
    return True


def _graph_admit(spec: ModelSpec, has_blocks: Bool) raises:
    """nf-leftovers-2: graph= is for a model with a graph layer (autograd/nn_graph_kinds.mojo)."""
    if not has_blocks or not ngk_has_graph_layer(spec.kinds):
        raise Error("ValueError: graph= is for a model with a graph layer (gcn_conv, sage_conv, gat_conv, gin_conv)")


def model_predict[E: Exec, T: _ForwardTopology = _ModelForwardTopology](
    mut ex: E, spec: ModelSpec, X: CastIn, N: Int, Pin: FP, dst: FP, chunk: Int, transform: Int,
    classes_addr: Int = 0, n_classes: Int = 0, class_itemsize: Int = 0, lengths: Optional[FP] = None,
    resident: Bool = False, positions: Int = 0, graph: Int = 0, x_at: Int = 0, to: Int = 0,
) raises -> Int:
    """`to` (lane w1041): a hand-off slot's negative word: the values, probabilities or float labels stay on the device
    there and `dst` is unread; 0: host memory at `dst`.

    `x_at` (lane w833): the address of X's N x n_inputs float32 rows on the executor when they are there already (a
    hand-off slot the member store adopted): read in place, `X`'s own address unread; 0: X is the caller's array.

    dst (N, out) = the model's output on X (N, n_inputs), optionally
    through a row softmax (OUT_SOFTMAX) or an elementwise sigmoid
    (OUT_SIGMOID); OUT_PROBA2 (one output) writes the (N, 2) [1 - p, p] of
    the sigmoid p into dst instead; OUT_ARGMAX (the first-max-wins row
    argmax) and OUT_THRESHOLD (one output, sigmoid p > 0.5) write N float32
    class codes; OUT_SEG_ARGMAX (a final convolution's (C, *spatial)
    logits) writes the N * S int32 labels, the channel of the largest logit
    at each pixel. Dropout is the identity. Rows run in chunks of `chunk`
    so the tape's scratch stays bounded. Returns the words written to dst.

    With `classes_addr` (OUT_ARGMAX / OUT_THRESHOLD; lane migrate-neural-2)
    the codes stay on the executor and `gather_labels_device` writes the
    N labels classes[code] (`n_classes` items of `class_itemsize` bytes) to
    `dst`: the same launches, and only the labels come down.

    `lengths`: N float32 sequence lengths on the host for the recurrent
    layers (as model_fit_state's), uploaded once; each chunk reads its rows'.

    fp16 autocast (lane fp16-infer-1): a transform plus OUT_AUTOCAST_F16 runs
    the same transform under torch.autocast(dtype=torch.float16)'s op policy
    (_HalfForwardTopology): the instantiation T = _HalfForwardTopology,
    selected once a call on this refusal path only.

    `resident` (fp16-infer-2; fp16-storage-1 for float32 too): Pin is the
    model's resident weight block of this instantiation's precision
    (sequence/model_resident_device.mojo, model_resident_host.mojo: the
    float16 block built and rounded at the model's first float16 predict,
    the float32 block uploaded at its first float32 predict on a device or
    params_ itself on the host), read in place: no allocation, upload or
    rounding this call. The caller admits the block's precision
    (model_execution _resident_admit).

    OUT_NEXT_TOKEN (lane p090n-bytelm; a model ending in lm_head): the N int32 ids of each row's greedy next token,
    the largest logit at the row's last position, or, with `positions` (the host address of N float32 lengths, each
    from 1 to the sequence length, admitted by the caller), at position length - 1; ties keep the lowest id. The
    logits stay on the executor and only the ids come down."""
    if N < 1 or N >= MODEL_MAX_ROWS or chunk < 1:
        raise Error("model predict: the number of samples must be between 1 and 2^24 - 1 and chunk >= 1")
    if transform < OUT_RAW or transform > OUT_THRESHOLD:
        # lane small-fixes-1: OUT_SEG_ARGMAX is admitted on this refusal's path only, so the transforms of before
        # pay nothing new; it needs a segmentation output
        if transform != OUT_SEG_ARGMAX and transform != OUT_NEXT_TOKEN:  # lane p090n-bytelm: OUT_NEXT_TOKEN here
            comptime if not T.HALF:
                # fp16-infer-1: the autocast flag, tested after OUT_SEG_ARGMAX on this refusal path only, so no
                # transform of before makes a new compare; the half instantiation takes the plain transform
                if transform >= OUT_AUTOCAST_F16 and transform <= OUT_AUTOCAST_F16 + OUT_SEG_ARGMAX:
                    return model_predict[E, _HalfForwardTopology](
                        ex, spec, X, N, Pin, dst, chunk, transform - OUT_AUTOCAST_F16, classes_addr, n_classes,
                        class_itemsize, lengths, resident, x_at=x_at, to=to,
                    )
            raise Error("model predict: unknown output transform " + String(transform))
        if transform == OUT_SEG_ARGMAX:
            _ = _seg_label_dims(spec)
        else:
            _ = _next_token_dims(spec)
    if (transform == OUT_PROBA2 or transform == OUT_THRESHOLD) and spec.out_features() != 1:
        raise Error("model predict: binary probabilities and labels need a model with one output")
    if to < 0 and transform >= OUT_ARGMAX and classes_addr == 0:
        raise Error("model predict: class codes are not left in a hand-off slot of float32 rows")
    var D = spec.n_inputs
    var O = spec.out_features()
    var bs = predict_chunk_rows(spec, N, chunk)
    if X.rows != N or X.cols != D:
        raise Error("model predict: X must be (n_samples, " + String(D) + ")")
    # THE CALL'S STORAGE (lane w1131). A device executor takes its buffers from the sub-pool the last executor gave back
    # (sequence/exec_device.mojo, the buffer pool), which outlives every call: a repeated predict makes no buffer, with
    # no workspace a model would pin beside it. Each buffer below is written whole before it is read (X, the lengths and
    # the weights by their upload, the output and the results by their launches), so none is filled with zeros first
    # (`Exec.alloc_unfilled`: a fill was a launch over the buffer, one a buffer a call).
    var dX = FP(unsafe_from_address=x_at) if x_at != 0 else ex.alloc_unfilled(N * D)
    if x_at == 0:
        upload_cast(ex, dX, X)  # the caller's array as it is (autograd/cast_ops.mojo)
    var dLen = dummy_ptr()
    if lengths:
        if Int(lengths.value()) >= 0:  # (as a fit's)
            model_lengths_check(spec, lengths.value(), N, "predict")
        dLen = ex.alloc_unfilled(N)
        ex.take(dLen, lengths.value(), N)
    var P: FP
    # fp16-infer-2: the model's resident float16 block is read in place (rounded once, when it was built);
    # fp16-storage-1: so is its resident float32 block (uploaded once a model on a device; params_ itself, read-only,
    # on the host). One test a call, outside every loop.
    if resident:
        P = Pin
    else:
        P = ex.alloc_unfilled(spec.n_params)
        ex.upload(P, Pin, spec.n_params)
    # rows that run as one chunk are answered from where the last layer wrote them; several chunks are gathered in one
    # buffer (every row of it is written by its chunk's copy)
    var whole = bs >= N
    var dout = dummy_ptr() if whole else ex.alloc_unfilled(N * O)
    # (Removed, lane w1263: the compile-time refusal of -D MOJOLEARN_MODEL_CHAIN_FUSION in a build without the chain's
    # kernels. The group is the default wherever the kernels are held and the old opt-in word changes nothing anywhere;
    # refused, it failed every row and command line that still carried it on an Apple GPU build, for no A/B it could
    # mislead: where the kernels are absent the layers run, the same words. MODEL_CHAIN says which build this is.)
    var tape = Tape()
    if _layers_write_whole(spec):
        tape.take_unfilled()
    var topology = T(spec)
    comptime if T.HALF:
        # fp16-infer-1: a layer with no autocast form is refused before any launch; then the float16-compute
        # layers' weights and biases are rounded to binary16 in this call's executor copy P (the caller's
        # parameters are untouched), one launch a layer. fp16-infer-2: only when no resident block was given (the
        # host column, a model whose block is not kept); a resident block was rounded once, when it was built.
        topology.half_check()
        if not resident:
            model_half_round_params(ex, P, topology)
    # p090n-blocks: the block kinds' and tied heads' runtime, only for a description that has them
    var blocks = BlockKindRuntime()
    var has_blocks = spec.version == SPEC2_VERSION and nbk_runtime_wanted(spec.kinds, spec.xargs, LAYER_LM_HEAD)
    if has_blocks:
        nbk_runtime_setup(blocks, ex, spec.kinds, spec.xargs, spec.param_off, LAYER_LM_HEAD, False)
        topology.set_blocks(Int(MutPointer(to=blocks)))
    # nf-leftovers-2: predict(graph=) (one test a call)
    if graph != 0:
        _graph_admit(spec, has_blocks)
        nbk_graph_input(Int(MutPointer(to=blocks)), graph)
    var b0 = 0
    while b0 < N:  # driver-loop: over row chunks (bounded tape scratch)
        var B = bs if b0 + bs <= N else N - b0
        tape.reset()
        var x = tape.variable(ex, dX.unsafe_offset(b0 * D), B, D, False)
        var blens = Optional[FP]()
        if lengths:
            blens = Optional[FP](dLen.unsafe_offset(b0))
        var out = _model_forward_prepared(tape, ex, spec, P, P, x, False, UInt64(0), 0, topology, blens)
        if transform == OUT_SOFTMAX:
            # (fp16-infer-1: softmax is on autocast's float32 list: a float32 output, nothing rounded)
            out = tape.softmax(ex, out)
        elif transform == OUT_SIGMOID or transform == OUT_PROBA2 or transform == OUT_THRESHOLD:
            out = tape.sigmoid(ex, out)
            comptime if T.HALF:
                # fp16-infer-1: sigmoid runs in its input's dtype: a half output rounds once
                if topology.half_final():
                    _half_round_inplace(tape, ex, out)
        var answer = tape.value(out)
        if whole and (x_at == 0 or Int(answer) < x_at or Int(answer) >= x_at + 4 * N * D):
            dout = answer
        else:
            if whole:
                # a model of views alone answers with X itself, here the member store's words, which are no buffer of
                # this executor: they are copied into one
                dout = ex.alloc_unfilled(N * O)
            _copy(ex, dout.unsafe_offset(b0 * O), answer, B * O)
        b0 += B
    # lane small-fixes-1: the words written to dst are returned from the branch that wrote them (model_predict_native
    # read them back through a compare chain after the call). The code tests are ordered so that no transform of
    # before makes more compares than it did (PROBA2 1, ARGMAX 3, THRESHOLD 4, the raw outputs 2 where they made 3);
    # OUT_SEG_ARGMAX is the last branch.
    # ONE WAIT (lane w1131): the answer's copy is queued behind the kernels that write it and its own wait lands it
    # (`Exec.download`, `Exec.leave`); a wait of its own stood before each.
    var count: Int
    if transform == OUT_PROBA2:
        var two = ex.alloc_unfilled(N * 2)
        var q = Args()
        q.p0 = dout
        q.p1 = two
        ex.launch[OP_PROBA2](q, N * 2)
        comptime if T.HALF:
            # fp16-infer-2: under autocast `1 - p` of a float16 p is a float16 op: the pair is rounded once (p
            # itself is already a half value, so its rounding is the identity); a float32 p keeps float32
            if topology.half_final():
                _half_round_into(ex, two, two, N * 2)
        _answer_down(ex, two, N * 2, dst, to)
        count = N * 2
    elif transform >= OUT_ARGMAX:
        if transform == OUT_ARGMAX:
            var codes = ex.alloc_unfilled(N)
            var q = Args()
            q.p0 = dout
            q.p1 = codes
            q.i0 = O
            q.f0 = Float32(0.5)
            ex.launch[OP_AGM_ROW_ARGMAX](q, N)
            _codes_down(ex, codes, N, classes_addr, n_classes, class_itemsize, dst, to)
            count = N
        elif transform == OUT_THRESHOLD:
            var codes = ex.alloc_unfilled(N)
            var q = Args()
            q.p0 = dout
            q.p1 = codes
            q.i0 = O
            q.f0 = Float32(0.5)
            ex.launch[OP_AGM_THRESHOLD](q, N)
            _codes_down(ex, codes, N, classes_addr, n_classes, class_itemsize, dst, to)
            count = N
        elif transform == OUT_NEXT_TOKEN:
            # lane p090n-bytelm (admitted above): the vocabulary split inside each row as well as over rows on the
            # executor (agm_next_token_launch); only the N int32 ids come down
            var nt = _next_token_dims(spec)
            var picks = ex.alloc_unfilled(N)
            var dpos: Optional[FP] = None
            if positions != 0:
                var held = ex.alloc_unfilled(N)
                ex.upload(held, FP(unsafe_from_address=positions), N)
                dpos = held
            agm_next_token_launch(ex, dout, picks, N, nt[0], nt[1], dpos)
            ex.download(dst, picks, N)
            count = N
        else:
            # OUT_SEG_ARGMAX (admitted above): one thread a pixel over the logits on the executor; only the N * S
            # int32 labels come down
            var cs = _seg_label_dims(spec)
            var pixels = N * cs[1]
            var labels = ex.alloc_unfilled(pixels)
            var q = Args()
            q.p0 = dout
            q.p1 = labels
            q.i0 = cs[0]
            q.i1 = cs[1]
            ex.launch[OP_AGM_SEG_ARGMAX](q, pixels)
            ex.download(dst, labels, pixels)
            count = pixels
    else:
        _answer_down(ex, dout, N * O, dst, to)
        count = N * O
    blocks.release(ex)  # p090n-blocks (named here: the runtime lives past the last chunk's run)
    tape.release(ex)
    return count


def model_forward_train[E: Exec](
    mut ex: E, spec: ModelSpec, X: CastIn, N: Int, Pin: FP, dst: FP, seed: UInt64, step: Int,
    lengths: Optional[FP] = None,
) raises -> Int:
    """dst (N, out) = the model's TRAINING-mode output on X (N, n_inputs) as ONE batch (lane p090n-step,
    Sequential.forward): dropout on, keyed by `seed` and `step` (the masks the next training step on these rows
    draws), a batch norm normalizing by the batch's statistics. The forward of the fit's batch body
    (_model_forward_prepared, train True) on a copy of the parameters: nothing is written back, so a batch
    norm's running statistics are not updated. `lengths` as model_predict's. Returns the words written."""
    if N < 1 or N >= MODEL_MAX_ROWS:
        raise Error("model forward: the number of samples must be between 1 and 2^24 - 1")
    comptime if not HAS_DROPOUT:
        if spec.has_dropout():
            raise Error("model forward: Dropout is not available in this build")
    var D = spec.n_inputs
    var O = spec.out_features()
    if X.rows != N or X.cols != D:
        raise Error("model forward: X must be (n_samples, " + String(D) + ")")
    # (lane w1131: model_predict's storage rule: each of these is written whole before it is read, or never read)
    var dX = ex.alloc_unfilled(N * D)
    upload_cast(ex, dX, X)
    var blens = Optional[FP]()
    if lengths:
        model_lengths_check(spec, lengths.value(), N, "forward")
        var dLen = ex.alloc_unfilled(N)
        ex.upload(dLen, lengths.value(), N)
        blens = Optional[FP](dLen)
    var P = ex.alloc_unfilled(spec.n_params)
    ex.upload(P, Pin, spec.n_params)
    # the parameters' gradient slots, as the fit's forward records them (no backward runs)
    var Gr = ex.alloc_unfilled(spec.n_params)
    var tape = Tape()
    var topology = _ModelForwardTopology(spec)
    # lane p090n-kinds2: the block kinds' and tied heads' runtime, as the fit makes it (training mode: a tied head
    # records its gradient leaf), only for a description that has them (one scan of the layer codes a call)
    var blocks = BlockKindRuntime()
    if spec.version == SPEC2_VERSION and nbk_runtime_wanted(spec.kinds, spec.xargs, LAYER_LM_HEAD):
        nbk_runtime_setup(blocks, ex, spec.kinds, spec.xargs, spec.param_off, LAYER_LM_HEAD, True)
        topology.set_blocks(Int(MutPointer(to=blocks)))
    tape.reset()
    var x = tape.variable(ex, dX, N, D, False)
    var out = _model_forward_prepared(tape, ex, spec, P, Gr, x, True, seed, step, topology, blens)
    ex.download(dst, tape.value(out), N * O)  # (from where the last layer wrote it; its own wait lands it)
    blocks.release(ex)  # p090n-kinds2 (named here: the runtime lives past the forward's run)
    tape.release(ex)
    return N * O


def model_backward_input[E: Exec](
    mut ex: E, spec: ModelSpec, X: CastIn, N: Int, Pin: FP, G: FP, dst: FP, transform: Int, train: Bool, seed: UInt64,
    step: Int,
) raises -> Int:
    """dst (N, n_inputs) = the gradient with respect to X of the sum of G times the model's output on X (lane w1106i,
    Sequential.backward): the forward is the one the caller names, and the backward the fit's own rules, seeded with G. `train`
    False: model_predict's inference forward, with its transform (OUT_RAW; OUT_SOFTMAX; OUT_PROBA2, whose G has the two columns
    of [1 - p, p]), in the same row chunks; True: model_forward_train's, one batch, its masks keyed by `seed` and `step` and
    its batch norms on the batch. The parameters are read; their gradients are the training step's, and are not kept here."""
    if N < 1 or N >= MODEL_MAX_ROWS:
        raise Error("model backward: the number of samples must be between 1 and 2^24 - 1")
    if transform != OUT_RAW and transform != OUT_SOFTMAX and transform != OUT_PROBA2:
        raise Error("model backward: unknown output transform " + String(transform))
    comptime if not HAS_DROPOUT:
        if train and spec.has_dropout():
            raise Error("model backward: Dropout is not available in this build")
    var D = spec.n_inputs
    var O = spec.out_features()
    if X.rows != N or X.cols != D:
        raise Error("model backward: X must be (n_samples, " + String(D) + ")")
    var pair = transform == OUT_PROBA2
    if pair and O != 1:
        raise Error("model backward: binary probabilities need a model with one output")
    var W = 2 if pair else O
    var dX = ex.alloc_unfilled(N * D)
    upload_cast(ex, dX, X)
    var dG = ex.alloc_unfilled(N * W)
    ex.upload(dG, G, N * W)
    var dgx = ex.alloc(N * D)  # (zeros: the answer where the output does not depend on X)
    var P = ex.alloc_unfilled(spec.n_params)
    ex.upload(P, Pin, spec.n_params)
    # (an inference forward records no parameter's gradient; a block kind's own rule is still given a place of its own to
    # write, never the parameters the next chunk reads: audit w1106l)
    var Gr = ex.alloc(spec.n_params) if train or spec.version == SPEC2_VERSION else P
    var turn = dummy_ptr()
    if pair:  # d(sum G [1 - p, p]) / dp = G1 - G0: the rows times (-1, 1)
        turn = ex.alloc_unfilled(2)
        _fill(ex, turn, 1, Float32(-1))
        _fill(ex, turn.unsafe_offset(1), 1, Float32(1))
    var tape = Tape()
    var topology = _ModelForwardTopology(spec)
    var blocks = BlockKindRuntime()
    var rules_scratch = 0
    if spec.version == SPEC2_VERSION and nbk_runtime_wanted(spec.kinds, spec.xargs, LAYER_LM_HEAD):
        nbk_runtime_setup(blocks, ex, spec.kinds, spec.xargs, spec.param_off, LAYER_LM_HEAD, train)
        rules_scratch = blocks.scratch_address()
        topology.set_blocks(Int(MutPointer(to=blocks)))
    var bs = N if train else predict_chunk_rows(spec, N, 4096)
    var b0 = 0
    while b0 < N:  # driver-loop: over row chunks (bounded tape scratch), as model_predict's
        var B = bs if b0 + bs <= N else N - b0
        tape.reset()
        var x = tape.variable_into(ex, dX.unsafe_offset(b0 * D), dgx.unsafe_offset(b0 * D), B, D)
        var y = _model_forward_prepared(tape, ex, spec, P, Gr, x, train, seed, step, topology)
        if transform == OUT_SOFTMAX:
            y = tape.softmax(ex, y)
        elif pair:
            y = tape.sigmoid(ex, y)
        var g: Tensor
        if pair:
            var two = tape.variable(ex, dG.unsafe_offset(b0 * 2), B, 2, False)
            var signs = tape.variable(ex, turn, 2, 1, False)
            g = tape.linear(ex, two, signs)
        else:
            var lines = tape.rows(y)
            g = tape.variable(ex, dG.unsafe_offset(b0 * O), lines, B * O // lines, False)
        if spec.version == SPEC2_VERSION:
            tape.backward_with_rules(ex, y, g, ModelRules(rules_scratch))
        else:
            tape.backward_with_rules(ex, y, g, NeuralRules())
        b0 += B
    ex.download(dst, dgx, N * D)  # (its own wait lands it, behind the backward that writes it)
    blocks.release(ex)  # (named here: the runtime lives past the last chunk's run)
    tape.release(ex)
    return N * D


@always_inline
def _answer_down[E: Exec](mut ex: E, src: FP, n: Int, dst: FP, to: Int) raises:
    """model_predict's `n` words to the host at `dst`, or into the hand-off slot `to` names (lane w1041)."""
    if to < 0:
        ex.leave(to, src, n, LEAVE_WORDS)
    else:
        ex.download(dst, src, n)


@always_inline
def _codes_down[E: Exec](mut ex: E, codes: FP, N: Int, classes_addr: Int, n_classes: Int, class_itemsize: Int,
                         dst: FP, to: Int) raises:
    """model_predict's N class codes: gathered on the executor into classes[code] (classes_addr; float labels left in the
    hand-off slot `to` names when it is negative) or downloaded."""
    if classes_addr != 0:
        gather_labels_device(ex, codes, N, classes_addr, n_classes, class_itemsize, to if to < 0 else Int(dst))
    else:
        ex.download(dst, codes, N)
