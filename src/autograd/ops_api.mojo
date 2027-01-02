# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPERATION SESSION: the tape's forward operations, one call each, for
composing new inference and hybrid algorithms (lane ag-ops-api, 2026-10-19).

An `OpsSession` owns one executor and one `Tape` and a table of live
tensors by integer handle. Every operation is a tape method (or one of the
tape's losses, layers, data steps or metrics) on the session's executor, so
a composition built here runs the kernels the trainers run and gives the
same bits on Apple, NVIDIA, AMD and the host. In inference mode (the
default) the tape keeps no graph; with recording on, the same composition is
differentiable: `backward` then `gradient_into` per leaf.

Handles: `(generation << 24) | (slot + 1)`, so a freed handle never names
the tensor that later takes its slot. Storage: a computed tensor's values
live in tape storage until `reset` or `close`; an uploaded tensor owns its
buffer, which `reset` keeps (re-registered as a fresh leaf of the next
graph) and `free` returns at the next `reset` or `close` (a recorded graph
may still read it before then).

Sessions live in a process-wide table (`std.ffi._Global`, one per numeric
tier, as `sequence/seq_tensor.mojo`); each entry records its executor kind,
so a host-binding call never reaches a device session. No new kernels: the
operations launch the tape's, the losses', the metrics' and the trainers'
existing opcodes (autograd/ops.mojo, autograd/loss_ops.mojo,
autograd/data_ops.mojo, sequence/ops.mojo OP_FILL / OP_COPY /
OP_GATHER_ROWS / OP_MLP_PERM).

Optimizers (lane ag-session-optim, 2026-10-19): `optimizer` makes an
optimizer of the session (SGD with momentum and Nesterov, Adam, AdamW, with
weight decay and Sequential.compile's learning-rate schedules); `step`
updates trainable uploaded tensors IN PLACE on the executor from the last
backward's gradients, one OP_OPT launch per parameter (autograd/optim.mojo
step_lr, the element body and the host scalars every sequence trainer
runs), with the moment buffers and the step count held in the session, per
(optimizer, parameter), allocated at the parameter's first step. The update
is elementwise and its host scalars depend on the step count and the
learning rate alone, so a parameter stepped here gets the words
Sequential.fit's one flat launch gives it (sequence/recurrent.mojo
opt_step: the same OP_OPT arguments, opt_scalars word for word).

Higher order (lane ag-ho-session, plan AUTOGRAD_HIGHER_ORDER (git history)
section 5): `backward_graph` records the backward pass itself
(autograd/higher.mojo backward_scalar_recorded), so `grad_handle` returns a
gradient as a session tensor that later operations and a second backward
can use; `backward_seed`, `vjp`, `hvp` and `jvp` are built from it with tape
operations only (no new kernels).

Captured programs (lane ag-program, autograd/program.mojo): an inference
session logs its operation calls; `capture(inputs, outputs)` keeps the
logged operations the outputs depend on as a program, and `run_program`
replays it in one call (inputs uploaded, every node through `_op_run` with
its recorded arguments on a scratch tape, parameters read in place,
outputs downloaded). No new kernels.

Index tensors (lane ag-program-embedding): `upload_ids` makes a session
tensor of int32 words (the caller's integer array cast on the executor by
upload_cast_i32, the cast the embedding's and take's caller-array form
runs); `embedding` and `take` take such a tensor as their second input, so
a captured program records the ids as a value (an input of kind
PROGRAM_IN_IDS, uploaded through the same cast at each run) instead of an
address. The eager words are the caller-array form's: the same int32 words
reach the same Tape.embedding and rankn_take kernels."""
from std.memory.alloc import unsafe_alloc
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.ops import (
    FP, Args, OP_FILL, OP_COPY, OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_LION, OPT_ADAMAX, OPT_NADAM, OPT_RMSPROP,
    OPT_ADAGRAD, dummy_ptr, OP_ONE_HOT,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, identical_div
from checks.mode_policy import FAST_BUILD  # lane w1195: a marked product's dispatch (`_op_run_tensors`)
from autograd.tape import Tape, Tensor, IdsHandle
from autograd.ops import RELU, SIGMOID, TANH, SOFTMAX, ADD, SUBTRACT, MULTIPLY, DIVIDE, RESHAPE, AXIS_ALL, AXIS_ROWS, AXIS_COLS
from autograd.layers import NeuralRules, layer_norm
from autograd.transformer_primitives import graph_rms_norm, graph_rotary, graph_transformer_linear, graph_transformer_softmax
from autograd.higher import backward_recorded, backward_recorded_to, backward_scalar_recorded
from autograd.asked_gradients import ASKED_GRADIENTS_ONLY, AskedOnly, StoredGradients, asked_flags, goes_on  # lane w1194
from autograd.losses import mse, mae, huber, binary_cross_entropy_with_logits, cross_entropy, REDUCTION_NONE
from autograd.session_loss_options import slo_admit_ids
from autograd.ce_classes_body import slo_leading_shape, slo_codes_ids, SLO_NO_IGNORE, slo_cross_entropy_classes
from autograd.data import permutation
from autograd.metrics import accuracy, accuracy_from_scores, log_loss, roc_auc
from core.cast_in import CastIn, cast_in_kind
from autograd.cast_ops import upload_cast, upload_cast_i32
from autograd.program import (
    OpsLog, OpsProgram, PROGRAM_IN_FLOAT, PROGRAM_IN_IDS, PROGRAM_PARAM_WEIGHT, PROGRAM_PARAM_STATE,
    PROGRAM_PARAM_STATE_WORDS, program_refuses_node, program_sparse_tables, same_shape, shape_text,
)
from autograd.program_tools import ProgramTrace, program_op_name
from autograd.program_inference_metadata import PreparedInferenceReplay, RewrittenRun
from std.time import perf_counter_ns
from autograd.optim import (
    OptimizerConfig, OptimizerState, optimizer_config_packed, optimizer_slots, step_lr, optimizer_clips,
    clip_norm_accumulate, optimizer_refuse_sparse, step_lr_clipped,
)
from autograd.optimizer_requests import OpsOptimizerExtras, ops_optimizer_extras_default
from autograd.optimizer_requests import (
    OPS_OPT_INTS, OPS_OPT_FLOATS, OpsOptimizerRequest, OpsOptimizerStateValue, OpsOptimizerRestoreRequest,
    ops_optimizer_request, ops_optimizer_restore_request,
)
from autograd.epoch_schedule import SCHED_CONSTANT, SCHED_STEP, SCHED_EXPONENTIAL, epoch_lr
# nn-blocks-pg begin: optimizer parameter groups (autograd/nn_pg.mojo)
from autograd.nn_pg import ParamGroupTable, pg_check_membership
# nn-blocks-pg end
# Rank-N tensors (lane ag-rankn-python, plan AUTOGRAD_RANKN (git history)): the
# core's shape metadata and views, the fold / bmm / layout / conv lanes'
# entries, and the shared glue (autograd/rankn_api.mojo).
from autograd.rankn import RN_MAX_RANK, ShapeN, rn_normalize_axis
from autograd.rankn_fold import rankn_binary, rankn_sum, rankn_max
from autograd.rankn_bmm import rankn_matmul
from autograd.rankn_layout import rankn_concat, rankn_narrow, rankn_take
from autograd.rankn_conv import rankn_conv2d, rankn_max_pool2d, rankn_avg_pool2d
from autograd.rankn_api import (
    RN_CONCAT_MAX, RankNRules, rn_as_shape, rn_axis_mask, rn_check_permutation, rn_dims,
    rn_mask_axes, rn_reduced, rn_resolve, rn_shape, rn_softmax_along,
)
# The import elementwise family (lane ag-import-kernels, docs/plans/
# MODEL_IMPORT.md 3.3): session codes 48..76 below, kernels in
# autograd/import_ops.mojo, tape calls in autograd/import_api.mojo, ImportRules in autograd/import_rules.mojo.
from autograd.import_ops import (
    IMP_ERF, IMP_GELU_ERF, IMP_GELU_TANH, IMP_SOFTPLUS, IMP_SILU, IMP_LEAKY_RELU, IMP_ELU,
    IMP_HARD_SIGMOID, IMP_HARD_SWISH, IMP_CLIP, IMP_ABS, IMP_FLOOR, IMP_CEIL, IMP_ROUND, IMP_SIN,
    IMP_COS, IMP_SIGN, IMP_RECIPROCAL, IMP_NOT, IMP_POW_SCALAR, IMP_POW, IMP_MINIMUM, IMP_MAXIMUM,
    IMP_EQ, IMP_AND, IMP_OR, IMP_BOOL,
)
from autograd.import_api import (
    imp_unary, imp_binary, imp_where, imp_expand, imp_argmax, imp_pad, imp_cumsum, imp_gather_nd,
)
from autograd.import_rules import ImportRules
# Block step ops (lane x1-executor-state-and-step-ops): session codes 81..84,
# the resident decode sessions' step bodies over session tensors.
from sequence.exec_device import DeviceExec
from autograd.block_step_ops import (
    OPS_M1_STEP, OPS_M2_STEP, OPS_M3_STEP, OPS_ATTN_STEP, BlockStepScratch, is_block_step, block_step_check,
    ATTN_STEP_TAG, attn_step_train_run, step_train_tag, mamba_step_train_run,
    block_step_run, block_weight_sizes, block_state_sizes, block_offsets, block_guard, block_int_words,
    block_part_floats, BLOCK_PART_WEIGHTS, BLOCK_PART_STATE, BLOCK_PART_WORDS, attn_append_restore,
    OPS_LINEAR15, linear15_run,
)
from autograd.rules_step_ops import StepOpRules
from autograd.rules_recurrent import OPS_RNN_SCAN, rnn_cell_last, rnn_scan_op
from autograd.projected_lstm import (
    OPS_PROJECTED_LSTM, OPS_PROJECTED_LSTM_OUTPUT, projected_lstm, projected_lstm_check_lengths, projected_lstm_output,
)
# scvi-1 begin: lgamma, digamma, randn_like and the count log-likelihoods (session codes 240..249)
from autograd.special_session import OPS_SPF_FIRST, OPS_SPF_LAST, spf_session_op, spf_session_name
from autograd.function_node import fn_key_of, fn_node_words  # lane w1097 (a draw's refusing node)
from autograd.constant_operand import constant_operand  # lane w1097
from autograd.op_refusals import DRAW_WORDS, INFERENCE_ONLY_WORDS, op_draws, op_inference_only
# fft-2: the spectral family (autograd/spectral_session.mojo)
from autograd.spectral_session import OPS_SPX_FIRST, OPS_SPX_LAST, OPS_SPX_ADJOINT, spx_session_op
# scvi-1 end
# lane w877 begin: a public function as a node (session codes 310, 311; autograd/function_node.mojo) and the
# derivative rules of function nodes (autograd/function_rules.mojo)
from autograd.function_node import (
    OPS_FUNCTION, OPS_FUNCTION_OUTPUT, FnNodes, FnPlan, FnRecord, FnAttach, FnRefusal, FnRuleFound, fn_plan_build, fn_call,
    fn_outputs, fn_lend_text_field, fn_result_notices, fn_ran_gpu, fn_tensor_form, fn_tensor_shape, fn_refusal_name,
    fn_refusal_text, fn_text_of, fn_field_dtype, fn_device_reads,
    FN_IN_FIELD, FN_IN_TENSOR, FN_IN_DOWNLOAD, FN_OUT_ALIAS, FN_OUT_UPLOAD, FN_OUT_CAST, FN_OUT_NONE,
    FN_OUT_FIELD, FN_T_FLOAT, FN_T_IDS, FN_T_IDS_CAST, FN_T_NONE, fn_plan_release,
    fn_cell_refusal,
)
from autograd.function_args import (
    FnView, FnLending, FN_ARG_INPUT, FN_ARG_TEXT, FN_ARG_TEXT_FIELD, FN_ARG_CONST, fn_lend_held, fn_lend_sparse,
    fn_view_value, fn_view_setting, fn_held_view,
)
from autograd.function_node import FnOut, fn_output_listed  # lane w885
# lane w998: a node that keeps device answers, a node whose function answers no number, and a tensor written in place
from autograd.function_node import fn_keeps_there, fn_token_entry, fn_outputs_clear, FN_TOKEN_NUMBER, FN_KEEPS_THERE
# lane w998a: the plan's one word for these (`FnPlan.special`) and what folds a node's marks into it, once per node
from autograd.function_node import (
    fn_plan_marks, fn_written_alone, FN_SP_MARKED, FN_SP_WRITES, FN_SP_RETURNED, FN_SP_NO_GRAD, FN_SP_TEXTS,
    FN_SP_TOKEN, FN_SP_KEEPS, FN_SP_STATES, FN_SP_STATE_SHIFT,
)
from autograd.function_node import FN_SP_TEXT_VALUE, FN_SP_STATE_MAX  # lane w1009
from autograd.function_node import FN_SP_FILLS  # audit w1040a
# lane w1277: a tensor given for a value that the function reads where it lies on the device (`_function_values_there`)
from autograd.function_node import fn_value_reads, FN_VALUE_SEVERAL, FN_VALUE_DTYPES
from autograd.function_args import FN_ARG_WRITTEN, FN_ARG_WRITTEN_ITEM, FN_ARG_PAIRS, FN_ARG_STATE_HELD, FN_ARG_MARKED
# lane w1026: a function's kept output, which its own derivative rule reads (welch's spectra of the segments), and what the
# binding of a node's gradient depends on beside its shapes
from autograd.function_node import fn_kept_entry, FN_KEEPS_OUTPUT, FN_KEPT_NUMBER, FN_SP_KEPT
from autograd.function_node import FN_EXTENT_NONE, FN_EXTENT_DET, FN_EXTENT_KEPT
from autograd.member_node import (
    member_function_states, member_texts_marked, member_held_plan, member_text_value, MEMBER_TEXTS_OUTPUT,
)
from core.fn_entry_kit import fields_mint  # lane w885: the numbers of a call as a rule's tensors
from core.c_array_block import CArrayBlock
# lane w1110: THE SESSION IMPORTS NO FAMILY'S RULES (AGENTS.md "Where a body lives"). Every question it has about a
# derivative rule goes through autograd/function_rules.mojo, the session's side of the rule door
# (autograd/rule_door.mojo), to the unit that holds the function or the class. Before, this block imported thirteen
# families' modules (the solvers' conditions and extent, the determinant's form, a matrix equation's warning, the words
# of six families, the estimators' table, the layers' marks, the fits' kinds, a kernel's text), and every one of them
# was compiled into each unit that holds a session
from autograd.function_rules import (
    fn_rule_find, fn_rule_programs, fn_rule_call_extent, fn_rule_unmet, fn_rule_failed, fn_rule_words,
    fn_rule_net_moved, fn_rule_member, fn_rule_fit_keys, fn_rule_theta_text, fn_rule_door, fn_rule_fft_words,
    member_rule_word,
)
from autograd.rule_door import (
    RULE_T_PAIRS, RULE_T_PARTS, RULE_T_VALUES, RULE_T_SOLVER, RULE_T_WARNED, RULE_T_MOVES, RULE_T_LINES, RULE_T_ONCE,
    RULE_NET_NEEDS as MEMBER_NET_NEEDS, RULE_NET_REPLACES as MEMBER_NET_REPLACES, RULE_NET_AFTER as MEMBER_NET_AFTER,
    RULE_NET_MOVES as MEMBER_NET_MOVES,
    RULE_FIT_OTHER as MEMBER_FIT_OTHER, RULE_FIT_X as MEMBER_FIT_X, RULE_FIT_XY as MEMBER_FIT_XY,
    RULE_FIT_XL as MEMBER_FIT_XL, RULE_FIT_XYW as MEMBER_FIT_XYW, RULE_FIT_XLW as MEMBER_FIT_XLW,
    RULE_FIT_Y as MEMBER_FIT_Y, RULE_FIT_Y_KEYED as MEMBER_FIT_Y_KEYED, RULE_FIT_SETTINGS as MEMBER_FIT_SETTINGS,
    RULE_FIT_THETA as MEMBER_FIT_THETA, RULE_FIT_XY_KEYED as MEMBER_FIT_XY_KEYED, RULE_FIT_XYW_KEYED as MEMBER_FIT_XYW_KEYED,
    RULE_FIT_NAMED as MEMBER_FIT_NAMED, RULE_FIT_INPUT as MEMBER_FIT_INPUT, RULE_FIT_VALUE as MEMBER_FIT_VALUE,
    RULE_SPARSE_NUMBERS as SPARSE_NUMBERS,
)
# lane w1106e: a sparse argument by its parts, for the rules that read one
from autograd.function_args import FN_ARG_SPARSE
from autograd.function_node import FN_EXTENT_PARTS
from core.fn_entry_kit import fn_lent
from autograd.function_node import FnGuard, fn_guard_text  # lane w882
from autograd.function_lend import (  # lane w880
    fn_lends, fn_adopt, fn_disown, fn_fetch,
)
from core.device_array_rule import device_lend_record, device_lend_word  # (the one device record: w928 need 6)
from core.device_array_rule import member_keyword_dtypes, member_keyword_lent  # lane w1183: `_member_reads`
# lane w887: an estimator as a node (autograd/member_node.mojo) and its derivative rules (autograd/member_family.mojo)
from autograd.function_args import FN_ARG_STATE, FN_ARG_TABLE, fn_lend_table
from autograd.member_node import (
    MEMBER_NONE, member_notices_into, member_release, member_rule_values, member_state_refusal, member_class_refusal,
    member_state_words, member_reads_device, MEMBER_NEW, MEMBER_SAVED, member_lent_put, MEMBER_METHOD,
)
from autograd.member_node import member_fitted_label  # lane w1100 (audit w1100a)
# (lane w1110: the estimators' rule table, the layers' marks (lane w914), the kinds of a fit (lanes w1097, w1100, w1106d)
# and a kernel's text were imported here from seven rule modules; they are asked through the rule door, above, and the
# words MEMBER_NET_* and MEMBER_FIT_* are autograd/rule_door.mojo's RULE_NET_* and RULE_FIT_*, which the families'
# rules import too)
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE
from autograd.tape import LEAF_GONE, LEAF_MADE
from core.fn_entry_kit import fn_field_dims, fn_cast_kind
from core.result_array import ResultArray, result_shaped
from core.result_store import result_at, FunctionResultPtr
from core.verify_c import verify_c_result_free, verify_c_state_class
from core.verify_c import VerifyCPacked  # lane w1382: a function node's packed values, out for its call (`_function_run`)
from autograd.member_node import member_call  # lane w1382: the branch `fn_call` made, at its one caller
from core.member_dtypes import member_dtype_bytes, MEMBER_F32, MEMBER_I32, MEMBER_BOOL, MEMBER_BF16, MEMBER_F16
from core.member_dtypes import MEMBER_C64, MEMBER_C128, MEMBER_U8, MEMBER_F64  # lane w998: pairs read as complex
from core.member_dtypes import MEMBER_I64  # lane w998a: the word a texts' tensor holds (`_function_values`)
from core.resident_upload_count import handoff_counts, handoff_crossings_at  # lane w928: the downloads an entry makes itself
from core.resident_upload_count import handoff_host_blocks_at  # audit w1302: the blocks a chain hands on in host memory
from core.member_families import MEMBER_FAMILY_CHOLESKY  # lane w1132b: `_member_reads`
from core.member_families import MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_EXPLAIN  # lanes w1143, w1184: `_member_reads`
# lane w1452: `_member_reads_x`, `_member_y_dtypes`, `_member_reads_block`
from core.member_lend_dtypes import member_lend_block_dtypes, member_lend_x_dtypes, member_lend_y_dtypes
from core.abi.abi_core import MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT  # lanes w1090, w1108: `_member_reads_y`, `_member_reads_w`
from core.abi.abi_core import MEMBER_OP_SCORE  # lane w1143: the same two
from core.cast_in import CAST_KIND_UNSIGNED, CAST_KIND_FLOAT
# lane w877 end
from autograd.row_adjoint import OPS_ROW_ADJOINT, row_adjoint  # lane w886: softmax's and logsumexp's one derivative
from autograd.pair_adjoint import OPS_PAIR_ADJOINT, pair_adjoint  # lane w1026: a table of distances' backward in m n memory
from autograd.wide import OPS_WIDE, WIDE_WIDEN, WIDE_FIELD, wide_op, wide_shape  # lane w1026: a rule's operations in float64
# lane w1456: a float64 tensor of the session (its mark, the two casts, its read-back's shape)
from autograd.wide import WIDE_NARROW, wide_numbers
from autograd.wide_ops import OP_WIDE_WIDEN
from autograd.function_rules_build import rule_input, rule_node, rule_output  # (the two casts' programs: `_wide_cast_bind`)
from autograd.function_rules import FLOAT64_RULE_WORDS, fn_rule_programs_of  # (a float64 call's binding: `_function_bound_wide`)
from autograd.function_rules import FLOAT64_VALUE_WORDS  # (lane w1463: lane w1465's hookup)
from autograd.rule_door import RULE_T_WIDE
from autograd.function_args import FN_ARG_WIDE  # lane w1026: a wide value lent as the float64 array it is
# gnn-edge-1 begin: nn_conv, dmpnn, mesh_block (session codes 300..309, autograd/gnn_edge.mojo)
from autograd.gnn_edge import OPS_GNN_FIRST, OPS_GNN_LAST, OPS_GNN_DMPNN, gnn_session_op
from autograd.gnn_rules import GnnIndexCache
# gnn-edge-1 end
# Lane rnn-parity-B: the weighted per-step losses (session code 95) and the
# recurrent layer's padded-step zeroing (autograd/per_step_ops.mojo).
from autograd.per_step_ops import OPS_WEIGHTED_LOSS, weighted_loss, rnn_zero_padded
from sequence.ops import CELL_LSTM
from sequence.recurrent import fill as _seq_fill
# Generation ops (lane x45c): the language model's token pick and the decode
# loop's condition, session codes 85, 86 (autograd/generation_ops.mojo).
from autograd.lm_head_v2_op import OPS_LM_HEAD_V2
from autograd.lm_head_v2_graph import graph_lm_head_v2
from autograd.small_mlp_op import (
    OPS_SMALL_MLP, SMALL_MLP_TAG, small_mlp_check, small_mlp_workspace_floats, small_mlp_forward_device,
)
# CNNClassifier's tuned conv block and head (lane r1-restore-measured-winners):
# session codes 90, 91 (autograd/cnn_block_op.mojo).
from autograd.cnn_block_op import (
    OPS_CNN_CONV_BLOCK, OPS_CNN_LINEAR, CNN_CONV_BLOCK_TAG, CNN_LINEAR_TAG, CNN_HOST_BLOCK_FORWARD,
    CNN_HOST_LINEAR_FORWARD, cnn_block_words, cnn_block_out_dims, cnn_block_saved_sizes, cnn_block_keep,
    cnn_block_forward_device, cnn_linear_forward_device,
)
# Lane r1-restore-measured-winners (2026-11-09): the byte LM trainer's
# embedding backward as an op (autograd/lm_embedding_op.mojo), code 93.
from autograd.lm_embedding_op import OPS_LM_EMBEDDING, LM_EMBEDDING_TAG, lm_embedding_scratch_words
from autograd.embedding_ops import (
    AG_EMB_PLAN_SORT, embedding_refuse_shape, embedding_check_words, embedding_refuse_ids, embedding_forward_into,
    embedding_perm_words,
)
from autograd.generation_ops import (
    OPS_LM_PICK, OPS_LM_ALIVE, is_generation_op, generation_op_check, generation_op_name, lm_pick_run,
    lm_alive_run, lm_pick_scratch_words, is_ruled_generation_op, lm_ruled_pick_check, lm_ruled_pick_run, LM_PICK_SAMPLE,
    OPS_LM_BEAM, OPS_LM_RULED_PICK,
)
from transformer.generation_rules import ruled_words
from autograd.generation_beam_ops import (
    LmBeamBuffers, LmBeamScratch, lm_beam_cache_floats, lm_beam_cache_run, lm_beam_check, lm_beam_run,
)
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from autograd.op_declared import OPR_AS_FIRST, OPR_AS_LAST_TWO, OPR_INTS, op_result_ints  # lane w1131
# lane w1176: a chain of elementwise steps as one node (its words: autograd/op_declared.mojo THE CHAIN'S WORDS)
from autograd.op_declared import OPC_CHAIN, CHAIN_REG, CHAIN_NONE
from autograd.op_declared import op_is_elementary  # audit w1474a: log1p .. tan (320..324)
from autograd.chain_api import chain_launch, chain_steps
# nn-blocks-cbw begin: user-defined backward rules (autograd/nn_cbw.mojo)
from autograd.tape import BackwardRules
from autograd.nn_cbw import (
    OPS_CUSTOM_VJP, NN_CBW_TAG, CbwOp, CbwRecord, CbwState,
    cbw_bind, cbw_from_words, _fnv,
)
# nn-blocks-cbw end
# lane w1418 begin: the recorded pull of a graph that holds custom nodes (its statements stood in
# autograd/pull_recorded.mojo, whose functions now forward here) and the pull of a program as one operation
# (autograd/program_pull.mojo). The recorded backward's own pieces: autograd/higher.mojo
from autograd.higher import lower_vjp, recorded_admit, recorded_leaves, recorded_table
from autograd.higher_import import import_recorded
from autograd.higher_ops import higher_refusal
from autograd.higher_rankn import rankn_recorded
from autograd.layers import LAYER_NORM
from autograd.ops import CUSTOM, LEAF
from autograd.program_pull import OPS_PROGRAM_PULL, PULL_LEVELS, PullOp, PullState, pull_from_words, pull_units_of, pull_value_of
# lane w1418 end
# session-ops begin: Sequential's layers as Session ops, codes OPS_LAYER_FIRST..OPS_LAYER_LAST, and the rules that
# differentiate their nodes in a session (autograd/session_layer_rules.mojo)
from autograd.session_layer_rules import (
    LayerRules, OPS_LAYER_FIRST, OPS_LAYER_LAST, OPS_LAYER_POOL_FIRST, OPS_LAYER_RESIZE_FIRST, OPS_LAYER_REST_FIRST,
    OPS_LAYER_EXTRA_FIRST,
)
# session-ops-extra begin: sequence_mask, topk, gather along an axis, logsumexp, soft-target cross-entropy
from autograd.session_ops_extra import (
    OPS_SEQUENCE_MASK, OPS_TOPK_INDICES, OPS_GATHER_AXIS, OPS_LOGSUMEXP, OPS_SOFT_CROSS_ENTROPY,
    OPS_SOFT_CROSS_ENTROPY_WEIGHTED, session_ops_extra_int_result, sox_sequence_mask, sox_topk_indices, sox_gather,
    sox_logsumexp, sox_soft_cross_entropy,
)
from autograd.session_ops_extra import OPS_FLIP  # nn-3d-infer
from autograd.session_ops_extra import OPS_SOFT_CROSS_ENTROPY_OPTIONS
from autograd.session_ops_extra import OPS_BAG_IDS, sox_bag_ids
from autograd.ce_classes_body import slo_soft_cross_entropy
from autograd.rankn_layout import rankn_flip, rn_flip_mask  # nn-3d-infer
# session-ops-extra end
# session-ops end
# session-ops-resize begin: interpolate, pixel_shuffle / unshuffle, pad with a mode (codes 150..153)
from autograd.session_ops_resize import (
    OPS_INTERPOLATE, OPS_PIXEL_SHUFFLE, OPS_PIXEL_UNSHUFFLE, OPS_PAD_MODE, OPS_INTERPOLATE3D, session_interpolate3d,
    session_interpolate, session_pixel_shuffle, session_pad_mode,
)
from autograd.session_resample import OPS_RESAMPLE, session_resample
# session-ops-resize end
# session-ops-conv begin: conv1d, conv2d with dilation / per-axis words, conv3d, conv_transpose1d / 2d (130..134)
from autograd.session_ops_conv import session_conv_forward, session_conv_name
# session-ops-conv end
# session-ops-pool begin: Sequential's pools as Session ops, codes 140..148 (autograd/session_ops_pool.mojo)
from autograd.session_ops_pool import session_pool, pool_int_count, pool_op_name, OPS_POOL_LAST
from autograd.session_ops_pool import (
    OPS_POOL_INDICES, OPS_POOL_MAX1D, OPS_POOL_MAX2D, OPS_POOL_MAX3D, OPS_POOL_ADAPTIVE_MAX, session_pool_indices,
)
# session-ops-pool end
# nn-blocks-qkv begin: attention over explicit q, k, v (session code 122, autograd/nn_qkv.mojo)
from autograd.nn_qkv import OPS_ATTENTION_QKV, qkv_attention
# nn-blocks-qkv end
# nn-blocks-scatter begin: scatter_add and the segment reductions, session codes 113..116 (autograd/nn_scatter.mojo)
from autograd.nn_scatter import (
    OPS_SCATTER_ADD, OPS_SEGMENT_SUM, OPS_SEGMENT_MEAN, OPS_SEGMENT_MAX, nn_scatter_add, nn_segment, segment_op_name,
)
# nn-blocks-scatter end
# onnx-ops-4 begin: ScatterND (117) and non-maximum suppression (250, 251), tested after every older code
from autograd.nn_scatter import OPS_SCATTER_ND, nn_scatter_nd
from autograd.nms import OPS_NMS, OPS_NMS_COUNT, nms_select, nms_count
# onnx-ops-4 end
# nn-blocks-scan begin: the public scan over a captured cell, session code 118 (autograd/nn_scan.mojo)
from autograd.nn_scan import (
    OPS_SCAN, OPS_SCAN_CKPT, ScanCell, ScanCache, scan_decode, scan_call_key, scan_check_binding, scan_check_custom_program,
    scan_dropout_seed,
)
# nn-blocks-scan end
# activation-ckpt begin: activation checkpointing, session code 119 (autograd/nn_ckpt.mojo)
from autograd.nn_ckpt import (
    OPS_CHECKPOINT, NN_CKPT_TAG, CKPT_KIND_SEGMENT, CKPT_KIND_SCAN, CkptSeg, CkptRecord,
    CkptState, ckpt_decode, ckpt_call_key, ckpt_check_binding,
)
# activation-ckpt end
# session-ops-rest begin: norms, prelu, mish, multi-head attention, positional encoding, losses and raw SSM scans as
# Session ops, codes 160..174 (autograd/session_ops_rest.mojo)
from autograd.session_ops_rest import (
    SOR_FIRST, SOR_LAST, SOR_BATCH_NORM, SOR_GROUP_NORM, SOR_INSTANCE_NORM, SOR_PRELU, SOR_MISH, SOR_MHA,
    SOR_POS_ENC, SOR_SMOOTH_L1, SOR_NLL, SOR_KL_DIV, SOR_BCE_POS_WEIGHT, SOR_CTC, SOR_SELECTIVE_SCAN, SOR_SSD_SCAN,
    SOR_TRAPEZOID_SCAN, sor_name, sor_batch_norm, sor_group_norm, sor_instance_norm, sor_prelu, sor_mish,
    sor_multihead_attention, sor_positional_encoding, sor_smooth_l1_loss, sor_nll_loss, sor_kl_div,
    sor_bce_with_logits, sor_ctc_loss, sor_selective_scan, sor_ssd_scan, sor_trapezoid_scan,
    SOR_CE_CLASSES,
)
# session-ops-rest end

# Executor kinds of a session (the binding that opened it).
# Lane ag-pass6-host (2026-10-19, PASS6_IDEAS idea G): the packed argument
# block of one operation call (OpsSession.op_packed), int64 words written by
# the Python shell into a session-owned buffer and read here by address, so
# a call crosses no Python list: word 0 the handle count, 1 the integer
# count, 2 the float count, then OPS_PACK_HANDLES handle words, then
# OPS_PACK_INTS integer words, then OPS_PACK_FLOATS float32 values in the
# words from OPS_PACK_F_WORD on (two a word, little-endian order as numpy's
# float32 view of the same buffer).
comptime OPS_PACK_HANDLES = 4
comptime OPS_PACK_INTS = 8
comptime OPS_PACK_FLOATS = 4
comptime OPS_PACK_H_WORD = 3
comptime OPS_PACK_I_WORD = OPS_PACK_H_WORD + OPS_PACK_HANDLES
comptime OPS_PACK_F_WORD = OPS_PACK_I_WORD + OPS_PACK_INTS
comptime OPS_DEVICE = 1
comptime OPS_HOST = 2

# Operation codes of ops_op (bindings/mojolearn/ops.py mirrors them).
comptime OPS_MATMUL = 1
comptime OPS_ADD = 2
comptime OPS_SUB = 3
comptime OPS_MUL = 4
comptime OPS_DIV = 5
comptime OPS_RELU = 6
comptime OPS_SIGMOID = 7
comptime OPS_TANH = 8
comptime OPS_EXP = 9
comptime OPS_LOG = 10
comptime OPS_SQRT = 11
comptime OPS_SCALE = 12
comptime OPS_TRANSPOSE = 13
comptime OPS_RESHAPE = 14
comptime OPS_SUM = 15
comptime OPS_MEAN = 16
comptime OPS_SOFTMAX = 17
comptime OPS_LOG_SOFTMAX = 18
comptime OPS_LINEAR = 19
comptime OPS_LAYER_NORM = 20
comptime OPS_RMS_NORM = 77
comptime OPS_ROTARY = 78
comptime OPS_TRANSFORMER_LINEAR = 79
comptime OPS_TRANSFORMER_SOFTMAX = 80
comptime OPS_DROPOUT = 21
# TOMBSTONE: OPS_GATHER_ROWS = 22 deleted 2026-12-23 by lane w647 (Session.gather_rows; index_select is the one gather)
comptime OPS_PERMUTATION = 23
comptime OPS_MSE = 24
comptime OPS_MAE = 25
comptime OPS_HUBER = 26
comptime OPS_BCE_LOGITS = 27
comptime OPS_CROSS_ENTROPY = 28
comptime OPS_DETACH = 29
comptime OPS_FULL = 30           # [dims...], floats [value]; with two dims, [near, rest]: the integer near + rest
comptime OPS_COPY = 31
comptime OPS_EMBEDDING = 32
# Rank-N operations (lane ag-rankn-python; plan section 5). Integer
# arguments longer than OPS_PACK_INTS travel by the list entry (ops_op).
comptime OPS_RESHAPE_N = 33      # [mode, ...]: 0 reshape dims (one -1), 1 flatten start end, 2 squeeze axes, 3 unsqueeze axis
comptime OPS_PERMUTE = 34        # [mode, ...]: 0 permute axes, 1 swap two axes
comptime OPS_SUM_N = 35          # [keepdims (-1 default, 0, 1), axes...]; no axes: every element
comptime OPS_MEAN_N = 36
comptime OPS_MAX = 37
comptime OPS_MATMUL_N = 38       # the batched product (OPS_MATMUL routes rank-N operands here too)
comptime OPS_CONCAT = 39         # [axis]; any number of tensors
comptime OPS_NARROW = 40         # [axis, piece, mode, ...]: mode 0 sizes..., mode 1 sections, mode 2 start, length, step
comptime OPS_TAKE = 41           # [ids descriptor (7 words), axis]
comptime OPS_SOFTMAX_N = 42      # [axis]
comptime OPS_LOG_SOFTMAX_N = 43  # [axis]
comptime OPS_CONV2D = 44         # [stride, padding, groups (optional, 1)]; x, weight, optional bias
comptime OPS_MAXPOOL2D = 45      # [kernel, stride]
comptime OPS_AVGPOOL2D = 46      # [kernel, stride]
# 47 stays reserved (the rank-N plan held it for an argmax result; argmax is
# OPS_ARGMAX 72 of the import family below).
# The import family (lane ag-import-kernels, plan MODEL_IMPORT (git history) 3.3;
# 47 stays reserved). Unary maps keep x's shape; the binary kinds, where and
# the comparisons broadcast as NumPy does.
comptime OPS_ERF = 48
comptime OPS_GELU = 49           # [approximate: 0 erf, 1 tanh]
comptime OPS_SOFTPLUS = 50
comptime OPS_SILU = 51
comptime OPS_LEAKY_RELU = 52     # floats [alpha]
comptime OPS_ELU = 53            # floats [alpha]
comptime OPS_HARD_SIGMOID = 54   # floats [alpha, beta]
comptime OPS_HARD_SWISH = 55
comptime OPS_CLIP = 56           # floats [low, high]
comptime OPS_ABS = 57
comptime OPS_FLOOR = 58
comptime OPS_CEIL = 59
comptime OPS_ROUND = 60          # half to even
comptime OPS_SIN = 61
comptime OPS_COS = 62
comptime OPS_SIGN = 63
comptime OPS_RECIPROCAL = 64
comptime OPS_POW = 65            # two tensors, or one tensor and floats [exponent]
comptime OPS_MINIMUM = 66
comptime OPS_MAXIMUM = 67
comptime OPS_WHERE = 68          # tensors (condition, x, y)
comptime OPS_COMPARE = 69        # [kind: 0 eq, 1 gt, 2 lt, 3 ge, 4 le, 5 ne]
comptime OPS_LOGICAL = 70        # [kind: 0 not (one tensor), 1 and, 2 or]
comptime OPS_EXPAND = 71         # [dims...]
comptime OPS_ARGMAX = 72         # [axis, keepdims (0, 1), form: 0 int32 words, 1 float values]
comptime OPS_PAD = 73            # [before 0 .. before n-1, after 0 .. after n-1], floats [value]
# lane ag-import-lm-ops: the attention-mask ops of transformer exports
comptime OPS_ANY_ALL = 74        # [kind: 0 any, 1 all, keepdims (-1, 0, 1), axes...]; no axes: every element
comptime OPS_CUMSUM = 75         # [axis, exclusive (0, 1), reverse (0, 1)]
comptime OPS_INDEX = 76          # tensors (x, index 0, index 1, ...); [axis of index 0, axis of index 1, ...]
comptime OPS_IMP_FIRST = OPS_ERF
comptime OPS_IMP_LAST = OPS_INDEX
# lane w1176: a chain of elementwise steps as one node (315), the graph passes' own (autograd/program_optimize.mojo
# `_fuse_chains`); never logged, captured, saved or loaded
comptime OPS_CHAIN = OPC_CHAIN
# 81..84: the block step ops, autograd/block_step_ops.mojo (OPS_M1_STEP,
# OPS_M2_STEP, OPS_M3_STEP, OPS_ATTN_STEP), dispatched by their own table.

# What a session-owned buffer holds (OpsSession.buffer_kind, by address): an
# upload, carried float state, or carried int32-word state
# (`declare_state`). Block step ops write state buffers in place.
comptime OPS_BUFFER_UPLOAD = 1
comptime OPS_BUFFER_STATE = 2
comptime OPS_BUFFER_STATE_WORDS = 3

# Metric codes of ops_metric.
comptime OPS_METRIC_ACCURACY = 1
comptime OPS_METRIC_LOG_LOSS = 2
comptime OPS_METRIC_ROC_AUC = 3

# The packed optimizer options of `optimizer`.

comptime _SLOT_BITS = 24
comptime _SLOT_MASK = (1 << _SLOT_BITS) - 1
#: lane w1463: the bit a float64 tensor's handle carries above its generation (`OpsSession._slot`'s note): a handle
#: with it is no ordinary live handle to `_slot`'s one test while the generation itself has not reached the bit.
#: WHY BIT 52 (audit w1463a): every adapter carries a handle in an int64 (C, C++, Rust, Go, Julia, Lean, MATLAB, Mojo,
#: Python) or in a float64 (R; a C caller's float64 dst; the scalar words of a call), and a float64 holds every whole
#: number below 2^53. The LARGEST tagged handle is 2^52 + (2^28 - 1) 2^24 + (2^24 - 1) = 2^53 - 1: generations to
#: `_WIDE_GENS` - 1, which `_tag` holds a tagged tensor to
comptime _WIDE_TAG = 1 << 52
#: the generation at which a slot's own ordinary handle reaches `_WIDE_TAG`'s bit
comptime _WIDE_GENS = _WIDE_TAG >> _SLOT_BITS
#: lane w877: a RESULT field's dtype word at or above this carries a layout bit (column-major, device): such a field is
#: not lent to a function node as it lies (the tensor's own words are)
comptime _FN_LAYOUT_BITS = 64
#: lane w883: folded into a binding's signature for the refusal a solver's call takes when it does not meet its rule's
#: conditions (`_function_graph`): the rule's own binding of the same shapes keeps the signature itself
comptime _FN_REFUSED_SIGNATURE = 0x5DEECE66D
#: lane w1456: among the dtypes an argument is read in on the device (`_function_lend`'s `reads`, one bit a dtype code:
#: the codes are far below this one): the lending is a float64 tensor's (`_function_lend_wide`)
comptime _FN_READS_WIDE = 1 << 62


@always_inline
def _field_words(f: ResultArray, resident: Bool) -> FP:
    """The first word of a RESULT field that holds an element, as the executor's pointer: its device words where it lives
    on the session's device (`resident`), else its host bytes. The one place the session makes a pointer of a field's
    address (lane w1026: `_function_tensor`'s own line, moved here so that `_wide_field` reads a field by the same one)."""
    return FP(unsafe_from_address=f.device_word(0) if resident else Int(f.data.unsafe_ptr()))


def _function_signature(start: Int, sh: ShapeN) -> Int:
    """`start` folded with a shape's rank and extents (autograd/nn_cbw.mojo's FNV-1a step): what tells one binding of
    a function node's gradient from another (`_function_graph`). A few steps, once per differentiable function node."""
    var h = _fnv(UInt64(0xCBF29CE484222325), bitcast[DType.uint64](Int64(start)))
    h = _fnv(h, UInt64(sh.ndim))
    for d in range(sh.ndim):  # small-loop(ndim: tensor rank, at most 8)
        h = _fnv(h, UInt64(sh.d[d]))
    return Int(h & UInt64(0x3FFFFFFFFFFFFFFF))


def _activation(code: Int) raises -> Int:
    """The tape activation of a linear op's code: 0 none, 1 relu, 2 sigmoid,
    3 tanh, 4 softmax."""
    if code == 0:
        return 0
    if code == 1:
        return RELU
    if code == 2:
        return SIGMOID
    if code == 3:
        return TANH
    if code == 4:
        return SOFTMAX
    raise Error("ops: linear activation must be 0 (none), 1 (relu), 2 (sigmoid), 3 (tanh) or 4 (softmax)")


def _need(what: String, have: Int, inputs: Int, ints: Int, have_ints: Int, floats: Int, have_floats: Int) raises:
    if have != inputs or have_ints < ints or have_floats < floats:
        raise Error("ops: " + what + " takes " + String(inputs) + " tensors, " + String(ints)
                    + " integers and " + String(floats) + " floats")


def _normalized_shape_check(what: String, last: Int, normalized: Int) raises:
    """lane w642 (PyTorch alignment N4): torch's normalized_shape of Session.layer_norm / rms_norm, one compare with
    the input's last axis (the only normalized axis the bodies serve)."""
    if normalized != last:
        raise Error("ValueError: " + what + ": normalized_shape (" + String(normalized) + ",) must be the length of "
                    + "input's last axis, " + String(last) + "; normalizing over more than the last axis is not "
                    + "supported (reshape so the normalized axes are one)")


def _integer_word(fs: List[Float32]) raises -> Float32:
    """An integer tensor's fill as the word such a tensor holds: the int32 fs[0] + fs[1] (autograd/tensor_ops.mojo
    `tns_integer_fill`: the nearest float32 and what it leaves; fs[0] alone when that is all). A value no int32 holds
    is refused, as torch refuses it."""
    var rest = fs[1] if len(fs) > 1 else Float32(0)
    var whole = Int(1) << 40
    if abs(fs[0]) <= Float32(2147483648.0) and abs(rest) <= Float32(2147483648.0):  # (a NaN fails both)
        whole = Int(fs[0]) + Int(rest)
    if whole < -(1 << 31) or whole >= (1 << 31):
        raise Error("RuntimeError: value cannot be converted to type int without overflow")
    return bitcast[DType.float32](Int32(whole))


def _seed(lo: Int, hi: Int) raises -> UInt64:
    if lo < 0 or hi < 0 or lo > 0xFFFFFFFF or hi > 0xFFFFFFFF:
        raise Error("ops: the seed words must be 32-bit non-negative values")
    return (UInt64(hi) << 32) | UInt64(lo)


@fieldwise_init
struct _OpsOptimizer(ImplicitlyCopyable, Movable):
    """One optimizer of a session: its OP_OPT configuration (packed as
    Sequential.compile packs it), its learning-rate schedule
    (autograd/model.mojo SCHED_*) and the schedule's epoch. `pg`: -1 for an
    ordinary optimizer, else the index of its parameter-group table
    (`OpsSession.pg_tables`, autograd/nn_pg.mojo; lane nn-blocks-pg)."""
    var cfg: OptimizerConfig
    var sched: Int
    var sched_step: Int
    var gamma: Float32
    var epoch: Int
    var pg: Int


@fieldwise_init
struct _OpsOptState(ImplicitlyCopyable, Movable):
    """The state of one (optimizer, parameter) pair: the executor buffers
    of an autograd/optim.mojo OptimizerState (owned by the session), the
    parameter's step count and the running host scalars."""
    var opt: Int
    var param: Int
    var s1: FP
    var s2: FP
    var s3: FP
    var parts: FP
    var cell: FP
    var n: Int
    var block: Int
    var nparts: Int
    var t: Int
    var pw1: Float32
    var pw2: Float32
    var mu_prod: Float32


@fieldwise_init
struct _StepMark(Copyable, Movable):
    """Lane w1059: one write of parameters in place that the recorded graph was not told of yet (`OpsSession.step`):
    the graph's length when it ran, and the slots of the parameters it wrote."""
    var length: Int
    var slots: List[Int]


struct OpsSession[E: Exec & Movable & Deinitable](Movable):
    """One executor, one tape and the live tensors of a composition."""
    var ex: Self.E
    var tape: Tape
    var tensors: List[Tensor]
    var live: List[Bool]
    var generation: List[Int]
    var rows: List[Int]
    var cols: List[Int]
    #: the full shape of each tensor (rows, cols above are its matrix view)
    var shapes: List[ShapeN]
    #: address of a session-owned buffer (an uploaded tensor), 0 otherwise
    var owned: List[Int]
    var wants_grad: List[Bool]
    #: a permutation output: the row count its indices address (else 0)
    var index_rows: List[Int]
    #: an upload_ids tensor: its storage holds int32 words (embedding and
    #: take ids), so a program naming it as an input casts to int32 words
    var int_words: List[Bool]
    #: lane w1456 (~/mojolearn-evidence/w1456/design.md section 1): A FLOAT64 TENSOR'S MARK. A slot whose tensor holds
    #: float64 numbers as wide values (autograd/wide.mojo: two float32 words a number, the last axis twice as long).
    #: `wide_casts`: the two casts' bound custom operations, by cast and rank (`_wide_cast`).
    #: lane w1463 (audit w1457a's finding: A FLOAT32 SESSION PAYS NOTHING FOR THE FLOAT64 WIDTH; the note at `_slot`):
    #: the mark is A STAMP, the slot's generation when it was marked (`wide_gens`, -1: never; as long as the highest
    #: slot ever marked, EMPTY in a session that never held a float64 tensor: `_add` appends nothing to it). A freed
    #: slot's generation moves on, so its mark ends with the tensor and `_retire` does nothing for it. `tag_gens`: the
    #: same stamp for every tensor whose HANDLE carries `_WIDE_TAG`: the float64 tensors, and the float32 or integer
    #: answers of a float64 call (which `_op_run_wide` must see to answer that call's further outputs in float64).
    #: `wide_live`: how many marks were ever made in this session (never counted down): the readers that are not a
    #: session operation's (a reset, a backward, a capture, an optimizer's step: once per public call) test it first.
    var wide_gens: List[Int]
    var tag_gens: List[Int]
    var wide_live: Int
    var wide_casts: List[Int]
    var free_slots: List[Int]
    #: owned buffers of freed handles, returned at the next reset or close
    var retired: List[Int]
    #: the session's optimizers (id = index + 1) and their per-parameter state
    var opts: List[_OpsOptimizer]
    var opt_states: List[_OpsOptState]
    #: native (optimizer, generation-bearing handle) -> retained state index
    var opt_state_indices: List[Dict[Int, Int]]
    #: lane ag-program (autograd/program.mojo): the operation calls of an
    #: inference session since its last reset, the captured programs (id =
    #: index + 1) and the scratch tape their replays run on (its storage
    #: reused run after run, returned at close)
    var oplog: OpsLog
    var programs: List[OpsProgram]
    #: Immutable program metadata is prepared lazily, then owned until free/close.
    #: A one-slot owner transfers the plan into replay and receives it on exit.
    var program_replays: List[List[PreparedInferenceReplay]]
    var prog_tape: Tape
    var program_trace: ProgramTrace
    #: Reusable operand capacity for synchronous native operation dispatch.
    var op_tensors: List[Tensor]
    #: audit w1251a: the capacity of a chain node's steps (`_chain`, the steps' way): one step's handles, integers and
    #: floats, moved into the call and back as `op_tensors` is, so a chain that runs its recorded steps (every chain of
    #: a build without the chain's kernels) allocates nothing a step or a run. Scratch: no word of it outlives a call.
    var chain_hs: List[Int]
    var chain_ints: List[Int]
    var chain_fs: List[Float32]
    #: `op_tensors` of a nested call (`_op_run[True]`: a chain's step, a scan cell's node, a custom operation's node)
    var nested_tensors: List[Tensor]
    #: lane x1: OPS_BUFFER_* of every live session-owned buffer, by address
    #: (a replay's parameter leaves name the same storage, so state is a
    #: property of the buffer, not of a handle)
    var buffer_kind: Dict[Int, Int]
    #: lane x1: the resident block structs of this session's step ops
    var steps: BlockStepScratch
    #: lane x45c: append-only state, by address: a full-causal KV cache
    #: (window 0) -> the address of the position word that addresses it.
    #: A write past the committed position lands in slots no committed
    #: position reads, so a bounded loop shadows only the position word
    #: (autograd/program_control.mojo), never the cache itself.
    var append_state: Dict[Int, Int]
    # nn-blocks-cbw begin: the bound custom operations and the custom nodes
    # of the recorded graph (autograd/nn_cbw.mojo)
    var cbw: CbwState
    #: The decoded scan cells by fingerprint (autograd/nn_scan.mojo ScanCache): each distinct scan node is parsed
    #: once per session, not once per call (lane fable-followups, 2026-11-25). Cleared at close.
    var scans: ScanCache
    #: The scratch tape of the custom backward rules (`_cbw_apply`), the session's own: its storage is reused by
    #: every rule call and returned at close. fable-review-neural (2026-11-25 review): the rule used to borrow
    #: `prog_tape`. Inside Program.fit that field holds the empty tape the fit made while it keeps the session's
    #: tapes swapped (autograd/program_runtime.mojo), so the rule allocated executor storage on a tape the fit
    #: dropped at its end, and a tape cannot free executor storage when dropped: every fit of a program with a
    #: custom operation kept one scratch tape's buffers until the session closed.
    var cbw_tape: Tape
    # nn-blocks-cbw end
    #: lane w1418: the decoded pulls of programs by the key of their words (autograd/program_pull.mojo): each distinct
    #: OPS_PROGRAM_PULL node is decoded once a session. Cleared at close.
    var pulls: PullState
    # activation-ckpt begin (autograd/nn_ckpt.mojo)
    #: the decoded checkpoint segments and the checkpointed nodes of the recorded graph
    var ckpt: CkptState
    #: the scratch tape every checkpoint's forward and recompute run on (reset per segment): its storage, one
    #: segment's values and gradients at the most, is reused by every call and returned at close
    var ckpt_tape: Tape
    #: the boundary-state gradients of a checkpointed scan's backward (two rows, reserved per backward call on
    #: this tape and reused), returned at close
    var ckpt_gtape: Tape
    # activation-ckpt end
    #: lane nn-blocks-pg: the parameter-group tables of the grouped
    #: optimizers (autograd/nn_pg.mojo), indexed by `_OpsOptimizer.pg`
    var pg_tables: List[ParamGroupTable]
    #: lane session-ops: True once a Sequential layer op (OPS_LAYER_FIRST..OPS_LAYER_LAST) recorded a node since
    #: the last reset; each backward entry tests it once per call and then differentiates with
    #: LayerRules[its usual rules] (autograd/session_layer_rules.mojo). A session that never uses one keeps
    #: exactly its old rules.
    var layer_nodes: Bool
    #: lane devices-gaps-b: the edge indices (session uploads) the edge operations checked and laid out, kept so a
    #: training loop over a fixed graph pays the check and the runs once (autograd/gnn_rules.mojo GnnIndexCache)
    var gnn_cache: GnnIndexCache
    #: THE DEFERRED CODE CHECK (2026-12-16): the address of one executor word (0 until a class loss first needs it)
    #: that the class-loss kernels set to 1 when they meet a code that is neither a class nor ignore_index (row_ops
    #: ce_code_flag, session_ops_extra_ops op_sox_one_hot_ignore: from the refused row only, never a read out of
    #: range), and the calls since the last check (the codes' handle, the classes, ignore_index, float codes, the
    #: operation's name). The word is read with the session's next read-back (download, scalar, gradient_into,
    #: download_block), after the wait that read already makes, so a training step pays no launch and no wait for
    #: it; only when it is set are the listed calls searched (the failure path) to name the code and its position.
    var code_flag: Int
    var code_pend_h: List[Int]
    var code_pend_k: List[Int]
    var code_pend_ignore: List[Int]
    var code_pend_float: List[Bool]
    var code_pend_name: List[String]
    #: THE SESSION'S DRAWS (lane w714, 2026-12-22): how many random operations (dropout, randn_like, randperm, ...) were
    #: called with no seed and no counter. The next one's seed is 2**62 + `draws` (core/seed_none.mojo
    #: SESSION_DRAW_SEED_HIGH; autograd/session_op_admit.mojo `SessionArgs.draw_words`), so successive calls draw
    #: afresh, two Sessions used the same way draw the same, and nothing another object draws moves it. Kept across
    #: reset: a training loop resets the graph every step and must not repeat its masks; a new Session starts at 0.
    #: Written by save_state and set by load_state (autograd/model_checkpoint.mojo), so a resumed loop goes on with the
    #: draws the interrupted one would have made.
    var draws: Int
    #: lane w877: the session's function nodes (autograd/function_node.mojo): their plans, the records of the live
    #: graphs and the RESULT field kept beside each output tensor. Read and written by function nodes only
    #: (`_function_node`, `_function_output`, `function_value`); released by the public Session.reset and at close.
    var fnn: FnNodes
    #: lane w995: the tables an embedding(sparse=True) of the recorded graph read (their handles; one test a step when
    #: there is none). Their gradient is the dense one, word for word, so SGD and Adagrad, the optimizers PyTorch
    #: gives a sparse gradient to, make the update PyTorch's sparse form makes; the others refuse as PyTorch's do.
    var sparse_tables: List[Int]
    #: lane w1059: AN OPTIMIZER'S STEP IS AN IN-PLACE WRITE OF ITS PARAMETERS (torch.optim's), so a second backward from
    #: a graph that saved their values is refused, and a view of one reads the new words. The step keeps one mark here
    #: (`_StepMark`) and walks nothing; the marks are told to the tape, all in one walk, by the next use of the same
    #: graph (`_settle_steps`). A loop that resets the graph after its step drops them unread.
    var step_marks: List[_StepMark]

    def __init__(out self, var ex: Self.E, record: Bool):
        self.sparse_tables = List[Int]()
        self.step_marks = List[_StepMark]()
        self.ex = ex^
        self.tape = Tape()
        if not record:
            self.tape.no_grad()
        self.tensors = List[Tensor]()
        self.live = List[Bool]()
        self.generation = List[Int]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.shapes = List[ShapeN]()
        self.owned = List[Int]()
        self.wants_grad = List[Bool]()
        self.index_rows = List[Int]()
        self.int_words = List[Bool]()
        self.wide_gens = List[Int]()
        self.tag_gens = List[Int]()
        self.wide_live = 0
        self.wide_casts = List[Int]()
        self.free_slots = List[Int]()
        self.retired = List[Int]()
        self.opts = List[_OpsOptimizer]()
        self.opt_states = List[_OpsOptState]()
        self.opt_state_indices = List[Dict[Int, Int]]()
        self.oplog = OpsLog()
        self.programs = List[OpsProgram]()
        self.program_replays = List[List[PreparedInferenceReplay]]()
        self.prog_tape = Tape()
        self.prog_tape.no_grad()
        self.program_trace = ProgramTrace()
        self.op_tensors = List[Tensor]()
        self.chain_hs = List[Int]()
        self.chain_ints = List[Int]()
        self.chain_fs = List[Float32]()
        self.nested_tensors = List[Tensor]()
        self.buffer_kind = Dict[Int, Int]()
        self.steps = BlockStepScratch()
        self.append_state = Dict[Int, Int]()
        self.cbw = CbwState()  # nn-blocks-cbw
        self.scans = ScanCache()  # nn-blocks-scan
        self.cbw_tape = Tape()
        self.cbw_tape.no_grad()
        self.pulls = PullState()  # lane w1418
        self.ckpt = CkptState()  # activation-ckpt
        self.ckpt_tape = Tape()
        self.ckpt_gtape = Tape()
        self.ckpt_gtape.no_grad()
        self.pg_tables = List[ParamGroupTable]()
        self.layer_nodes = False  # session-ops
        self.gnn_cache = GnnIndexCache()  # devices-gaps-b
        self.code_flag = 0
        self.code_pend_h = List[Int]()
        self.code_pend_k = List[Int]()
        self.code_pend_ignore = List[Int]()
        self.code_pend_float = List[Bool]()
        self.code_pend_name = List[String]()
        self.draws = 0
        self.fnn = FnNodes()  # lane w877 (empty: no allocation until a function node runs)

    # ------------------------------------------------------------ the deferred code check
    def _code_flag_word(mut self) raises -> Int:
        """The session's code flag word (made and zeroed once a session: one upload)."""
        if self.code_flag == 0:
            var w = self.ex.alloc(1)
            var zero = List[Float32](length=1, fill=Float32(0))
            self.ex.upload(w, FP(unsafe_from_address=Int(zero.unsafe_ptr())), 1)
            _ = len(zero)  # keep-alive past the upload
            self.code_flag = Int(w)
        return self.code_flag

    def _code_pending(mut self, h: Int, classes: Int, ignore: Int, float_codes: Bool, name: String) raises:
        """List one class-loss call whose codes the kernels checked into the flag word. A long run of calls with
        no read-back between them is checked every 1024 calls (one read-back a thousand steps)."""
        self.code_pend_h.append(h)
        self.code_pend_k.append(classes)
        self.code_pend_ignore.append(ignore)
        self.code_pend_float.append(float_codes)
        self.code_pend_name.append(name)
        if len(self.code_pend_h) >= 1024:
            self._code_check()

    def _code_check(mut self) raises:
        """Read the code flag (after the caller's own read-back: the queue has drained) when calls are listed; if
        set, zero it and search the listed calls' codes in order (the failure path), refusing the first code that
        is neither a class nor ignore_index by its value and position."""
        if len(self.code_pend_h) == 0:
            return
        var word = List[Float32](length=1, fill=Float32(0))
        var flag = FP(unsafe_from_address=self.code_flag)
        self.ex.download(FP(unsafe_from_address=Int(word.unsafe_ptr())), flag, 1)
        var hit = word[0] != Float32(0)
        var hs = self.code_pend_h.copy()
        var ks = self.code_pend_k.copy()
        var igs = self.code_pend_ignore.copy()
        var fls = self.code_pend_float.copy()
        var names = self.code_pend_name.copy()
        self.code_pend_h.clear()
        self.code_pend_k.clear()
        self.code_pend_ignore.clear()
        self.code_pend_float.clear()
        self.code_pend_name.clear()
        if not hit:
            return
        word[0] = Float32(0)
        self.ex.upload(flag, FP(unsafe_from_address=Int(word.unsafe_ptr())), 1)
        _ = len(word)  # keep-alive past the upload
        for i in range(len(hs)):  # driver-loop: over the listed calls (the failure path only)
            var slot = -1
            try:
                slot = self._slot(hs[i])
            except released:
                _ = released
                continue  # its codes were released before the check
            var n = self.rows[slot] * self.cols[slot]
            var words = self.tape.value_of(self.ex, self.tensors[slot])
            var ids = words
            if fls[i]:
                ids = slo_codes_ids(self.tape, self.ex, words, n)
            _ = slo_admit_ids(self.tape, self.ex, ids, n, ks[i], igs[i], words, fls[i], names[i],
                              "target class code")
        raise Error("ValueError: ops: a class loss met a code that is neither a class nor ignore_index in a call "
                    + "since the last read-back, whose codes this session no longer holds")

    # ------------------------------------------------------------ handles
    # lane w1463 (audit w1457a, 2027-01-02): A FLOAT32 SESSION PAYS NOTHING FOR THE FLOAT64 WIDTH. Lane w1456 asked a
    # count (`wide_live > 0`) once a session operation, a freed tensor, a lent input, an output and a custom node's
    # gradient. The width is now in the HANDLE: a float64 tensor's handle (and that of a float64 call's other answers)
    # carries `_WIDE_TAG` above its generation, so it FAILS the one test every handle already takes (`_slot`'s), and
    # everything the float64 width needs stands on that test's failing side:
    #   `_slot`          answers the slot of an ordinary handle by the statements it had; on the failing side a tagged
    #                    handle's slot (`_slot_tagged`), else the refusal it raised. So every reader that takes any
    #                    tensor (a read-back, a shape, a free, a rule's bookkeeping) is unchanged.
    #   `_plain`         the same test, answered: the readers that must NOT take a float64 tensor's words for float32
    #                    numbers ask it where they resolved the handle before, and go to the float64 side when it fails
    #                    (`_op_run`, `_scan_call` -> `_op_run_wide`; `_recorded_node` -> the function nodes' float64
    #                    instances).
    #   the mark         a stamp of the slot's generation (`wide_gens`): nothing is undone when a tensor is freed.
    # A float32 session therefore runs, per operation, per freed tensor, per lent input, per output and per gradient of
    # a custom node, the statements it ran before lane w1456 (~/mojolearn-evidence/w1463/care.tsv lists each site).
    def _slot(self, h: Int) raises -> Int:
        var slot = (h & _SLOT_MASK) - 1
        var gen = h >> _SLOT_BITS
        if h <= 0 or slot < 0 or slot >= len(self.live) or not self.live[slot] or self.generation[slot] != gen:
            return self._slot_tagged(h)
        return slot

    def _slot_tagged(self, h: Int) raises -> Int:
        """`_slot`'s failing side: the slot of a live tensor whose handle carries `_WIDE_TAG`, else the refusal `_slot`
        raised. Reached by a handle that is not an ordinary live one."""
        var plain = h ^ _WIDE_TAG
        var slot = (plain & _SLOT_MASK) - 1
        if (h < _WIDE_TAG or slot < 0 or slot >= len(self.live) or not self.live[slot]
                or self.generation[slot] != (plain >> _SLOT_BITS)):
            raise Error("ValueError: ops: handle " + String(h) + " is not a live tensor of this session")
        return slot

    @always_inline
    def _plain(self, h: Int) -> Bool:
        """Whether h is the ORDINARY handle of a live tensor: `_slot`'s own test and nothing more. False for a handle
        that carries `_WIDE_TAG` (a float64 tensor, an answer of a float64 call) and for one that is no tensor. A
        caller that resolved h with `_slot` or `tensor` asks this in its place and reads the slot by
        `(h & _SLOT_MASK) - 1`: the same compares, once."""
        var slot = (h & _SLOT_MASK) - 1
        return not (h <= 0 or slot < 0 or slot >= len(self.live) or not self.live[slot]
                    or self.generation[slot] != (h >> _SLOT_BITS))

    def _add(mut self, t: Tensor, owned: Int, wants_grad: Bool, index_rows: Int) raises -> Int:
        var r = self.tape.rows(t)
        var c = self.tape.cols(t)
        var sh = self.tape.shape_of(t)
        var slot: Int
        if len(self.free_slots) > 0:
            slot = self.free_slots.pop()
            self.tensors[slot] = t
            self.live[slot] = True
            self.rows[slot] = r
            self.cols[slot] = c
            self.shapes[slot] = sh
            self.owned[slot] = owned
            self.wants_grad[slot] = wants_grad
            self.index_rows[slot] = index_rows
            self.int_words[slot] = False
        else:
            slot = len(self.live)
            if slot >= _SLOT_MASK:
                raise Error("ops: too many live tensors in one session")
            self.tensors.append(t)
            self.live.append(True)
            self.generation.append(0)
            self.rows.append(r)
            self.cols.append(c)
            self.shapes.append(sh)
            self.owned.append(owned)
            self.wants_grad.append(wants_grad)
            self.index_rows.append(index_rows)
            self.int_words.append(False)
        if owned != 0:
            self.buffer_kind[owned] = OPS_BUFFER_UPLOAD
        return (self.generation[slot] << _SLOT_BITS) | (slot + 1)

    def _retire(mut self, slot: Int):
        if self.owned[slot] != 0:
            # a freed parameter's optimizer state goes with it (its buffers
            # are returned with the freed uploads, after the queued updates)
            self._drop_states((self.generation[slot] << _SLOT_BITS) | (slot + 1))
        self.live[slot] = False
        self.generation[slot] += 1
        # (lane w1463: a float64 tensor's mark is a stamp of the generation that just moved on: nothing to undo here,
        # and the test lane w1456 made once a freed tensor is gone)
        if self.owned[slot] != 0:
            if self.owned[slot] in self.buffer_kind:
                try:
                    _ = self.buffer_kind.pop(self.owned[slot])
                except:
                    pass
            if self.owned[slot] in self.append_state:
                try:
                    _ = self.append_state.pop(self.owned[slot])
                except:
                    pass
            self.steps_forget(self.owned[slot])
            if self.int_words[slot]:
                self._gnn_forget(self.owned[slot])  # devices-gaps-b: its kept edge indices
            self.retired.append(self.owned[slot])
            self.owned[slot] = 0
        self.free_slots.append(slot)

    # lane w1456 begin: A FLOAT64 TENSOR'S MARK (~/mojolearn-evidence/w1456/design.md section 1; the field's note). Reached
    # only behind a test of `wide_live`, or by a maker of a wide value.
    @always_inline
    def _is_wide(self, slot: Int) -> Bool:
        """Whether slot's tensor holds float64 numbers as wide values. The caller has tested `wide_live > 0`, or asks
        on a path that is not a session operation's (a read-back, a refusal)."""
        # (lane w1463: the mark is the slot's generation when it was marked; a freed slot's has moved on)
        return slot < len(self.wide_gens) and self.wide_gens[slot] == self.generation[slot]

    def holds_wide(self, h: Int) raises -> Bool:
        """Whether tensor h holds float64 numbers (Session.tensor with dtype='float64', Session.to(x, 'float64'), a float64
        call's float64 answer) rather than float32 words or ids."""
        return self._is_wide(self._slot(h))

    def array_shape(self, h: Int) raises -> ShapeN:
        """The shape of the array tensor h holds: the tensor's own (`shape_nd`), and for a tensor of float64 numbers its
        array's (the last axis is half the tensor's: two words a number). What Session.shape answers."""
        if self._plain(h):  # (lane w1463: `_slot`'s own test; an ordinary tensor's shape as it was read)
            return self.shapes[(h & _SLOT_MASK) - 1]
        var slot = self._slot(h)
        if self._is_wide(slot):
            return wide_numbers(self.shapes[slot])
        return self.shapes[slot]

    def _tagged(self, slot: Int) -> Bool:
        """Whether slot's tensor is known to its holders by a handle that carries `_WIDE_TAG` (`_tag`)."""
        return slot < len(self.tag_gens) and self.tag_gens[slot] == self.generation[slot]

    def _handle_of(self, slot: Int) -> Int:
        """The handle of live slot `slot` as its holders know it: with `_WIDE_TAG` where it was given one. For the few
        places that make a handle from a slot on a float64 path."""
        var h = (self.generation[slot] << _SLOT_BITS) | (slot + 1)
        if self._tagged(slot):
            return h | _WIDE_TAG
        return h

    def _tag(mut self, h: Int) raises -> Int:
        """The handle under which tensor h is known from here on: h with `_WIDE_TAG` (lane w1463; `_slot`'s note), so
        that no reader takes it for an ordinary tensor by `_plain`. Given to every float64 tensor (`_mark_wide`) and
        to the other answers of a float64 call. `h` itself must not have been handed to anything that keeps it. Once
        per such tensor made.
        REFUSED IN WORDS (audit w1463a): a slot reused 2^28 times, whose ordinary handle holds the tag's bit already: the
        float64 tensor would pass `_plain` and its halves be read as float32 numbers without a word. One Int compare a
        tagged tensor; an ordinary tensor pays nothing. (The tensor keeps the slot, so a call made again takes another
        one.)"""
        var slot = self._slot(h)
        if self.generation[slot] >= _WIDE_GENS:
            raise Error("RuntimeError: ops: this session has made and freed too many tensors in one place for a float64 "
                        + "tensor to stand there (2^28 of them); make the call again, or open a new Session")
        while len(self.tag_gens) <= slot:  # small-loop(the slots up to the first such tensor's: once a session)
            self.tag_gens.append(-1)
        self.tag_gens[slot] = self.generation[slot]
        return ((self.generation[slot] << _SLOT_BITS) | (slot + 1)) | _WIDE_TAG

    def _mark_wide(mut self, h: Int) raises -> Int:
        """Tensor h holds wide values from here: its slot's mark, and the tape's where the tensor is a node of the
        recorded graph that takes a gradient (`Tape.mark_wide`: its contributions are then added as float64 numbers).
        ANSWERS THE TENSOR'S HANDLE FROM HERE ON (lane w1463: `_tag`): the caller hands that one on, never `h`.
        Once per wide tensor made."""
        var slot = self._slot(h)
        while len(self.wide_gens) <= slot:  # small-loop(the slots up to the first float64 tensor's: once a session)
            self.wide_gens.append(-1)
        if self.wide_gens[slot] != self.generation[slot]:
            self.wide_gens[slot] = self.generation[slot]
            self.wide_live += 1
        var t = self.tensors[slot]
        if self.tape.is_recording() and self.tape.requires_grad(t):
            self.tape.mark_wide(t)
        return self._tag(h)

    def _refuse_wide(self, h: Int, what: StaticString) raises:
        """Refuse tensor h, in words, where `what` would read a float64 tensor's halves as float32 numbers. The caller
        has tested `wide_live > 0`."""
        if self._is_wide(self._slot(h)):
            raise Error(String("TypeError: ops: ") + String(what) + " takes float32 tensors; this one holds float64 "
                        + "numbers: cast it (Session.to(x, 'float32')) or give it to a function that takes float64")

    def _wide_admit(self, code: Int, hs: List[Int]) raises -> Bool:
        """THE REFUSAL of a float64 tensor given to a session operation that computes in float32 (design.md section 1):
        an operand that is marked is taken by the wide operation, by a function node (which lends it as the float64
        array it is) and a function's further output, and by a copy (which moves words); every other operation is
        refused in words that say what to do. True: an operand holds float64 numbers (and the operation takes it).
        Reached only from `_op_run_wide` (lane w1463: an operation one of whose handles is no ordinary one): the
        operands' marks, a compare an operand."""
        for i in range(len(hs)):  # small-loop(an operation's operands)
            if self._is_wide(self._slot(hs[i])):
                if code == OPS_WIDE or code == OPS_FUNCTION or code == OPS_FUNCTION_OUTPUT or code == OPS_COPY:
                    return True
                raise Error("TypeError: ops: operation " + String(code) + " takes float32 tensors; operand "
                            + String(i) + " holds float64 numbers: cast it (Session.to(x, 'float32')) or give it to a function "
                            + "that takes float64")
        return False

    def _wide_first_order(self, what: StaticString) raises:
        """Refuse, in words, a second derivative (a recorded backward, a product J v by the double pull, a pull of a
        program) through a graph that holds a float64 tensor that takes a gradient: the recorded rules' operations
        are float32 ones. One Int compare a call of those for a session without a float64 tensor."""
        if self.wide_live > 0 and self.tape.wide_count() > 0:
            raise Error(String("TypeError: ops: ") + String(what) + " is not served through a float64 tensor: the "
                        + "first derivative is (Session.backward, Session.vjp); for a second one cast the float64 "
                        + "tensors to float32 (Session.to(x, 'float32')), or take differences of the gradient")

    def _wide_copy(mut self, x: Tensor, shape: ShapeN) raises -> Int:
        """A copy of the float64 tensor x, of `shape` (the tensor's own), as a float64 tensor: its words moved as they
        are (OPS_COPY's launch: sequence/ops.mojo `op_copy` loads and stores a word, no arithmetic), recorded as the copy
        of any tensor is where x requires a gradient (a reshape to x's own shape over storage of its own, whose backward
        is the upstream itself), and marked. It reaches no operation runner (AGENTS.md part 6)."""
        var dst = self.tape.reserve(self.ex, shape.count())
        var ca = Args()
        ca.p0 = self.tape.value_of(self.ex, x)
        ca.p1 = dst
        self.ex.launch[OP_COPY](ca, shape.count())
        var t: Tensor
        if self.tape.is_recording() and self.tape.requires_grad(x):
            t = self.tape._record_nd(self.ex, dst, shape, RESHAPE, [x], Args())
        else:
            t = self.tape.variable_nd(self.ex, dst, shape, False)
        var h = self._add(t, 0, False, 0)
        return self._mark_wide(h)

    def _wide_remark(mut self) raises:
        """After a reset: every uploaded float64 tensor that requires a gradient is a fresh leaf of the next graph,
        which is told that it is wide. Reached only in a session that holds a float64 tensor."""
        if not self.tape.is_recording():
            return
        for slot in range(len(self.wide_gens)):  # driver-loop: over session handles, once a reset of such a session
            if self.live[slot] and self._is_wide(slot) and self.wants_grad[slot]:
                self.tape.mark_wide(self.tensors[slot])

    def upload_wide(mut self, src: CastIn, shape: ShapeN, requires_grad: Bool) raises -> Int:
        """Session.tensor(x, dtype='float64'): a new tensor holding the caller's array as FLOAT64 numbers, `shape` the
        array's own. A C-ordered float64 array's bytes are the tensor's words as they lie (one upload, no cast, no
        rounding); an array of another float or small integer dtype whose every value float32 holds (float32,
        float16, int8, uint8) is uploaded as `upload_nd` uploads it and widened, which is exact. Refused in words: a
        float64 array that is not C-ordered and contiguous, and the integer dtypes float32 does not hold. Once per
        tensor made."""
        src.check("ops: tensor")
        var n = shape.count()
        if n < 1 or src.rows * src.cols != n:
            raise Error("ops: tensor: the shape does not match the array")
        if requires_grad and not self.tape.is_recording():
            raise Error("ops: requires_grad needs a recording session (Session(record=True))")
        if src.kind == CAST_KIND_FLOAT and src.itemsize == 8:
            # (byte strides: core/cast_in.mojo; an axis of one element has no stride to test)
            if ((src.cols > 1 and src.s1 != 8) or (src.rows > 1 and src.s0 != 8 * src.cols) or src.steps > 0
                    or src.there):
                raise Error("ValueError: ops: tensor: a float64 array given with dtype='float64' must be C-ordered and "
                            + "contiguous (numpy.ascontiguousarray)")
            var buf = self.ex.alloc(2 * n)
            self.ex.upload(buf, FP(unsafe_from_address=src.addr), 2 * n)
            var t = self.tape.variable_nd(self.ex, buf, wide_shape(shape), requires_grad)
            var h = self._add(t, Int(buf), requires_grad, 0)
            return self._mark_wide(h)
        if not ((src.kind == CAST_KIND_FLOAT and src.itemsize <= 4) or src.itemsize == 1):
            raise Error("TypeError: ops: tensor: dtype='float64' takes a float64, float32 or float16 array, or int8 / "
                        + "uint8 values; give the integers as a float64 array (numpy.asarray(x, dtype=numpy.float64))")
        # float32 words first (tape storage of this call), then the float64 of each, exact, into the tensor's own buffer
        var narrow = self.tape.reserve(self.ex, n)
        upload_cast(self.ex, narrow, src)
        var wide_buf = self.ex.alloc(2 * n)
        var a = Args()
        a.p0 = narrow
        a.p5 = wide_buf
        self.ex.launch[OP_WIDE_WIDEN](a, n)
        var made = self.tape.variable_nd(self.ex, wide_buf, wide_shape(shape), requires_grad)
        var h = self._add(made, Int(wide_buf), requires_grad, 0)
        return self._mark_wide(h)

    def wide_cast(mut self, h: Int, to_wide: Bool) raises -> Int:
        """Session.to(x, 'float64') (`to_wide`) and Session.to(x, 'float32'): tensor h's values as float64 numbers (exact),
        or as the float32 nearest to its float64 numbers (the one rounding), a new tensor (design.md section 2). ONE CUSTOM OPERATION
        each, whose forward program is the wide operation's widening (narrowing) and whose backward program is its
        narrowing (widening) of the incoming gradient: so a gradient that leaves a float64 part of a graph is rounded
        once, there, and one that enters it is widened exactly. Bound once a session, cast and rank (`wide_casts`). A
        tensor that is already of the asked width is copied (the gradient passes unchanged). Ids are refused."""
        var slot = self._slot(h)
        if self.int_words[slot]:
            raise Error("TypeError: ops: to(dtype) takes a tensor of float32 or float64 numbers, not ids")
        var operands: List[Int] = [h]
        if self._is_wide(slot) == to_wide:
            return self.op(OPS_COPY, operands, List[Int](), List[Float32]())
        self._settle_steps()
        var key = 2 * self.shapes[slot].ndim + (1 if to_wide else 0)
        while len(self.wide_casts) <= key:  # small-loop(two a rank: once a session)
            self.wide_casts.append(-1)
        var bound = self.wide_casts[key]
        if bound < 0:
            bound = self._wide_cast_bind(self.shapes[slot].copy(), to_wide)
            self.wide_casts[key] = bound
        var xs: List[Tensor] = [self.tensors[slot]]
        return self._cbw_forward_bound(bound, operands, xs)

    def _wide_cast_bind(mut self, shape: ShapeN, to_wide: Bool) raises -> Int:
        """The custom operation of one cast for tensors of `shape`'s rank (a custom operation checks its inputs' rank
        alone at a call; the shapes its programs state are this first tensor's, the same on both sides). Once a
        session, cast and rank."""
        var first: List[Int] = [WIDE_WIDEN if to_wide else WIDE_NARROW]
        var back: List[Int] = [WIDE_NARROW if to_wide else WIDE_WIDEN]
        var operand: List[Int] = [0]
        var forward = OpsProgram()
        rule_input(forward, shape, False)
        var cast = rule_node(forward, OPS_WIDE, operand, first, List[Float32]())
        rule_output(forward, cast, shape)
        var backward = OpsProgram()
        rule_input(backward, shape, False)
        var pulled = rule_node(backward, OPS_WIDE, operand, back, List[Float32]())
        rule_output(backward, pulled, shape)
        var op = cbw_bind(forward^, backward^, List[Int](), 1)
        return self.cbw.add(op^)
    # lane w1456 end

    def tensor(self, h: Int) raises -> Tensor:
        return self.tensors[self._slot(h)]

    def shape(self, h: Int) raises -> Tuple[Int, Int]:
        var slot = self._slot(h)
        return (self.rows[slot], self.cols[slot])

    def shape_nd(self, h: Int) raises -> ShapeN:
        """The full shape of tensor h."""
        return self.shapes[self._slot(h)]

    def recording(self) -> Bool:
        return self.tape.is_recording()

    # ------------------------------------------------------------ data in and out
    def upload(mut self, src: CastIn, requires_grad: Bool) raises -> Int:
        """A new (src.rows, src.cols) tensor holding the caller's array as
        float32 (core/cast_in.mojo: any accepted dtype, C or Fortran order,
        cast on the executor by autograd/cast_ops.mojo upload_cast); the
        caller's memory may change once this returns."""
        src.check("ops: tensor")
        var rows = src.rows
        var cols = src.cols
        if rows <= 0 or cols <= 0 or rows > ((1 << 60) // 4) // cols:
            raise Error("ops: tensor dimensions must be positive")
        if requires_grad and not self.tape.is_recording():
            raise Error("ops: requires_grad needs a recording session (Session(record=True))")
        var n = rows * cols
        var buf = self.ex.alloc(n)
        upload_cast(self.ex, buf, src)
        var t = self.tape.variable(self.ex, buf, rows, cols, requires_grad)
        return self._add(t, Int(buf), requires_grad, 0)

    def upload_nd(mut self, src: CastIn, shape: ShapeN, requires_grad: Bool) raises -> Int:
        """`upload` of a C-order array of any rank: `src` is its row-major
        (rows, cols) matrix view and `shape` its full shape (the same
        element count). A rank-2 shape is `upload` itself."""
        if shape.ndim == 2:
            if shape.d[0] != src.rows or shape.d[1] != src.cols:
                raise Error("ops: tensor: the shape does not match the array")
            return self.upload(src, requires_grad)
        src.check("ops: tensor")
        var rows = src.rows
        var cols = src.cols
        if rows <= 0 or cols <= 0 or rows > ((1 << 60) // 4) // cols:
            raise Error("ops: tensor dimensions must be positive")
        if shape.count() != rows * cols:
            raise Error("ops: tensor: the shape does not match the array")
        if requires_grad and not self.tape.is_recording():
            raise Error("ops: requires_grad needs a recording session (Session(record=True))")
        var buf = self.ex.alloc(rows * cols)
        upload_cast(self.ex, buf, src)
        var t = self.tape.variable_nd(self.ex, buf, shape, requires_grad)
        return self._add(t, Int(buf), requires_grad, 0)

    def upload_ids(mut self, src: CastIn, shape: ShapeN) raises -> Int:
        """A new tensor of `shape` holding the caller's integer array as
        int32 words (any integer dtype, cast on the executor by
        upload_cast_i32; values outside int32 saturate and the embedding's
        and take's id checks refuse them): the ids of `embedding` and `take`
        as a tensor, which a captured program records as a value. `src` is
        the array's row-major (rows, cols) matrix view; `shape` has its
        element count. The tensor takes no gradient."""
        src.check("ops: ids")
        var rows = src.rows
        var cols = src.cols
        if rows <= 0 or cols <= 0 or rows > ((1 << 60) // 4) // cols:
            raise Error("ops: ids dimensions must be positive")
        if shape.count() != rows * cols:
            raise Error("ops: ids: the shape does not match the array")
        var buf = self.ex.alloc(rows * cols)
        upload_cast_i32(self.ex, buf, src, "ops: ids")
        var t: Tensor
        if shape.ndim == 2:
            t = self.tape.variable(self.ex, buf, shape.d[0], shape.d[1], False)
        else:
            t = self.tape.variable_nd(self.ex, buf, shape, False)
        var h = self._add(t, Int(buf), False, 0)
        self.int_words[self._slot(h)] = True
        return h

    def own_words(mut self, buf: FP, shape: ShapeN, integer_words: Bool) raises -> Int:
        """A new tensor of `shape` over `buf`, a buffer the caller took from this session's executor (`ex.alloc`) and
        whose every word it has written or queued a write of: the session owns the buffer from here, as `upload`'s and
        `upload_ids`' (`integer_words`: int32 words). For words that come from device memory and cross no host (lane
        w1122: a program's component brought from another session, autograd/session_program_member.mojo `_component`).
        The tensor takes no gradient. Once per brought tensor."""
        var t: Tensor
        if shape.ndim == 2:
            t = self.tape.variable(self.ex, buf, shape.d[0], shape.d[1], False)
        else:
            t = self.tape.variable_nd(self.ex, buf, shape, False)
        var h = self._add(t, Int(buf), False, 0)
        self.int_words[self._slot(h)] = integer_words
        return h

    def _ids_of(mut self, t: Tensor) raises -> IdsHandle:
        """The int32 words of tensor t (an upload_ids tensor, a program's
        ids input or an int32 argmax) as the tape's ids, read in place."""
        var n = self.tape.shape_of(t).count()
        var data = self.tape.value_of(self.ex, t)
        return self.tape.ids(self.ex, data, n)

    def load_into(mut self, h: Int, src: CastIn) raises:
        """Overwrite the values of uploaded tensor h with the caller's
        array (any accepted dtype and strides, bfloat16 included, cast on
        the executor by upload_cast): the weight import's write
        (autograd/weight_import.mojo). The array must hold the tensor's
        element count, row-major; a computed tensor is refused (its storage
        belongs to the tape)."""
        var slot = self._slot(h)
        if self.owned[slot] == 0:
            raise Error("ops: load_weights writes tensors made with tensor(); handle " + String(h)
                        + " is a computed tensor")
        src.check("ops: load_weights")
        if src.count() != self.rows[slot] * self.cols[slot]:
            raise Error("ops: load_weights: the source holds " + String(src.count())
                        + " values, the tensor " + String(self.rows[slot] * self.cols[slot]))
        self._overwrite(slot, src, "ops: load_weights")

    def _overwrite(mut self, slot: Int, src: CastIn, what: String) raises:
        """THE IN-PLACE WRITE of an uploaded tensor's own words (load_into, upload_into; doors-device-audit: one body,
        so Session.upload forgets what load_weights forgets): cast on the executor (int32 words for an ids tensor),
        then the kept GNN edge indices and the block step ops' resident structs over the buffer are dropped. `src`
        passed CastIn.check and holds the tensor's element count."""
        if self.int_words[slot]:
            # an int32-word tensor (ids, integer state) keeps int32 words
            upload_cast_i32(self.ex, FP(unsafe_from_address=self.owned[slot]), src, what)
            self._gnn_forget(self.owned[slot])  # devices-gaps-b: new ids, its kept edge indices are stale
        else:
            upload_cast(self.ex, FP(unsafe_from_address=self.owned[slot]), src)
        # a block step op's resident struct over this buffer is stale now
        self.steps_forget(self.owned[slot])
        if self.tape.follows_writes():
            # lane w1051: the graph recorded so far may have saved the old words: this is an in-place write as any other
            # (PyTorch's copy_), so the tensor's version moves and its views read the new words. Without a recorded
            # graph too (audit w1051a): a view already read kept its copy of the old words
            self.tape.written_in_place(self.ex, self.tensors[slot])

    def declare_state(mut self, h: Int) raises:
        """Make uploaded tensor h carried state: block step ops (and any
        `*_into` writer) update it in place, and a captured program records
        it as a state parameter. A tensor of int32 words (`upload_ids`)
        becomes integer state (a KV position, a buffer length, token ids).
        Nothing differentiates state, so it takes no gradient."""
        var slot = self._slot(h)
        if self.owned[slot] == 0:
            raise Error("ValueError: ops: state takes a tensor made with tensor() or ids(); handle "
                        + String(h) + " is a computed tensor")
        if self.wants_grad[slot]:
            raise Error("ValueError: ops: state tensors take no gradient (requires_grad=False)")
        self.buffer_kind[self.owned[slot]] = OPS_BUFFER_STATE_WORDS if self.int_words[slot] else OPS_BUFFER_STATE
        self.steps_forget(self.owned[slot])
        if self.int_words[slot]:
            self._gnn_forget(self.owned[slot])  # devices-gaps-b: state words change in place, never kept

    def is_state(self, h: Int) raises -> Bool:
        """Whether tensor h is carried state (`declare_state`)."""
        var slot = self._slot(h)
        var addr = self.owned[slot]
        if addr == 0 or addr not in self.buffer_kind:
            return False
        try:
            return self.buffer_kind[addr] != OPS_BUFFER_UPLOAD
        except:
            return False

    def declare_append(mut self, kv: Int, words: Int) raises:
        """Lane x45c: state tensor `kv` is written only at the position the
        int32 state word tensor `words` holds, and read only below it (a
        full-causal attention cache): a bounded loop then restores the
        position word alone when iterations ran past its stop."""
        if not self.is_state(kv) or not self.is_state(words):
            raise Error("ValueError: ops: declare_append takes two state tensors")
        var ws = self._slot(words)
        if not self.int_words[ws]:
            raise Error("ValueError: ops: declare_append: the position must be an int32 state word tensor")
        self.append_state[self.owned[self._slot(kv)]] = self.owned[ws]

    def append_words_of(self, addr: Int) -> Int:
        """The position word address of append-only state at `addr`, 0 for
        any other buffer."""
        if addr not in self.append_state:
            return 0
        try:
            return self.append_state[addr]
        except:
            return 0

    def _buffer_kind_of(self, addr: Int) -> Int:
        """OPS_BUFFER_* of the session-owned buffer at addr, 0 for tape storage."""
        if addr not in self.buffer_kind:
            return 0
        try:
            return self.buffer_kind[addr]
        except:
            return 0

    def steps_address(mut self) -> Int:
        """Address of this session's resident step entries (lane x7): the
        backward rules of a program that trains through a step op read
        them (autograd/rules_step_ops.mojo StepOpRules). Stable for the
        session's life (sessions are heap-allocated, never moved)."""
        return Int(MutPointer(to=self.steps))

    def steps_forget(mut self, addr: Int):
        """The buffer at `addr` was written from outside a step or freed:
        the step ops' entries over it go (the device table's here, the host
        arm's in the executor, lane x7b)."""
        self.steps.forget(addr)
        self.ex.step_forget(addr)

    def steps_append_restore(mut self, kvs: List[Int], words: List[Int]) raises:
        """Lane fx-kv-inplace: a bounded loop ran bodies past its stop over
        the append-only state buffers at `kvs` (`declare_append`; their
        position words at `words`, restored by the loop's gate): take each
        cache back to its restored word, so the state does not depend on the
        loop's chunk (the device table's `attn_append_restore`, the host
        arm's `Exec.step_append_restore`). Called before `steps_forget`
        drops the entries, which hold how far the extra bodies wrote."""
        comptime if Self.E.IS_DEVICE:
            attn_append_restore(rebind[DeviceExec](self.ex), self.steps, kvs, words)
        else:
            self.ex.step_append_restore(kvs, words)

    def steps_weights_changed(mut self, addr: Int):
        """The weights at `addr` were rewritten in place (both arms)."""
        self.steps.weights_changed(addr)
        self.ex.step_weights_changed(addr)

    def steps_clear(mut self):
        self.steps.clear()
        self.ex.step_clear()

    def upload_block(mut self, code: Int, ints: List[Int], part: Int, srcs: List[CastIn],
                     words: List[Int]) raises -> Int:
        """`upload_block_grad` without a gradient: what every model program
        packs its blocks with."""
        return self.upload_block_grad(code, ints, part, srcs, words, False)

    def upload_block_grad(mut self, code: Int, ints: List[Int], part: Int, srcs: List[CastIn],
                          words: List[Int], requires_grad: Bool) raises -> Int:
        """One session tensor holding `part` of a block for step op `code`
        (autograd/block_step_ops.mojo): BLOCK_PART_WEIGHTS packs the
        weights `srcs` (one array per piece, `block_weight_sizes` order, an
        absent optional piece an empty descriptor of zero values) into one
        (1, n) upload; BLOCK_PART_STATE packs the float state pieces the
        same way and declares the tensor state; BLOCK_PART_WORDS makes the
        (1, k) int32-word state from `words`. Each piece is cast into its
        slot on the executor (upload_cast); the gaps between slots are zero.
        `requires_grad` (lane fx-ops-session-blocks, 2026-11-18: weights
        only, a recording session only) makes the packed weights a trainable
        leaf: a recorded step op (`_block_step`) is a custom node over
        [x, weights], so `backward` leaves the block's weight gradients in
        this tensor's gradient at the same `block_offsets` slots (the gaps
        zero) and `step` updates the packed weights in place."""
        if requires_grad:
            if part != BLOCK_PART_WEIGHTS:
                raise Error("ValueError: ops: upload_block: only a block's weights take a gradient")
            if not self.tape.is_recording():
                raise Error("ops: requires_grad needs a recording session (Session(record=True))")
        if part == BLOCK_PART_WORDS:
            var k = block_int_words(code)
            if k < 1 or len(words) != k:
                raise Error("ValueError: ops: upload_block: this block carries " + String(k) + " state words")
            var host = List[Float32](length=k, fill=Float32(0))
            for i in range(k):  # small-loop(k: at most two state words): word encode, no data
                var w = words[i]
                if w < -(1 << 31) or w >= (1 << 31):
                    raise Error("ValueError: ops: upload_block: a state word does not fit in 32 bits")
                host[i] = bitcast[DType.float32](Int32(w))
            var wbuf = self.ex.alloc(k)
            self.ex.upload(wbuf, FP(unsafe_from_address=Int(host.unsafe_ptr())), k)
            _ = len(host)  # keep-alive past the staging copy
            var wt = self.tape.variable(self.ex, wbuf, 1, k, False)
            var wh = self._add(wt, Int(wbuf), False, 0)
            var wslot = self._slot(wh)
            self.int_words[wslot] = True
            self.buffer_kind[Int(wbuf)] = OPS_BUFFER_STATE_WORDS
            return wh
        if part != BLOCK_PART_WEIGHTS and part != BLOCK_PART_STATE:
            raise Error("ValueError: ops: upload_block: part must be weights, state or words")
        var sizes = block_weight_sizes(code, ints) if part == BLOCK_PART_WEIGHTS else block_state_sizes(code, ints)
        if len(srcs) != len(sizes):
            raise Error("ValueError: ops: upload_block: this block has " + String(len(sizes)) + " pieces, got "
                        + String(len(srcs)))
        var offs = block_offsets(sizes, block_guard(code))
        var total = offs[len(offs) - 1]
        var buf = self.ex.alloc(total)
        try:
            for i in range(len(sizes)):  # driver-loop: over the block's weight or state pieces
                if sizes[i] == 0:
                    if srcs[i].count() != 0:
                        raise Error("ValueError: ops: upload_block: piece " + String(i)
                                    + " is absent under these options and must be empty")
                    continue
                srcs[i].check("ops: upload_block")
                if srcs[i].count() != sizes[i]:
                    raise Error("ValueError: ops: upload_block: piece " + String(i) + " holds "
                                + String(srcs[i].count()) + " values, the block " + String(sizes[i]))
                upload_cast(self.ex, buf.unsafe_offset(offs[i]), srcs[i])
        except err:
            self.ex.free(buf)
            raise err
        var t = self.tape.variable(self.ex, buf, 1, total, requires_grad)
        var h = self._add(t, Int(buf), requires_grad, 0)
        if part == BLOCK_PART_STATE:
            self.buffer_kind[Int(buf)] = OPS_BUFFER_STATE
        return h

    def load_block(mut self, h: Int, code: Int, ints: List[Int], part: Int, srcs: List[CastIn],
                   words: List[Int]) raises:
        """Overwrite `part` of block tensor h (made with `upload_block` for the
        same code and ints) IN PLACE, piece by piece (lane x5-mamba-on-executor):
        a source of zero values leaves its piece as it is. The resident step
        struct over the buffer is kept where it stays valid: new float state
        is read in place (nothing to drop), new state words update the
        entry's host integers (`BlockStepScratch.set_words`), new weights
        re-arm the block's refusal of non-finite weights. A graph recorded so
        far is told of the write, as `_overwrite` tells it (audit w1059a)."""
        var slot = self._slot(h)
        var addr = self.owned[slot]
        if addr == 0:
            raise Error("ValueError: ops: load_block writes a tensor made with upload_block")
        if self.int_words[slot]:
            self._gnn_forget(addr)  # devices-gaps-b: its words are rewritten
        var buf = FP(unsafe_from_address=addr)
        var have = self.rows[slot] * self.cols[slot]
        if part == BLOCK_PART_WORDS:
            var k = block_int_words(code)
            if k < 1 or len(words) != k or have != k:
                raise Error("ValueError: ops: load_block: this block carries " + String(k) + " state words")
            var host = List[Float32](length=k, fill=Float32(0))
            for i in range(k):  # small-loop(k: at most two state words): word encode, no data
                var w = words[i]
                if w < -(1 << 31) or w >= (1 << 31):
                    raise Error("ValueError: ops: load_block: a state word does not fit in 32 bits")
                host[i] = bitcast[DType.float32](Int32(w))
            self.steps.set_words(addr, words)
            self.ex.upload(buf, FP(unsafe_from_address=Int(host.unsafe_ptr())), k)
            _ = len(host)  # keep-alive past the staging copy
            if self.tape.follows_writes():
                self.tape.written_in_place(self.ex, self.tensors[slot])
            return
        if part != BLOCK_PART_WEIGHTS and part != BLOCK_PART_STATE:
            raise Error("ValueError: ops: load_block: part must be weights, state or words")
        var sizes = block_weight_sizes(code, ints) if part == BLOCK_PART_WEIGHTS else block_state_sizes(code, ints)
        if len(srcs) != len(sizes):
            raise Error("ValueError: ops: load_block: this block has " + String(len(sizes)) + " pieces, got "
                        + String(len(srcs)))
        var offs = block_offsets(sizes, block_guard(code))
        if offs[len(offs) - 1] != have:
            raise Error("ValueError: ops: load_block: the tensor does not hold this block's layout")
        for i in range(len(sizes)):  # driver-loop: over the block's weight or state pieces
            if sizes[i] == 0 or srcs[i].count() == 0:
                continue
            srcs[i].check("ops: load_block")
            if srcs[i].count() != sizes[i]:
                raise Error("ValueError: ops: load_block: piece " + String(i) + " holds "
                            + String(srcs[i].count()) + " values, the block " + String(sizes[i]))
            upload_cast(self.ex, buf.unsafe_offset(offs[i]), srcs[i])
        if part == BLOCK_PART_WEIGHTS:
            self.steps_weights_changed(addr)
        else:
            # lane fx-llama-refuse-watermark: loaded state floats were not
            # scanned by any step; an attention entry over them scans its
            # whole cache at the next run (a no-op without the arm's define)
            self.steps.attn_cache_written(addr)
        if self.tape.follows_writes():  # (one length test and one flag; the programs that call this record nothing)
            self.tape.written_in_place(self.ex, self.tensors[slot])

    def download_block(mut self, h: Int, code: Int, ints: List[Int], part: Int, dsts: List[Int]) raises:
        """`part` (weights or float state) of block tensor h into the caller's
        host arrays, one float32 array per piece in `block_*_sizes` order (a
        0 address skips that piece), behind one wait."""
        var slot = self._slot(h)
        var addr = self.owned[slot]
        if addr == 0:
            raise Error("ValueError: ops: download_block reads a tensor made with upload_block")
        if part != BLOCK_PART_WEIGHTS and part != BLOCK_PART_STATE:
            raise Error("ValueError: ops: download_block: part must be weights or state")
        var sizes = block_weight_sizes(code, ints) if part == BLOCK_PART_WEIGHTS else block_state_sizes(code, ints)
        if len(dsts) != len(sizes):
            raise Error("ValueError: ops: download_block: this block has " + String(len(sizes)) + " pieces, got "
                        + String(len(dsts)))
        var offs = block_offsets(sizes, block_guard(code))
        var buf = FP(unsafe_from_address=addr)
        for i in range(len(sizes)):  # driver-loop: over the block's weight or state pieces
            if sizes[i] == 0 or dsts[i] == 0:
                continue
            self.ex.download_async(FP(unsafe_from_address=dsts[i]), buf.unsafe_offset(offs[i]), sizes[i])
        self.ex.sync()
        self.steps.release_parked()
        self._code_check()  # the deferred code check: after this wait, nothing when no class loss is listed

    def holds_ids(self, h: Int) raises -> Bool:
        """Whether tensor h holds int32 ids (Session.ids, Session.state with ids) rather than float32 words."""
        return self.int_words[self._slot(h)]

    def upload_into(mut self, h: Int, src: CastIn, shape: ShapeN) raises:
        """Session.upload (lane doors-device, P13; the old sequence device door's UPLOAD, bindings/
        sequence_device_native_pack.mojo:262): the caller's array written IN PLACE into tensor h's own words, cast on
        the executor as `upload` casts (float32 words; int32 ids for an ids tensor). Its shape must be the tensor's
        (refused in the door's words). A COMPUTED tensor (an operation's output: its words belong to the recorded
        graph, which its backward reads) is refused, as load_weights refuses it; a tensor made with tensor() / ids() /
        state() (a graph leaf included, as a parameter's load) is written. The old door's device tensors had no graph,
        so it refused neither. One upload; then what load_weights forgets (doors-device-audit: `_overwrite`, one body:
        the block step ops' resident structs over the buffer and an ids tensor's kept edge indices)."""
        var slot = self._slot(h)
        var have = self.shapes[slot]
        var same = have.ndim == shape.ndim
        for k in range(have.ndim if same else 0):  # small-loop(the tensor's rank: at most 8)
            if have.d[k] != shape.d[k]:
                same = False
        if not same:
            raise Error("ValueError: uploaded array shape does not match the device tensor")
        if self.owned[slot] == 0:
            raise Error("ValueError: Session.upload: the tensor is computed by an operation (its values belong to the "
                        + "recorded graph); upload into a tensor made with tensor()")
        src.check("ops: upload")
        self._overwrite(slot, src, "ops: upload")

    def download(mut self, h: Int, dst: FP) raises:
        """The tensor's rows x cols floats (row-major) into the caller's memory (a tensor of no element, a function's
        empty answer: nothing is written)."""
        var slot = self._slot(h)
        var count = self.rows[slot] * self.cols[slot]
        if count == 0:
            return
        self._settle_steps()  # (a parameter's view read back after a step holds the stepped words)
        var src_t = self.tensors[slot]
        var src = self.tape.value_of(self.ex, src_t)
        self.ex.download(dst, src, count)
        # lane x45c: the stream drained; step ops' parked stages can go
        self.steps.release_parked()
        self._code_check()  # the deferred code check: after this wait, nothing when no class loss is listed

    def download_all(mut self, hs: List[Int], dsts: List[FP]) raises:
        """Tensor hs[k]'s floats into the caller's memory dsts[k], for every k: `download` of each, with ONE WAIT for
        all of them on a device (lane w1122, the planner's inventory A2: a program's outputs were read back with one
        wait an output, though nothing orders one output's copy after another's wait). Each copy is queued behind the
        work that writes its tensor (`Exec.download_async`) and one `sync` lands them all; the words are `download`'s,
        bit for bit. One tensor, and a host session (whose download is a copy that waits for nothing), take `download`
        itself: no statement of theirs changed. Every `dst` is the caller's until this returns; a failure drains the
        queue before it is raised, so no queued copy writes a `dst` afterwards. Once per call that reads tensors
        back: a driver loop over them."""
        comptime if Self.E.IS_DEVICE:
            if len(hs) > 1:
                self._settle_steps()  # (as `download`: a parameter's view read back after a step holds the stepped words)
                var queued = False
                try:
                    for k in range(len(hs)):  # driver-loop: over the tensors read back (one queued copy each)
                        var slot = self._slot(hs[k])
                        var count = self.rows[slot] * self.cols[slot]
                        if count == 0:
                            continue
                        var src_t = self.tensors[slot]
                        var src = self.tape.value_of(self.ex, src_t)
                        self.ex.download_async(dsts[k], src, count)
                        queued = True
                    if queued:
                        self.ex.sync()
                except error:
                    if queued:
                        try:
                            self.ex.sync()
                        except:
                            pass  # the failure below is the one the caller sees
                    raise error^
                if queued:
                    # (as `download`, after the one wait: the step ops' parked stages, the deferred code check)
                    self.steps.release_parked()
                    self._code_check()
                return
        for k in range(len(hs)):  # driver-loop: over the tensors read back
            self.download(hs[k], dsts[k])

    def scalar(mut self, h: Int) raises -> Float32:
        """The one value of a (1, 1) tensor, read back to the caller."""
        var slot = self._slot(h)
        if self.rows[slot] * self.cols[slot] != 1:
            if self.wide_live > 0:  # lane w1456 (on the refusal's way: one float64 number is two words)
                self._refuse_wide(h, "scalar()")
            raise Error("ops: scalar() takes a tensor of one value")
        self._settle_steps()
        var src_t = self.tensors[slot]
        var src = self.tape.value_of(self.ex, src_t)
        var out = List[Float32](length=1, fill=Float32(0))
        self.ex.download(FP(unsafe_from_address=Int(out.unsafe_ptr())), src, 1)
        self.steps.release_parked()
        self._code_check()  # the deferred code check: after this wait, nothing when no class loss is listed
        return out[0]

    def free(mut self, h: Int) raises:
        var slot = self._slot(h)
        if self.wants_grad[slot]:
            self._settle_steps()  # (its slot may be another tensor's before the graph is told of the marks)
        self._retire(slot)

    def reset(mut self) raises:
        """Drop every computed tensor and the recorded graph; uploaded tensors
        stay (each a fresh leaf of the next graph)."""
        self.tape.reset()
        # the computed tensors the log names are gone; captured programs stay
        self.oplog.clear()
        self.cbw.clear_records()  # nn-blocks-cbw: the saved tensors were tape storage
        self.ckpt.clear_records()  # activation-ckpt: the records name tape storage too
        self.layer_nodes = False  # session-ops: the layer nodes were on the tape
        self.sparse_tables.clear()  # lane w995: the graph's sparse embeddings end with it
        self.step_marks.clear()  # lane w1059: no node is left that read a stepped parameter
        for slot in range(len(self.live)):  # driver-loop: over session handles
            if not self.live[slot]:
                continue
            if self.owned[slot] == 0:
                self._retire(slot)
            else:
                var buf = FP(unsafe_from_address=self.owned[slot])
                var r = self.rows[slot]
                var c = self.cols[slot]
                var grad = self.wants_grad[slot] and self.tape.is_recording()
                if self.shapes[slot].ndim == 2:
                    var leaf = self.tape.variable(self.ex, buf, r, c, grad)
                    self.tensors[slot] = leaf
                else:
                    var leaf_nd = self.tape.variable_nd(self.ex, buf, self.shapes[slot], grad)
                    self.tensors[slot] = leaf_nd
        for i in range(len(self.retired)):  # driver-loop: over freed uploads
            var old = FP(unsafe_from_address=self.retired[i])
            self.ex.free(old)
        self.retired.clear()
        if self.wide_live > 0:  # lane w1456: the uploaded float64 tensors are leaves of the next graph (one Int compare)
            self._wide_remark()

    def close(mut self) raises:
        """Return every buffer to the executor and wait for its queue."""
        # the resident block structs view session buffers: drop them first
        # (lane x45c: after the queue drained, with the parked run stages;
        # integ-w4: then both arms' entries through the x7b hook)
        if self.steps.parked() > 0:
            self.ex.sync()
            self.steps.release_parked()
        self.steps_clear()
        self.buffer_kind.clear()
        if self.code_flag != 0:
            # the deferred code check's word; calls still listed are dropped with the session
            self.ex.free(FP(unsafe_from_address=self.code_flag))
            self.code_flag = 0
            self.code_pend_h.clear()
            self.code_pend_k.clear()
            self.code_pend_ignore.clear()
            self.code_pend_float.clear()
            self.code_pend_name.clear()
        self.tape.release(self.ex)
        for slot in range(len(self.live)):  # driver-loop: over session handles
            if self.live[slot] and self.owned[slot] != 0:
                var buf = FP(unsafe_from_address=self.owned[slot])
                self.ex.free(buf)
            self.live[slot] = False
        self.gnn_cache.drain(self.retired)  # devices-gaps-b: the kept edge indices' run buffers
        for i in range(len(self.retired)):  # driver-loop: over freed uploads
            var old = FP(unsafe_from_address=self.retired[i])
            self.ex.free(old)
        self.retired.clear()
        for i in range(len(self.opt_states)):  # driver-loop: over optimizer states
            var r = self.opt_states[i]
            self.ex.free(r.s1)
            self.ex.free(r.s2)
            self.ex.free(r.s3)
            self.ex.free(r.parts)
            self.ex.free(r.cell)
        self.opt_states.clear()
        for i in range(len(self.opt_state_indices)):  # driver-loop: over optimizer index metadata at close
            self.opt_state_indices[i].clear()
        self.prog_tape.release(self.ex)
        self.cbw_tape.release(self.ex)
        self.ckpt_tape.release(self.ex)  # activation-ckpt
        self.ckpt_gtape.release(self.ex)
        self.programs.clear()
        self.program_replays.clear()
        self.op_tensors = List[Tensor]()
        self.oplog.clear()
        self.cbw.clear()  # nn-blocks-cbw
        self.pulls.clear()  # lane w1418
        self.scans.clear()  # nn-blocks-scan
        self.ckpt.clear()  # activation-ckpt
        self.ex.sync()
        # lane w877: the RESULTs the function nodes kept, after the queue drained (a host tensor's storage is a
        # RESULT field's bytes, an upload read them); once per session
        self.fnn.release_all(self.ex)

    # ------------------------------------------------------------ gradients
    def backward(mut self, h: Int, accumulate: Bool) raises:
        """Differentiate the (1, 1) tensor `h` (a recording session)."""
        if not self.tape.is_recording():
            raise Error("ops: backward needs a recording session (Session(record=True))")
        var t = self.tensor(h)
        self._settle_steps()
        # StepOpRules: ImportRules (RankNRules, NeuralRules plus the rank-N
        # lanes' custom tags, autograd/rankn_api.mojo, and the import
        # family's tags, autograd/import_api.mojo) plus the block step ops'
        # recorded-run tags (lane x56d: a session that records a step op
        # differentiates it here, not only Program.fit); a graph without
        # those nodes runs as with NeuralRules
        if self.cbw.holds_rules():
            # nn-blocks-cbw: the graph holds a user-defined backward rule
            # lane w1456: a loss is one float32 number. A float64 one (two words: the scalar's own test would refuse it as
            # "not a scalar") is refused in words that say to cast it. One Int compare a backward of a graph with a rule
            if self.wide_live > 0:
                self._refuse_wide(h, "backward's loss")
            self.cbw_backward_scalar(t, StepOpRules(self.steps_address()), accumulate)
            return
        if self.layer_nodes:
            # session-ops: the graph holds a Sequential layer node (one Bool test per call)
            self.tape.backward_scalar_with_rules(
                self.ex, t, LayerRules[StepOpRules](StepOpRules(self.steps_address())), accumulate)
            return
        self.tape.backward_scalar_with_rules(self.ex, t, StepOpRules(self.steps_address()), accumulate)

    def gradient_into(mut self, h: Int, dst: FP) raises:
        """The gradient of tensor `h` from the last backward into the caller's memory."""
        var slot = self._slot(h)
        var g = self.tape.gradient(self.tensors[slot])
        var count = self.rows[slot] * self.cols[slot]
        self.ex.download(dst, g, count)
        self._code_check()  # the deferred code check: after this wait, nothing when no class loss is listed

    def zero_grad(mut self, set_to_none: Bool = True) raises:
        """Clear the gradient of every trainable tensor, as torch's zero_grad: with `set_to_none` (torch's
        default) forget it (no launch; reading it raises until the next backward, which starts each from
        zero), else set it to zeros (one fill a tensor; reading gives zeros, the next backward adds to them)."""
        if not self.tape.is_recording():
            raise Error("ops: zero_grad needs a recording session (Session(record=True))")
        for slot in range(len(self.live)):  # driver-loop: over session handles
            if self.live[slot] and self.wants_grad[slot]:
                var leaf = self.tensors[slot]
                if set_to_none:
                    self.tape.clear_gradient(leaf)
                else:
                    self.tape.zero_gradient(self.ex, leaf)

    # ------------------------------------------------------------ higher order
    # Lane ag-ho-session (plan AUTOGRAD_HIGHER_ORDER (git history) section 5, H3):
    # the session surface of the recorded backward (autograd/higher.mojo,
    # lane H1). A recorded backward expresses every gradient through tape
    # operations, so a gradient is a session tensor that later operations
    # (and a second backward) can use. No new kernels here: the helpers call
    # backward_recorded / backward_scalar_recorded, Tape.grad_of, the tape's
    # multiply / sum / add, the first-order backward, and OP_FILL / OP_COPY
    # for the returned values. Host loops run over handle lists only.
    def _wrt(self, hs: List[Int], what: String) raises -> List[Tensor]:
        """The tensors of `hs`, each differentiable (an input of a VJP)."""
        if len(hs) < 1:
            raise Error("ops: " + what + " takes at least one input")
        var ts = List[Tensor](capacity=len(hs))
        for i in range(len(hs)):  # driver-loop: over the call's input handles
            var t = self.tensor(hs[i])
            if not self.tape.requires_grad(t):
                raise Error("ops: every input of " + what + " must require a gradient (requires_grad=True or computed from one)")
            ts.append(t)
        return ts^

    def _same_shapes(self, hs: List[Int], vs: List[Int], what: String) raises:
        if len(vs) != len(hs):
            raise Error("ops: " + what + " takes one direction per input")
        for i in range(len(hs)):  # driver-loop: over the call's input handles
            if not same_shape(self.shape_nd(hs[i]), self.shape_nd(vs[i])):
                raise Error("ValueError: ops: each direction of " + what + " must have its input's full shape")

    def _copy_constant(mut self, src: FP, rows: Int, cols: Int) raises -> Int:
        """A new constant session tensor holding a copy of `src`."""
        var dst = self.tape.reserve(self.ex, rows * cols)
        var a = Args()
        a.p0 = src
        a.p1 = dst
        self.ex.launch[OP_COPY](a, rows * cols)
        return self._constant(dst, rows, cols, 0)

    def _copy_constant_nd(mut self, src: FP, shape: ShapeN) raises -> Int:
        # Derivative results retain their full rank, rather than publishing the
        # tape's flattened matrix storage as the public tensor shape.
        var dst = self.tape.reserve(self.ex, shape.count())
        var a = Args()
        a.p0 = src
        a.p1 = dst
        self.ex.launch[OP_COPY](a, shape.count())
        return self._leaf(dst, shape)

    def _zeros_nd(mut self, shape: ShapeN) raises -> Int:
        """A new constant session tensor of zeros."""
        var dst = self.tape.reserve(self.ex, shape.count())
        var a = Args()
        a.p0 = dst
        a.f0 = Float32(0)
        self.ex.launch[OP_FILL](a, shape.count())
        return self._leaf(dst, shape)

    def _directional(mut self, gs: List[Tensor], vs: List[Int]) raises -> Tensor:
        """sum_i sum(gs[i] * vs[i]) as one recorded (1, 1) tensor, the
        terms added in list order."""
        var g0 = gs[0]
        var v0 = self.tensor(vs[0])
        var p0 = self.tape.multiply(self.ex, g0, v0)
        var d = self.tape.sum(self.ex, p0, -1)
        for i in range(1, len(gs)):  # driver-loop: over the call's input handles
            var gi = gs[i]
            var vi = self.tensor(vs[i])
            var pi = self.tape.multiply(self.ex, gi, vi)
            var term = self.tape.sum(self.ex, pi, -1)
            d = self.tape.add(self.ex, d, term)
        return d

    def backward_graph(mut self, h: Int) raises:
        """Differentiate the (1, 1) tensor `h` and record the gradient
        computation itself, so each gradient is a tensor (grad_handle) that
        can be differentiated again. No accumulate form: add the previous
        gradient tensor with an operation instead."""
        if not self.tape.is_recording():
            raise Error("ops: backward needs a recording session (Session(record=True))")
        var t = self.tensor(h)
        self._wide_first_order("a recorded backward (create_graph=True)")  # lane w1456: one Int compare
        self._settle_steps()
        if self.cbw.holds_rules():
            # lane w1418: the graph holds a custom node (a function of the library with its derivative rule, a custom
            # operation): each rule is run as recorded operations bound to the graph (`backward_recorded_rules`), where
            # this was refused (`cbw_first_order`: one Bool read, as that test was). The seed is a constant 1, as
            # `backward_scalar_recorded`'s
            if self.shape_nd(h).count() != 1:
                raise Error("non-scalar backward requires an explicit seed tensor")
            var one = self.tape.scalar(self.ex, Float32(1))
            self.backward_recorded_rules(t, one, List[Bool]())
            return
        backward_scalar_recorded(self.tape, self.ex, t)

    def backward_seed(mut self, h: Int, seed_h: Int, create_graph: Bool, asked: List[Tensor]) raises:
        """Differentiate tensor `h` against the seed `seed_h` (a tensor of
        h's shape): the vector-Jacobian product of h for that seed, recorded
        when `create_graph` is set. `asked`: the tensors whose gradients the
        caller reads (`vjp`)."""
        if not self.tape.is_recording():
            raise Error("ops: backward needs a recording session (Session(record=True))")
        var t = self.tensor(h)
        var seed = self.tensor(seed_h)
        if not same_shape(self.shape_nd(h), self.shape_nd(seed_h)):
            raise Error("ValueError: ops: the seed must have the output's full shape")
        if self.wide_live > 0:
            # lane w1456 (one Int compare a seeded backward): a float64 output takes a float64 seed (the tape adds it to
            # the output's gradient as float64 numbers) and a float32 one a float32 seed; no recorded form
            if self._is_wide(self._slot(h)) != self._is_wide(self._slot(seed_h)):
                raise Error("TypeError: ops: the seed must hold numbers of the output's width (float64 for a float64 "
                            + "output, float32 for a float32 one: Session.to(v, dtype) casts it)")
            if create_graph:
                self._wide_first_order("a recorded product (create_graph=True)")
        self._settle_steps()
        if create_graph:
            # lane w1418: a graph that holds a custom node (a function of the library, a custom operation) is walked with
            # each rule run as recorded operations bound to the graph (`backward_recorded_rules`), where this was refused
            # (`cbw_first_order`: one Bool read, as that test was)
            var ruled = self.cbw.holds_rules()
            comptime if ASKED_GRADIENTS_ONLY:
                var on_the_way = asked_flags(self.tape, asked)
                if not on_the_way[t._index]:
                    # (an output that depends on no asked tensor: the whole recorded backward, whose answer there, zeros
                    # at a leaf and a refusal at a computed tensor, is its own; as `AskedOnly.narrow` leaves it)
                    on_the_way.clear()
                if ruled:
                    self.backward_recorded_rules(t, seed, on_the_way)
                else:
                    backward_recorded_to(self.tape, self.ex, t, seed, on_the_way)
            else:
                if ruled:
                    self.backward_recorded_rules(t, seed, List[Bool]())
                else:
                    backward_recorded(self.tape, self.ex, t, seed)
        elif self.cbw.holds_rules():
            # nn-blocks-cbw: the graph holds a user-defined backward rule
            self.cbw_backward_seeded(t, seed)
        elif self.layer_nodes:
            # session-ops: the graph holds a Sequential layer node (one Bool test per call)
            self.tape.backward_with_rules(self.ex, t, seed, LayerRules[ImportRules](ImportRules()), False)
        else:
            # First-order seeded and scalar backward accept the same supported
            # rank-N and import operations. Recorded higher derivatives keep
            # their existing explicit operation contract above.
            self.tape.backward_with_rules(self.ex, t, seed, ImportRules(), False)

    def grad_handle(mut self, h: Int) raises -> Int:
        """The stored gradient of tensor `h` as a new session handle (it lives
        until reset). After a recorded backward (create_graph=True) it is the
        gradient's own tensor of the graph, which a later backward
        differentiates. After an ordinary backward it is a constant copy of
        the stored gradient, made on the device (lane w933, round r47: the
        method's words are "the stored gradient ... as a new tensor"; it was
        refused "no recorded gradient" after every ordinary backward, which
        48 verify tests of the composition wave met). A COPY, never a view
        (lane w933a): the next backward adds to the stored gradient in place
        and zero_grad fills it, so a view would change under the operations
        that read it. torch's x.grad does change; the method answers a tensor
        of its own. One test of one Bool per call; the one copy only for a
        call that asks after an ordinary backward."""
        if self.wide_live > 0 and self._is_wide(self._slot(h)):
            # lane w1456: a float64 tensor's gradient is float64 numbers: the copy moves its words, and is marked. (No
            # recorded gradient exists for one: `_wide_first_order`.) One Int compare a call for every other session
            var wide_g = self._copy_constant_nd(self.tape.gradient(self.tensor(h)), self.shape_nd(h))
            return self._mark_wide(wide_g)
        var t = self.tensor(h)
        if not self.tape._recorded_live:
            return self._copy_constant_nd(self.tape.gradient(t), self.shape_nd(h))
        if self.tape.gradient_zeroed(t):  # after zero_grad(set_to_none=False): the zeros, no tensor of the graph
            return self._copy_constant_nd(self.tape.gradient(t), self.shape_nd(h))
        var g = self.tape.grad_of(t)
        return self._add(g, 0, False, 0)

    def vjp(mut self, out_h: Int, hs: List[Int], seed_h: Int, create_graph: Bool) raises -> List[Int]:
        """The vector-Jacobian product of `out_h` for the seed `seed_h` with
        respect to each tensor of `hs`; one new handle per input. With
        `create_graph` the results are recorded (differentiable) tensors;
        otherwise they are constant copies of the gradients."""
        var xs = self._wrt(hs, "vjp")
        var res = List[Int](capacity=len(hs))
        var output = self.tensor(out_h)
        # lane w1194 (autograd/asked_gradients.mojo): the stored gradients stay what they are, and (its default) no
        # gradient is computed that is not on the way to `hs`; a recorded product keeps every value's flag
        var stored = StoredGradients()
        var only = AskedOnly()
        if not create_graph:
            only.narrow(self.tape, output, xs)
        try:
            stored.put_aside(self.tape, self.ex)
            self.backward_seed(out_h, seed_h, create_graph, xs)
            for i in range(len(xs)):  # driver-loop: over the call's input handles
                var x = xs[i]
                if create_graph:
                    var g = self.tape.grad_of(x)
                    res.append(self._add(g, 0, False, 0))
                else:
                    var shape = self.shape_nd(hs[i])
                    var gbuf = self.tape.gradient(x)
                    res.append(self._copy_constant_nd(gbuf, shape))
        finally:
            stored.give_back(self.tape)
            only.give_back(self.tape)
        if self.wide_live > 0 and not create_graph:
            # lane w1456: a float64 input's product is float64 numbers (the copy moved its words): marked. One Int
            # compare a product for a session without a float64 tensor
            for i in range(len(hs)):  # driver-loop: over the call's input handles
                if self._is_wide(self._slot(hs[i])):
                    res[i] = self._mark_wide(res[i])
        return res^

    def hvp(mut self, loss_h: Int, hs: List[Int], vs: List[Int]) raises -> List[Int]:
        """The Hessian-vector product of the (1, 1) tensor `loss_h` with
        respect to the tensors `hs` along the directions `vs` (one per
        input, of its shape); one new constant handle per input. A recorded
        backward gives the gradients g_i as tensors; d = sum_i sum(g_i * v_i)
        is recorded from them; a first-order backward of d gives H v. When
        no gradient depends on an input (zero curvature) the result is
        zeros."""
        if not self.tape.is_recording():
            raise Error("ops: hvp needs a recording session (Session(record=True))")
        self.cbw_first_order("hvp")  # nn-blocks-cbw
        self._wide_first_order("hvp")  # lane w1456: one Int compare
        var xs = self._wrt(hs, "hvp")
        self._same_shapes(hs, vs, "hvp")
        var t = self.tensor(loss_h)
        self._settle_steps()
        var res = List[Int](capacity=len(hs))
        # lane w1194: as in `vjp`. Both backwards are asked about `hs` alone
        var stored = StoredGradients()
        var only = AskedOnly()
        only.narrow(self.tape, t, xs)
        try:
            stored.put_aside(self.tape, self.ex)
            backward_scalar_recorded(self.tape, self.ex, t)
            var gs = List[Tensor](capacity=len(xs))
            for i in range(len(xs)):  # driver-loop: over the call's input handles
                var x = xs[i]
                gs.append(self.tape.grad_of(x))
            var d = self._directional(gs, vs)
            var curved = self.tape.requires_grad(d)
            if curved:
                self.tape.backward_scalar_with_rules(self.ex, d, NeuralRules(), False)
            for i in range(len(xs)):  # driver-loop: over the call's input handles
                var x = xs[i]
                # (a computed input that d does not depend on has no gradient after that backward: its product is 0, as a
                # leaf's is)
                if not curved or not self.tape._nodes[x._index].grad_ready:
                    res.append(self._zeros_nd(self.shape_nd(hs[i])))
                    continue
                var gbuf = self.tape.gradient(x)
                res.append(self._copy_constant_nd(gbuf, self.shape_nd(hs[i])))
        finally:
            stored.give_back(self.tape)
            only.give_back(self.tape)
        return res^

    def jvp(mut self, out_h: Int, hs: List[Int], us: List[Int]) raises -> Int:
        """The Jacobian-vector product of tensor `out_h` along the
        directions `us` (one per tensor of `hs`, of its shape); a new
        constant handle of out_h's shape. By the double-VJP identity: with a
        seed w of out_h's shape (a differentiable leaf; its value does not
        matter, the VJP is linear in it) the recorded VJP gives J_i^T w as
        tensors, and the gradient of sum_i sum(J_i^T w * u_i) with respect
        to w is sum_i J_i u_i."""
        if not self.tape.is_recording():
            raise Error("ops: jvp needs a recording session (Session(record=True))")
        self.cbw_first_order("jvp")  # nn-blocks-cbw
        self._wide_first_order("jvp")  # lane w1456: one Int compare
        var xs = self._wrt(hs, "jvp")
        self._same_shapes(hs, us, "jvp")
        var t = self.tensor(out_h)
        var oshape = self.shape_nd(out_h)
        var wbuf = self.tape.reserve(self.ex, oshape.count())
        var fa = Args()
        fa.p0 = wbuf
        fa.f0 = Float32(0)
        self.ex.launch[OP_FILL](fa, oshape.count())
        var w = self.tape.variable_nd(self.ex, wbuf, oshape, True)
        self._settle_steps()
        var made = 0
        # lane w1194: as in `vjp`. The recorded backward is asked about `hs` (and records into the seed's own graph), the
        # second one about the seed alone: the products' derivative in `hs` is a second derivative nothing reads
        var stored = StoredGradients()
        var only = AskedOnly()
        var asked = xs.copy()
        asked.append(w)
        only.narrow(self.tape, t, asked)
        try:
            stored.put_aside(self.tape, self.ex)
            backward_recorded(self.tape, self.ex, t, w)
            var gs = List[Tensor](capacity=len(xs))
            for i in range(len(xs)):  # driver-loop: over the call's input handles
                var x = xs[i]
                gs.append(self.tape.grad_of(x))
            var d = self._directional(gs, us)
            if not self.tape.requires_grad(d):
                made = self._zeros_nd(oshape)
            else:
                var seeds: List[Tensor] = [w]
                only.narrow(self.tape, d, seeds)
                self.tape.backward_scalar_with_rules(self.ex, d, NeuralRules(), False)
                var jbuf = self.tape.gradient(w)
                made = self._copy_constant_nd(jbuf, oshape)
        finally:
            stored.give_back(self.tape)
            only.give_back(self.tape)
            # (the seed was this call's leaf: a later backward of the graph would fill its gradient with zeros)
            self.tape._nodes[w._index].requires_grad = False
        return made

    # ------------------------------------------------------------ optimizers
    def optimizer(mut self, ints: List[Int], fs: List[Float32]) raises -> Int:
        """A new optimizer; returns its id (>= 1).

        ints = [kind (OPT_SGD, OPT_ADAM, OPT_ADAMW, OPT_LION, OPT_ADAMAX or
        OPT_NADAM), nesterov, schedule
        (autograd/model.mojo SCHED_*), step size]; fs = [lr, momentum,
        beta1, beta2, eps, weight_decay, gamma] and optionally an eighth,
        SGD's dampening (torch.optim.SGD; 0 when absent). The configuration
        is packed as Sequential.compile packs it (sgd: f1 momentum, f2 0,
        f7 dampening; adam and adamw: f1 beta1, f2 beta2; f7 0), so the
        update's arguments are model_fit's words. Lion, Adamax and NAdam
        pack as adam does (f1 beta1, f2 beta2); NAdam's f7 is torch's
        default momentum_decay 0.004 with coupled weight decay."""
        return self.optimizer(ops_optimizer_request(ints, fs))

    def optimizer(mut self, request: OpsOptimizerRequest) raises -> Int:
        """Create an optimizer from one typed native configuration snapshot."""
        return self.optimizer_with(request, ops_optimizer_extras_default())

    def optimizer_with(mut self, request: OpsOptimizerRequest, extras: OpsOptimizerExtras) raises -> Int:
        """`optimizer` with the settings the request does not carry
        (autograd/optimizer_requests.mojo OpsOptimizerExtras): RMSprop
        (`request.momentum` is its momentum) and Adagrad, and the gradient
        clips applied inside `step`."""
        var entry = self._optimizer_entry(request, extras)
        self.opts.append(entry)
        # Failed control-checkpoint restore pops opts before its caller retires
        # partial parameter states. Keep that index addressable during cleanup,
        # then reuse its table on the next creation instead of accumulating an
        # orphan table for each failed restore. Index storage is bounded by the
        # optimizer-count high-water mark; ordinary creation still adds one.
        if len(self.opt_state_indices) < len(self.opts):
            self.opt_state_indices.append(Dict[Int, Int]())
        return len(self.opts)

    def _optimizer_entry(self, request: OpsOptimizerRequest, extras: OpsOptimizerExtras) raises -> _OpsOptimizer:
        """The validated configuration and schedule of one optimizer (lane
        nn-blocks-pg: split from `optimizer_with` so a parameter group's
        member and a loaded group's settings pass the same checks)."""
        var kind = request.kind
        # Lane fx-ops-session-blocks (2026-11-18): Lion, Adamax and NAdam are
        # OP_OPT kinds (sequence/ops.mojo op_opt) whose whole configuration
        # is this request's fields; `step_lr`, `optimizer_slots` and the
        # state records below already serve every kind.
        if (kind != OPT_SGD and kind != OPT_ADAM and kind != OPT_ADAMW and kind != OPT_LION
                and kind != OPT_ADAMAX and kind != OPT_NADAM and kind != OPT_RMSPROP and kind != OPT_ADAGRAD):
            raise Error("ops: the optimizer must be sgd, adam, adamw, rmsprop, adagrad, lion, adamax or nadam")
        if not (extras.alpha >= Float32(0) and extras.alpha < Float32(1)):
            raise Error("ops: alpha must be in [0, 1)")
        if not (extras.lr_decay >= Float32(0)):
            raise Error("ops: lr_decay must be >= 0")
        if not (extras.initial_accumulator_value >= Float32(0)):
            raise Error("ops: initial_accumulator_value must be >= 0")
        if not (extras.clip_grad_norm >= Float32(0)) or not (extras.clip_grad_value >= Float32(0)):
            raise Error("ops: clip_grad_norm and clip_grad_value must be positive (or absent)")
        if extras.centered and kind != OPT_RMSPROP:
            raise Error("ops: centered applies to rmsprop")
        var lr = request.lr
        var momentum = request.momentum
        var beta1 = request.beta1
        var beta2 = request.beta2
        var eps = request.eps
        var wd = request.weight_decay
        var gamma = request.gamma
        # lane x8-cnn-on-executor: CNNClassifier's SGD dampening on the session optimizer
        var dampening = request.dampening
        if not (lr >= Float32(0)):  # (0 served, as torch.optim's and Sequential's: nn_optim.mojo `nn_lr_served`)
            raise Error("ops: the learning rate must be 0 or more")
        if not (momentum >= Float32(0) and momentum < Float32(1)):
            raise Error("ops: momentum must be in [0, 1)")
        if not (beta1 >= Float32(0) and beta1 < Float32(1)) or not (beta2 >= Float32(0) and beta2 < Float32(1)):
            raise Error("ops: beta1 and beta2 must be in [0, 1)")
        if not (eps > Float32(0)):
            raise Error("ops: eps must be positive")
        if not (wd >= Float32(0)):
            raise Error("ops: weight_decay must be >= 0")
        var nesterov = request.nesterov
        if nesterov and (kind != OPT_SGD or not (momentum > Float32(0))):
            raise Error("ops: Nesterov momentum needs sgd with momentum > 0")
        if not (dampening >= Float32(0) and dampening <= Float32(1)):
            raise Error("ops: dampening must be in [0, 1]")
        if dampening != Float32(0) and (kind != OPT_SGD or nesterov):
            raise Error("ops: dampening applies to sgd without Nesterov momentum")
        var sched = request.schedule
        if sched < SCHED_CONSTANT or sched > SCHED_EXPONENTIAL:
            raise Error("ops: unknown learning-rate schedule code " + String(sched))
        if sched != SCHED_CONSTANT and not (gamma > Float32(0)):
            raise Error("ops: the schedule's gamma must be positive")
        if sched == SCHED_STEP and request.step_size < 1:
            raise Error("ops: the step schedule's step size must be at least 1")
        var f1 = momentum if kind == OPT_SGD else beta1
        var f2 = Float32(0) if kind == OPT_SGD else beta2
        var flags = 1 if nesterov else 0
        if kind == OPT_RMSPROP:
            # optimizer_config_packed: f2 alpha, f7 momentum, flag bit centered
            f1 = Float32(0)
            f2 = extras.alpha
            flags = 1 if extras.centered else 0
        elif kind == OPT_ADAGRAD:
            # f1 lr_decay; the accumulator's start is the state's fill
            f1 = extras.lr_decay
        # f7: SGD's dampening; NAdam's momentum_decay, torch's default
        # (0.004 as a Float32 word, optimizer_config's own default); nothing
        # else reads it.
        var f7 = Float32(0.004) if kind == OPT_NADAM else dampening
        if kind == OPT_RMSPROP:
            f7 = momentum
        var cfg = optimizer_config_packed(kind, flags, f1, f2, eps, wd, f7, lr)
        cfg.init_acc = extras.initial_accumulator_value if kind == OPT_ADAGRAD else Float32(0)
        # The clips of `step`: the norm over all the step's tensors (the
        # state's partials are sized by cfg.clip) and the elementwise bound.
        if extras.clip_grad_norm > Float32(0):
            cfg.clip = extras.clip_grad_norm
            cfg.clip_global = True
        cfg.clip_value = extras.clip_grad_value
        var sched_step = request.step_size if sched == SCHED_STEP else 1
        return _OpsOptimizer(cfg, sched, sched_step, gamma, 0, -1)

    def _opt_index(self, o: Int) raises -> Int:
        if o < 1 or o > len(self.opts):
            raise Error("ValueError: ops: " + String(o) + " is not an optimizer of this session")
        return o - 1

    def learning_rate(self, o: Int) raises -> Float32:
        """Optimizer `o`'s learning rate at its schedule's current epoch."""
        var op = self.opts[self._opt_index(o)]
        return epoch_lr(op.cfg.lr, op.sched, op.sched_step, op.gamma, op.epoch)

    def scheduler_step(mut self, o: Int) raises:
        """Advance optimizer `o`'s schedule by one epoch."""
        var oi = self._opt_index(o)
        self.opts[oi].epoch += 1
        if self.opts[oi].pg >= 0:
            self._pg_scheduler_step(oi)  # nn-blocks-pg: every group's rate

    def _param_slot(self, h: Int, what: String) raises -> Int:
        var slot = self._slot(h)
        if self.owned[slot] == 0 or not self.wants_grad[slot]:
            raise Error("ops: " + what + " takes tensors made with requires_grad=True")
        return slot

    def _state_param_slot(self, h: Int, what: String) raises -> Int:
        """The slot of a parameter whose optimizer state is read or restored: a recording session's
        requires_grad tensor (as `step`), or in an inference session an owned tensor, the parameters
        Program.fit trains there (a loaded program's parameters cannot be made with requires_grad=True;
        w3-integrate-10: their saved state could not be restored for a resumed Program.fit)."""
        if self.tape.is_recording():
            return self._param_slot(h, what)
        var slot = self._slot(h)
        if self.owned[slot] == 0:
            raise Error("ops: " + what + " takes parameter tensors owned by this session")
        return slot

    def _state_of(mut self, oi: Int, h: Int, n: Int) raises -> Int:
        """The index of (optimizer oi, parameter h)'s state, allocated (zero
        moment buffers, step 0) on first use."""
        # Training revisits the same pairs every step. Resolve directly rather
        # than walking all states for every parameter. h includes its handle
        # generation, so a reused tensor slot cannot inherit retired moments.
        if h in self.opt_state_indices[oi]:
            return self.opt_state_indices[oi][h]
        var cfg = self.opts[oi].cfg
        var st = OptimizerState(self.ex, cfg, n, cfg.init_acc)
        self.opt_states.append(_OpsOptState(
            oi, h, st.s1, st.s2, st.s3, st.parts, st.cell, st.n, st.block, st.nparts, 0,
            st.pw1, st.pw2, st.mu_prod,
        ))
        var index = len(self.opt_states) - 1
        self.opt_state_indices[oi][h] = index
        return index

    def _state_view(self, i: Int) -> OptimizerState:
        """An OptimizerState over state i's buffers and running scalars (it
        owns nothing; the session frees the buffers)."""
        var r = self.opt_states[i]
        var st = OptimizerState()
        st.s1 = r.s1
        st.s2 = r.s2
        st.s3 = r.s3
        st.parts = r.parts
        st.cell = r.cell
        st.n = r.n
        st.block = r.block
        st.nparts = r.nparts
        st.pw1 = r.pw1
        st.pw2 = r.pw2
        st.mu_prod = r.mu_prod
        return st^

    def _drop_states(mut self, h: Int):
        """Retire every optimizer state of parameter handle h."""
        var previous_count = len(self.opt_states)
        var i = previous_count - 1
        while i >= 0:  # driver-loop: over optimizer states
            if self.opt_states[i].param == h:
                var r = self.opt_states[i]
                self.retired.append(Int(r.s1))
                self.retired.append(Int(r.s2))
                self.retired.append(Int(r.s3))
                self.retired.append(Int(r.parts))
                self.retired.append(Int(r.cell))
                _ = self.opt_states.pop(i)
            i -= 1
        if len(self.opt_states) != previous_count:
            # Removal compacts the vector. Reindex only at this retirement
            # boundary, never on ordinary optimizer steps or tape resets.
            for j in range(len(self.opt_state_indices)):  # driver-loop: over optimizer index metadata after retirement
                self.opt_state_indices[j].clear()
            for j in range(len(self.opt_states)):  # driver-loop: over surviving optimizer state metadata after retirement
                var oi = self.opt_states[j].opt
                self.opt_state_indices[oi][self.opt_states[j].param] = j

    def step(mut self, o: Int, hs: List[Int]) raises:
        """One update of each parameter in `hs` by optimizer `o`, in place,
        from the last backward's gradients: per parameter ONE OP_OPT launch
        (autograd/optim.mojo step_lr; no clip, no read-back, no sync) at the
        schedule's current learning rate and the parameter's next step
        count. Every parameter is checked before any is updated."""
        var oi = self._opt_index(o)
        if self.wide_live > 0:  # lane w1456: the update kernels are float32's (one Int compare a step)
            for k in range(len(hs)):  # driver-loop: over the stepped parameters, in a session that holds a float64 tensor
                self._refuse_wide(hs[k], "an optimizer's step")
        if not self.tape.is_recording():
            raise Error("ops: step needs a recording session (Session(record=True))")
        if len(hs) < 1:
            raise Error("ops: step takes at least one parameter")
        if len(self.sparse_tables) > 0:
            self._refuse_sparse(oi, hs)
        if self.opts[oi].pg >= 0:
            self._pg_step(oi, hs)  # nn-blocks-pg: a grouped optimizer
            return
        var slots = List[Int](capacity=len(hs))
        var grads = List[FP](capacity=len(hs))
        var seen = Dict[Int, Int]()
        for i in range(len(hs)):  # driver-loop: over the step's parameters
            var slot = self._param_slot(hs[i], "step")
            if slot in seen:
                raise Error("ops: step lists a parameter twice")
            seen[slot] = i
            slots.append(slot)
            grads.append(self.tape.gradient(self.tensors[slot]))
        var cfg = self.opts[oi].cfg
        var lr = self.learning_rate(o)
        if optimizer_clips(cfg):
            # Lane fx-ops-session-blocks: clip_grad_norm over ALL the listed
            # tensors (autograd/optim.mojo "clip_grad_norm_, ONE ORDER":
            # two launches a tensor, the total and the coefficient in the
            # first tensor's cell, no read-back) and clip_grad_value, then
            # one update launch a tensor.
            var sis = List[Int](capacity=len(slots))
            for i in range(len(slots)):  # driver-loop: over the step's parameters
                sis.append(self._state_of(oi, hs[i], self.rows[slots[i]] * self.cols[slots[i]]))
            var cell = self.opt_states[sis[0]].cell
            if cfg.clip_global:
                for i in range(len(slots)):  # driver-loop: over the step's parameters (the norm's fold order)
                    var sv = self._state_view(sis[i])
                    clip_norm_accumulate(self.ex, cfg, sv, grads[i], self.rows[slots[i]] * self.cols[slots[i]],
                                         cell, i, len(slots))
            for i in range(len(slots)):  # driver-loop: over the step's parameters
                var cslot = slots[i]
                var ct = self.opt_states[sis[i]].t + 1
                var cst = self._state_view(sis[i])
                step_lr_clipped(self.ex, cfg, cst, FP(unsafe_from_address=self.owned[cslot]), grads[i],
                                self.rows[cslot] * self.cols[cslot], ct, lr, cell)
                self.steps_forget(self.owned[cslot])  # the weights moved: a step op re-checks them
                self.opt_states[sis[i]].t = ct
                self.opt_states[sis[i]].pw1 = cst.pw1
                self.opt_states[sis[i]].pw2 = cst.pw2
                self.opt_states[sis[i]].mu_prod = cst.mu_prod
            self._mark_step(slots^)
            return
        for i in range(len(slots)):  # driver-loop: over the step's parameters
            var slot = slots[i]
            var n = self.rows[slot] * self.cols[slot]
            var si = self._state_of(oi, hs[i], n)
            var t = self.opt_states[si].t + 1
            var st = self._state_view(si)
            step_lr(self.ex, cfg, st, FP(unsafe_from_address=self.owned[slot]), grads[i], n, t, lr)
            self.steps_forget(self.owned[slot])  # the weights moved: a step op re-checks them
            self.opt_states[si].t = t
            self.opt_states[si].pw1 = st.pw1
            self.opt_states[si].pw2 = st.pw2
            self.opt_states[si].mu_prod = st.mu_prod
        self._mark_step(slots^)

    def _mark_step(mut self, var slots: List[Int]):
        """The parameters in `slots` were just written in place (lane w1059: `step_marks`): the graph's length beside
        the list the caller built and has no more use for, moved, not copied. Once per step for all its parameters;
        the graph is not walked. (A captured program's fit writes parameters in place too, in a session that records
        nothing: Program.fit refuses a recording one, so no graph is there to tell.)"""
        self.step_marks.append(_StepMark(len(self.tape._nodes), slots^))

    @always_inline
    def _settle_steps(mut self) raises:
        """`_settle_marked` when a step was marked: the one length test stands at each caller (every `op`, read-back
        and backward), so a session that made no step since its graph was last used makes no call for it."""
        if len(self.step_marks) != 0:
            self._settle_marked()

    def _settle_marked(mut self) raises:
        """Tell the tape of the steps marked since it was last told (`Tape.written_by_steps`: one walk over the graph's
        nodes for every parameter of every mark), so that a backward that needs the old words is refused and a
        parameter's view reads the new ones (`Tape.refresh_views`). One length test for a graph that is differentiated,
        stepped and reset, the ordinary training step. Called on the session's own tape by whatever uses the graph
        again: `op` (audit w1059a: a view read densely before the step gave its old words to the operations after it),
        the read-backs, each backward entry, and `free` of a parameter. Not by `_op_run`, which a program, a scan and a
        checkpointed segment run on a scratch tape inside one of those."""
        if len(self.step_marks) == 0:
            return
        var leaves = List[Int]()
        var lengths = List[Int]()
        for m in range(len(self.step_marks)):  # driver-loop: over the steps since the last use of the graph
            var length = self.step_marks[m].length
            for i in range(len(self.step_marks[m].slots)):  # driver-loop: over one step's parameters
                leaves.append(self.tensors[self.step_marks[m].slots[i]]._index)
                lengths.append(length)
        self.step_marks.clear()
        var views = self.tape.written_by_steps(leaves, lengths)
        if len(views) == 0:
            return
        var live = List[Int]()
        for slot in range(len(self.live)):  # driver-loop: over session handles
            if self.live[slot]:
                live.append(self.tensors[slot]._index)
        self.tape.refresh_views(self.ex, views, live)

    def _refuse_sparse(self, oi: Int, hs: List[Int]) raises:
        """`optimizer_refuse_sparse` (autograd/optim.mojo: torch.optim's rule)
        for every stepped parameter that an embedding(sparse=True) of the
        graph read. Before any parameter is updated."""
        for i in range(len(hs)):  # driver-loop: over the step's parameters
            if hs[i] not in self.sparse_tables:
                continue
            optimizer_refuse_sparse(self.opts[self._sparse_member(oi, hs[i], "step")].cfg)

    def _note_sparse(mut self, hs: List[Int], read_at: List[Int]) raises:
        """Audit w1051a: the operands of a recorded checkpointed node (of a
        segment, or of a scan with checkpoint_every) that its embeddings read
        with sparse=True, for `step` (`sparse_tables`): their embedding runs
        on another tape, on handles of its own. None for most nodes."""
        for q in range(len(read_at)):  # driver-loop: over the node's sparse tables
            if self.owned[self._slot(hs[read_at[q]])] != 0 and hs[read_at[q]] not in self.sparse_tables:
                self.sparse_tables.append(hs[read_at[q]])

    def _sparse_member(self, oi: Int, h: Int, what: String) raises -> Int:
        """The optimizer that steps parameter h: oi, or h's group's member of a grouped one."""
        return self._pg_member(oi, h, what) if self.opts[oi].pg >= 0 else oi

    def refuse_sparse_program(self, p: OpsProgram, oi: Int, trainable: List[Bool], what: String) raises:
        """Lane w1051: `optimizer_refuse_sparse` for every trained table of a
        captured program that one of its embeddings reads with sparse=True
        (autograd/program.mojo `program_sparse_tables`), at the admission of
        a fit, a distribution or a partition: before anything is trained.
        A table read inside a checkpointed segment or a scan's cell counts
        (audit w1051a): such a node's description is decoded for it, once an
        admission (neither holds another such node)."""
        var tables = program_sparse_tables(p)
        for k in range(p.n_nodes()):  # driver-loop: over captured operations
            var code = p.code[k]
            if code != OPS_CHECKPOINT and code != OPS_SCAN and code != OPS_SCAN_CKPT:
                continue
            var ints = List[Int]()
            for q in range(p.i_at[k], p.i_at[k + 1]):  # driver-loop: over one node's description words
                ints.append(p.ints[q])
            var fs = List[Float32]()
            for q in range(p.f_at[k], p.f_at[k + 1]):  # driver-loop: over one node's description words
                fs.append(p.fs[q])
            var read_at = List[Int]()
            if code == OPS_CHECKPOINT:
                var sg = ckpt_decode(ints, fs)
                read_at = sg.sparse.copy()
            else:
                var sc = scan_decode(ints, fs)
                read_at = sc.sparse.copy()
            for q in range(len(read_at)):  # driver-loop: over the node's sparse tables
                var rf = p.args[p.a_at[k] + read_at[q]]
                if rf < 0:
                    tables[-rf - 1] = True
        for j in range(len(tables)):  # driver-loop: over program parameters
            if tables[j] and trainable[j]:
                optimizer_refuse_sparse(self.opts[self._sparse_member(oi, p.params[j], what)].cfg)

    def _snapshot(mut self, src: FP, slot: Int) raises -> Int:
        """A copy of a state buffer shaped as parameter `slot`, as a new
        tensor (valid until reset)."""
        var r = self.rows[slot]
        var c = self.cols[slot]
        var dst = self.tape.reserve(self.ex, r * c)
        var a = Args()
        a.p0 = src
        a.p1 = dst
        self.ex.launch[OP_COPY](a, r * c)
        return self._constant(dst, r, c, 0)

    def optimizer_state(mut self, o: Int, h: Int) raises -> Tuple[Int, Float32, Float32, Float32, Int, Int, Int]:
        """Existing native tuple API, packed from the canonical typed snapshot."""
        var state = self.optimizer_state_value(o, h)
        return (state.step, state.beta1_power, state.beta2_power, state.mu_product,
                state.first, state.second, state.third)

    def optimizer_state_value(mut self, o: Int, h: Int) raises -> OpsOptimizerStateValue:
        """(step count, beta1^t, beta2^t, NAdam's mu product, then one
        handle per state buffer: a copy of each buffer the kind uses, valid
        until reset, and 0 for one it does not use). A parameter never
        stepped reads step 0 and zero buffers."""
        var oi = self._opt_index(o)
        if self.opts[oi].pg >= 0:
            # nn-blocks-pg: the parameter's group member keeps its state
            oi = self._pg_member(oi, h, "optimizer_state")
        var slot = self._state_param_slot(h, "optimizer_state")
        var si = self._state_of(oi, h, self.rows[slot] * self.cols[slot])
        var r = self.opt_states[si]
        var used = optimizer_slots(self.opts[oi].cfg)
        var h1 = 0
        var h2 = 0
        var h3 = 0
        if used[0]:
            h1 = self._snapshot(r.s1, slot)
        if used[1]:
            h2 = self._snapshot(r.s2, slot)
        if used[2]:
            h3 = self._snapshot(r.s3, slot)
        return OpsOptimizerStateValue(self.opts[oi].cfg.kind, r.t, r.pw1, r.pw2, r.mu_prod, h1, h2, h3)

    def load_optimizer_state(mut self, o: Int, h: Int, ints: List[Int], fs: List[Float32]) raises:
        """Set (optimizer o, parameter h)'s state: ints = [step count, then
        one tensor handle per state buffer (0 for a buffer the kind does
        not use)], fs = [beta1^t, beta2^t, NAdam's mu product], the words
        `optimizer_state` returns. Each buffer is copied on the executor."""
        self.load_optimizer_state(o, h, ops_optimizer_restore_request(ints, fs))

    def load_optimizer_state(mut self, o: Int, h: Int, state: OpsOptimizerRestoreRequest) raises:
        """Restore typed scalar state and borrowed tensor handles on the executor."""
        if state.step < 0:
            raise Error("ops: the optimizer state's step count must be >= 0")
        var oi = self._opt_index(o)
        if self.opts[oi].pg >= 0:
            # nn-blocks-pg: the parameter's group member keeps its state
            oi = self._pg_member(oi, h, "load_optimizer_state")
        var slot = self._state_param_slot(h, "load_optimizer_state")
        var n = self.rows[slot] * self.cols[slot]
        var si = self._state_of(oi, h, n)
        var r = self.opt_states[si]
        var u = optimizer_slots(self.opts[oi].cfg)
        var used = List[Bool]()
        used.append(u[0])
        used.append(u[1])
        used.append(u[2])
        var dsts = List[FP]()
        dsts.append(r.s1)
        dsts.append(r.s2)
        dsts.append(r.s3)
        # every handle checked before any copy
        var srcs = List[FP]()
        for k in range(3):  # driver-loop: over the three state buffers
            var hk = state.first if k == 0 else (state.second if k == 1 else state.third)
            if not used[k]:
                if hk != 0:
                    raise Error("ops: this optimizer keeps no state buffer " + String(k + 1))
                srcs.append(r.s1)
                continue
            if hk == 0:
                raise Error("ops: the optimizer state lacks state buffer " + String(k + 1))
            var ks = self._slot(hk)
            if self.rows[ks] != self.rows[slot] or self.cols[ks] != self.cols[slot]:
                raise Error("ops: an optimizer state buffer must have its parameter's shape")
            var src_t = self.tensors[ks]
            srcs.append(self.tape.value_of(self.ex, src_t))
        for k in range(3):  # driver-loop: over the three state buffers
            if used[k]:
                var a = Args()
                a.p0 = srcs[k]
                a.p1 = dsts[k]
                self.ex.launch[OP_COPY](a, n)
        self.opt_states[si].t = state.step
        self.opt_states[si].pw1 = state.beta1_power
        self.opt_states[si].pw2 = state.beta2_power
        self.opt_states[si].mu_prod = state.mu_product

    # ------------------------------------------------------------ operations
    def _constant(mut self, values: FP, rows: Int, cols: Int, index_rows: Int, integer_words: Bool = False) raises -> Int:
        var t = self.tape.variable(self.ex, values, rows, cols, False)
        var h = self._add(t, 0, False, index_rows)
        self.int_words[self._slot(h)] = integer_words
        return h

    def _result_int_words(self, code: Int, hs: List[Int], ints: List[Int]) raises -> Bool:
        # What the operation declares of its result (autograd/op_declared.mojo `op_result_ints`), with its inputs' own kinds.
        # An integer and a floating-point operand together give a floating-point result (torch's promotion; the op
        # converted the integers), so concat and where hold integers only when all do.
        var said = op_result_ints(code, ints[2] if code == OPS_ARGMAX else 0)
        if said <= OPR_INTS:
            return said == OPR_INTS
        if said == OPR_AS_FIRST:
            return self.int_words[self._slot(hs[0])]
        if said == OPR_AS_LAST_TWO:
            return self.int_words[self._slot(hs[1])] and self.int_words[self._slot(hs[2])]
        for k in range(len(hs)):  # driver-loop: over concatenated value kinds (OPR_AS_ALL)
            if not self.int_words[self._slot(hs[k])]:
                return False
        return len(hs) > 0

    def op(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        """Run operation `code` on the tensors `hs` with integer and float
        arguments; returns the new tensor's handle. An inference session
        logs the call (autograd/program.mojo OpsLog) for `capture`."""
        self._settle_steps()  # (one length test; a step since the graph was last used is told to it first)
        var h = self._op_run(code, hs, ints, fs)
        if not self.tape.is_recording():
            self.oplog.add(code, hs, ints, fs, h)
        return h

    def op_literal(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], value: Float64) raises -> Int:
        """`op` of an operation whose last float argument is `value` rounded: a program captured from the log keeps
        the number itself where float32 does not hold it (autograd/program_literals.mojo)."""
        var h = self.op(code, hs, ints, fs)
        if not self.tape.is_recording():
            self.oplog.keep_literal(value)
        return h

    def _op_run[nested: Bool = False](mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        """`op` without the log: the eager call and a program's replay (`nested`: a custom operation's own
        nodes, `_op_run_tensors[nested]`)."""
        # Move capacity into the call, so the native operation can mutate self
        # without borrowing session-owned operand storage. Resolve every handle
        # afresh; only allocation capacity survives success or failure.
        # (audit w1251a: a NESTED call runs while the outer one holds `op_tensors`' capacity, so it found an empty list
        # and allocated at its first operand; it has its own, `nested_tensors`. A compile-time choice: the eager call and
        # a program's replay run the statements they ran.)
        var x = List[Tensor]()
        comptime if nested:
            swap(x, self.nested_tensors)
        else:
            swap(x, self.op_tensors)
        try:
            for i in range(len(hs)):  # small-loop(hs: an op's input handles, three or a concat's list): handle lookup, no data
                # lane w1463: `tensor`'s statements (`_slot`'s one test, then the slot's tensor), written out so that
                # the test's FAILING side is the float64 width's: an operand that is no ordinary live tensor (a float64
                # tensor, an answer of a float64 call, or no tensor at all) sends the whole operation to
                # `_op_run_wide`. Nothing else of the width is asked per operation (`_slot`'s note)
                if not self._plain(hs[i]):
                    return self._op_run_wide[nested](code, hs, ints, fs)
                x.append(self.tensors[(hs[i] & _SLOT_MASK) - 1])
            return self._op_run_tensors[nested](code, hs, ints, fs, x)
        finally:
            x.clear()
            comptime if nested:
                swap(x, self.nested_tensors)
            else:
                swap(x, self.op_tensors)

    def _op_run_wide[nested: Bool = False](
        mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32]
    ) raises -> Int:
        """Lane w1463: `_op_run` of an operation one of whose operands is no ordinary live handle (`_slot`'s note): the
        failing side of the one test `_op_run` makes an operand. Every handle is resolved afresh (one that is no
        tensor is refused as it was). THE FLOAT64 WIDTH OF A SESSION OPERATION, whole:
          an operand holds float64 numbers   taken by the wide operation, by a function node (which lends it as the
                                             float64 array it is), by a function's further output and by a copy
                                             (its words moved); every other operation is refused in words
                                             (`_wide_admit`, lane w1456's, which stood at the head of every operation)
          an answer of a float64 call        that holds float32 numbers or ids (its handle is tagged so that this
                                             function sees the call's further outputs): an ordinary operand of every
                                             operation
        A call of the library and one more output of one go through their float64 instances (`wide` True: they ask the
        operands' marks and answer float64 fields as float64 tensors); everything else through the operation runner
        this instance of `_op_run` would have entered, whose statements hold no test of the width. It owns its operand
        list (a float64 operation is not the path whose allocation capacity the session keeps)."""
        var x = List[Tensor](capacity=len(hs))
        for i in range(len(hs)):  # small-loop(an operation's operands)
            x.append(self.tensors[self._slot(hs[i])])
        var holds_wide = self._wide_admit(code, hs)
        if code == OPS_FUNCTION:
            return self._function_node[nested, True](hs, ints, fs, x)
        if code == OPS_FUNCTION_OUTPUT:
            return self._function_output[nested, True](hs, ints, fs, x)
        if holds_wide and code == OPS_COPY:
            if len(hs) != 1 or len(ints) != 0 or len(fs) != 0:
                raise Error("ValueError: ops: copy takes one tensor and no arguments")
            # the copy of a float64 tensor is one: its words moved as they are, its gradient the upstream itself
            return self._wide_copy(x[0], self.shapes[self._slot(hs[0])].copy())
        return self._op_run_tensors[nested](code, hs, ints, fs, x)

    def _op_run_tensors[nested: Bool = False](
        mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]
    ) raises -> Int:
        """Execute with this call's freshly checked native tensor references.
        `nested` (nn-blocks-zerocost): True for a scan cell's nodes (`_scan_call`) and a custom operation's
        forward and backward nodes (`_program_op[nested=True]`), whose instance has no OPS_SCAN and no
        OPS_CUSTOM_VJP branch, so `_scan`, `_cbw_forward` and `_cbw_apply` never reach themselves (AGENTS.md
        part 6)."""
        var n = len(x)
        var ni = len(ints)
        var nf = len(fs)
        var t: Tensor
        # (lane w1463: lane w1456 asked here, once an operation, whether the session held a float64 tensor. An
        # operation with such an operand never comes here unadmitted: `_op_run` and `_scan_call` send it to
        # `_op_run_wide` on the failing side of the handle test they already made)
        if is_block_step(code):
            # Lane x1: the step-op table (autograd/block_step_ops.mojo), one
            # branch for all its codes.
            return self._block_step(code, hs, ints, fs, x)
        if is_generation_op(code):
            # Lane x45c: the token pick and the decode condition, one branch.
            return self._generation_op(code, hs, ints, fs, x)
        if code == OPS_LINEAR15:
            # Lane fixed15-decode: the decode program's fixed15_v1 head.
            return self._linear15(hs, ints, fs, x)
        if code == OPS_LM_HEAD_V2:
            # Lane m2-neural-leftovers: the chunked LM head (loss without
            # the logits), one custom node (autograd/lm_head_v2_op.mojo).
            return self._lm_head_v2(hs, ints, fs, x)
        if code == OPS_SMALL_MLP:
            # Lane r1-restore-measured-winners: the small MLP's tuned forward
            # and hand backward, one custom node (autograd/small_mlp_op.mojo).
            return self._small_mlp(hs, ints, fs, x)
        if code == OPS_CNN_CONV_BLOCK:
            # Lane r1-restore-measured-winners: CNNClassifier's hand-tuned
            # conv block, one custom node (autograd/cnn_block_op.mojo).
            return self._cnn_conv_block(hs, ints, fs, x)
        if code == OPS_CNN_LINEAR:
            return self._cnn_linear(hs, ints, fs, x)
        if code == OPS_RNN_SCAN:
            # Lane fx-ops-session-blocks: one recurrent layer over a sequence,
            # the recurrent trainer's own records (autograd/rules_recurrent.mojo).
            return self._rnn_scan(hs, ints, fs, x)
        if code == OPS_LM_EMBEDDING:
            # Lane r1-restore-measured-winners: the byte LM trainer's tuned
            # embedding backward, one custom node (autograd/lm_embedding_op.mojo).
            return self._lm_embedding(hs, ints, fs, x)
        if code == OPS_RMS_NORM or code == OPS_ROTARY or code == OPS_TRANSFORMER_LINEAR or code == OPS_TRANSFORMER_SOFTMAX:
            # These primitive signatures have at most two handles. Their
            # arity validation below rejects any additional operands.
            if ((n > 0 and self.int_words[self._slot(hs[0])])
                    or (n > 1 and self.int_words[self._slot(hs[1])])):
                raise Error("ValueError: transformer primitives require floating-point tensors")
        # lane w1195: a product the precision pass marked (`fast` alone, behind its define; autograd/program_half_fast.mojo).
        # No other build compiles a statement of this. None: the recorded operation runs, below, as recorded (its words are
        # read "at least", so the mark is not seen there)
        comptime if FAST_BUILD:
            from autograd.program_half_fast import HALF_PRODUCTS, half_product
            comptime if HALF_PRODUCTS:
                if ni > 0 and (code == OPS_MATMUL or code == OPS_MATMUL_N or code == OPS_LINEAR):
                    var floats = True
                    for j in range(n):  # small-loop(a product's operands: at most three)
                        if self.int_words[self._slot(hs[j])]:
                            floats = False
                    if floats:
                        var made = half_product(self.tape, self.ex, x, code, ints)
                        if made:
                            return self._add(made.value(), 0, False, 0)  # (a new slot holds float words: `_add`)
        if code == OPS_MATMUL or code == OPS_MATMUL_N:
            _need("matmul", n, 2, 0, ni, 0, nf)
            var ma = self.tape.ndim(x[0])
            var mb = self.tape.ndim(x[1])
            if ma < 1 or mb < 1:
                raise Error("ops: matmul takes tensors of at least 1 dimension (torch.matmul: a 0-dim operand is "
                            + "refused; multiply by it with mul)")
            if ma == 1 or mb == 1:
                # lane w647 (PyTorch alignment row 14): torch.matmul with a 1-D operand: a 1-D first operand is a
                # (1, n) row, a 1-D second one an (n, 1) column, and the added dim is removed from the product (a
                # dot product of two 1-D operands is 0-dim). Free views around the same product, once per call
                var sa = self.tape.shape_of(x[0])
                var sb = self.tape.shape_of(x[1])
                var va = x[0]
                var vb = x[1]
                if ma == 1:
                    var da: List[Int] = [1, sa.d[0]]
                    va = self.tape.view_nd(self.ex, x[0], rn_shape(da, "ops: matmul"))
                if mb == 1:
                    var db: List[Int] = [sb.d[0], 1]
                    vb = self.tape.view_nd(self.ex, x[1], rn_shape(db, "ops: matmul"))
                var p = self.tape.matmul(self.ex, va, vb) if (ma <= 2 and mb <= 2) else rankn_matmul(
                    self.tape, self.ex, va, vb)
                var sp = self.tape.shape_of(p)
                var dims = List[Int]()
                for k in range(sp.ndim):  # small-loop(the product's rank, at most 8): shape words, no data
                    if ma == 1 and k == sp.ndim - 2:
                        continue
                    if mb == 1 and k == sp.ndim - 1:
                        continue
                    dims.append(sp.d[k])
                t = self.tape.view_nd(self.ex, p, rn_shape(dims, "ops: matmul"))
            elif ma == 2 and mb == 2:
                t = self.tape.matmul(self.ex, x[0], x[1])
            else:
                # batched product (rank-N @ rank-2 routes to the 2-D GEMM inside)
                t = rankn_matmul(self.tape, self.ex, x[0], x[1])
        elif code == OPS_ADD:
            _need("add", n, 2, 0, ni, 0, nf)
            t = self._binary(x[0], x[1], ADD)
        elif code == OPS_SUB:
            _need("sub", n, 2, 0, ni, 0, nf)
            t = self._binary(x[0], x[1], SUBTRACT)
        elif code == OPS_MUL:
            _need("mul", n, 2, 0, ni, 0, nf)
            t = self._binary(x[0], x[1], MULTIPLY)
        elif code == OPS_DIV:
            _need("div", n, 2, 0, ni, 0, nf)
            t = self._binary(x[0], x[1], DIVIDE)
        elif code == OPS_RELU:
            _need("relu", n, 1, 0, ni, 0, nf)
            t = self.tape.relu(self.ex, x[0])
        elif code == OPS_SIGMOID:
            _need("sigmoid", n, 1, 0, ni, 0, nf)
            t = self.tape.sigmoid(self.ex, x[0])
        elif code == OPS_TANH:
            _need("tanh", n, 1, 0, ni, 0, nf)
            t = self.tape.tanh(self.ex, x[0])
        elif code == OPS_EXP:
            _need("exp", n, 1, 0, ni, 0, nf)
            t = self.tape.exp(self.ex, x[0])
        elif code == OPS_LOG:
            _need("log", n, 1, 0, ni, 0, nf)
            t = self.tape.log(self.ex, x[0])
        elif code == OPS_SQRT:
            _need("sqrt", n, 1, 0, ni, 0, nf)
            t = self.tape.sqrt(self.ex, x[0])
        elif code == OPS_SCALE:
            _need("scale", n, 1, 0, ni, 1, nf)
            t = self.tape.scale(self.ex, x[0], fs[0])
        elif code == OPS_TRANSPOSE:
            _need("transpose", n, 1, 0, ni, 0, nf)
            t = self._swap(x[0], -2, -1)
        elif code == OPS_RESHAPE:
            _need("reshape", n, 1, 2, ni, 0, nf)
            t = self.tape.reshaped(self.ex, x[0], ShapeN.matrix(ints[0], ints[1]))
        elif code == OPS_SUM:
            _need("sum", n, 1, 1, ni, 0, nf)
            # lane w1301b: AXIS 0 OF A ONE-DIMENSIONAL TENSOR IS EVERY ELEMENT, as the solvers' lowering of the same
            # record reads it (usermodel/lower.mojo `_adj_axis`, `um_lower_record_sized`) and as OPS_SUM_N reads it
            # (`_reduce_n`: every listed axis). The matrix view of a (k,) is the row (1, k), and the sum "down the
            # rows" of that row was the row itself: a session's run and a solver's evaluation of ONE saved program
            # answered differently (k numbers against one). BITS CHANGE for such a node (an answer of another shape),
            # on every column together. A node with another axis word, or of another rank, runs the statement it ran:
            # the rank is read only when the word is 0
            t = self.tape.sum(self.ex, x[0], AXIS_ALL if (ints[0] == 0 and self.tape.ndim(x[0]) == 1) else ints[0])
        elif code == OPS_MEAN:
            _need("mean", n, 1, 1, ni, 0, nf)
            t = self.tape.mean(self.ex, x[0], AXIS_ALL if (ints[0] == 0 and self.tape.ndim(x[0]) == 1) else ints[0])
        elif code == OPS_SOFTMAX:
            _need("softmax", n, 1, 0, ni, 0, nf)
            t = self.tape.softmax(self.ex, x[0])
        elif code == OPS_LOG_SOFTMAX:
            _need("log_softmax", n, 1, 0, ni, 0, nf)
            t = self.tape.log_softmax(self.ex, x[0])
        elif code == OPS_LINEAR:
            if n != 2 and n != 3:
                raise Error("ops: linear takes an input, a weight and an optional bias")
            _need("linear", 2, 2, 1, ni, 0, nf)
            var act = _activation(ints[0])
            # lane w601: an optional second word 1 = the weight is torch's (outputs, inputs) (Session.linear,
            # read through the GEMM's strides, no copy); absent or 0 = (inputs, outputs) (the importer's Gemm
            # after its one transpose at upload, scVI, the small MLP's capture); read once per call
            var out_in = ni > 1 and ints[1] == 1
            if ni > 1 and ints[1] != 0 and ints[1] != 1:
                raise Error("ops: linear's layout word is 0 (inputs, outputs) or 1 (outputs, inputs)")
            if n == 3:
                t = self.tape.linear(self.ex, x[0], x[1], Optional[Tensor](x[2]), act, weight_out_in=out_in)
            else:
                t = self.tape.linear(self.ex, x[0], x[1], None, act, weight_out_in=out_in)
            var lx = self.tape.shape_of(x[0])
            if lx.ndim > 2:
                # the last axis is the feature axis: x's leading dims + (outputs,)
                var ld = rn_dims(lx)
                ld[lx.ndim - 1] = self.tape.cols(t)
                t = rn_as_shape(self.tape, self.ex, t, rn_shape(ld, "ops: linear"))
        elif code == OPS_LAYER_NORM:
            _need("layer_norm", n, 3, 0, ni, 1, nf)
            # lane w642 (N4): an optional int word, torch's normalized_shape (Session.layer_norm), checked against the
            # last axis the body reads anyway; absent (the importer, scVI, a recorded program of before): no check
            if ni > 0:
                _normalized_shape_check("layer_norm", self.tape.cols(x[0]), ints[0])
            t = layer_norm(self.tape, self.ex, x[0], x[1], x[2], fs[0])
        elif code == OPS_RMS_NORM:
            _need("rms_norm", n, 2, 0, ni, 1, nf)
            if ni > 0:
                _normalized_shape_check("rms_norm", self.tape.cols(x[0]), ints[0])
            t = graph_rms_norm(self.tape, self.ex, x[0], x[1], fs[0])
        elif code == OPS_TRANSFORMER_SOFTMAX:
            _need("transformer_softmax", n, 1, 0, ni, 0, nf)
            t = graph_transformer_softmax(self.tape, self.ex, x[0])
        elif code == OPS_TRANSFORMER_LINEAR:
            _need("transformer_linear", n, 2, 0, ni, 0, nf)
            t = graph_transformer_linear(self.tape, self.ex, x[0], x[1])
        elif code == OPS_ROTARY:
            _need("rotary", n, 1, 2, ni, 1, nf)
            t = graph_rotary(self.tape, self.ex, x[0], ints[0], ints[1], fs[0])
        elif code == OPS_DROPOUT:
            _need("dropout", n, 1, 3, ni, 1, nf)
            t = self.tape.dropout(self.ex, x[0], fs[0], _seed(ints[0], ints[1]), ints[2])
        # TOMBSTONE: OPS_GATHER_ROWS (22, Session.gather_rows) deleted 2026-12-23 by lane w647 (PyTorch alignment, AGENTS.md
        # "No duplicates"): torch's index_select(input, 0, randperm(n)[start : start + count]) gathers the same rows
        # (tns_index_select, with a gradient; gather_rows had none); code recoverable at lane/w647-nn-join 54d8c8cd79.
        # The trainers' own OP_GATHER_ROWS kernel (autograd/data.mojo gather_rows, autograd/model.mojo) stays.
        elif code == OPS_PERMUTATION:
            _need("permutation", n, 0, 4, ni, 0, nf)
            var p_rows = ints[0]
            var p_dst = self.tape.reserve(self.ex, p_rows if p_rows > 0 else 1)
            permutation(self.ex, _seed(ints[1], ints[2]), ints[3], p_rows, p_dst)
            # lane w647 (PyTorch alignment, Session leftover b): torch.randperm returns INTEGER positions, so the
            # result indexes directly (index_select, index, gather): the permutation's float words become the
            # Session's integer dtype, int32 words (one launch, slo_codes_ids: every value a whole number below n),
            # an (n,) tensor as torch's (it was an (n, 1) float column read only by the deleted gather_rows)
            var p_ids = slo_codes_ids(self.tape, self.ex, p_dst, p_rows)
            var p_t = self.tape.variable(self.ex, p_ids, p_rows, 1, False)
            var p_flat: List[Int] = [p_rows]
            var p_h = self._add(self.tape.view_nd(self.ex, p_t, rn_shape(p_flat, "ops: randperm")), 0, False, p_rows)
            self.int_words[self._slot(p_h)] = True
            return p_h
        elif code == OPS_MSE:
            _need("mse", n, 2, 1, ni, 0, nf)
            t = mse(self.tape, self.ex, x[0], x[1], ints[0])
        elif code == OPS_MAE:
            _need("mae", n, 2, 1, ni, 0, nf)
            t = mae(self.tape, self.ex, x[0], x[1], ints[0])
        elif code == OPS_HUBER:
            _need("huber", n, 2, 1, ni, 1, nf)
            t = huber(self.tape, self.ex, x[0], x[1], fs[0], ints[0])
        elif code == OPS_BCE_LOGITS:
            _need("bce_with_logits", n, 2, 1, ni, 0, nf)
            t = binary_cross_entropy_with_logits(self.tape, self.ex, x[0], x[1], ints[0])
        elif code == OPS_CROSS_ENTROPY:
            # lane w601a: ints [reduction] (internal callers: no ignore_index, no weight) or Session.cross_entropy's
            # [reduction, ignore given, ignore_index, class weight given], handles [logits, codes, (class weight)].
            # One body, Tape.cross_entropy_classes (fused); read once per call. A code that is neither a class nor
            # ignore_index sets the session's code flag, which the next read-back checks, refusing the code by value
            # and position (the deferred code check: no launch, no wait here; 2026-12-16)
            var ce_has_ignore = ni >= 4 and ints[1] == 1
            var ce_ignore = ints[2] if ce_has_ignore else 0
            var ce_weighted = ni >= 4 and ints[3] == 1
            _need("cross_entropy", n, 3 if ce_weighted else 2, 1, ni, 0, nf)
            if ce_weighted:
                constant_operand[OPS_CROSS_ENTROPY, 2](self.tape, x[2], "cross_entropy", "weight")
            var ce_classes = self.tape.cols(x[0])
            var ce_ids = self.int_words[self._slot(hs[1])]
            if ce_ids or (ce_has_ignore and ce_ignore >= 0 and ce_ignore < ce_classes):
                # Session.ids codes (int32 words) and an ignore_index that is itself a class: the general class
                # loss (its one-hot launch reads ids and compares every code with ignore_index); the fused row
                # tests ignore_index only where a code is outside the classes, so a kept row pays nothing
                var ce_cw: Optional[Tensor] = None
                if ce_weighted:
                    ce_cw = Optional[Tensor](x[2])
                t = slo_cross_entropy_classes(self.tape, self.ex, x[0], x[1], ce_ids, ints[0], ce_has_ignore,
                                              ce_ignore, ce_cw, None, Float32(0), self._code_flag_word())
                self._code_pending(hs[1], ce_classes, ce_ignore if ce_has_ignore else SLO_NO_IGNORE, not ce_ids,
                                   "cross_entropy")
            else:
                var ce_flag = self._code_flag_word()
                var ce_w = dummy_ptr()
                if ce_weighted:
                    if self.tape.shape_of(x[2]).count() != ce_classes:
                        raise Error("ValueError: ops: cross_entropy: weight must hold one value per class ("
                                    + String(ce_classes) + "), got " + String(self.tape.shape_of(x[2]).count()))
                    ce_w = self.tape.value_of(self.ex, x[2])
                if self.tape.ndim(x[0]) != 2 or self.tape.ndim(x[1]) != 2:
                    # logits [..., classes] and codes of the leading shape: the
                    # loss's (rows, classes) and (rows, 1) views (free)
                    var ce_rows = self.tape.rows(x[0])
                    var ce_cols = self.tape.cols(x[0])
                    if self.tape.shape_of(x[1]).count() != ce_rows:
                        raise Error("ops: cross_entropy takes one class code per row of logits (a target distribution"
                                    + " of the logits' shape needs probabilities=True)")
                    var ce_z = rn_as_shape(self.tape, self.ex, x[0], ShapeN.matrix(ce_rows, ce_cols))
                    var ce_c = rn_as_shape(self.tape, self.ex, x[1], ShapeN.matrix(ce_rows, 1))
                    t = self.tape.cross_entropy_classes(self.ex, ce_z, ce_c, ints[0], ce_has_ignore, ce_ignore,
                                                        ce_weighted, ce_w, ce_flag)
                else:
                    t = self.tape.cross_entropy_classes(self.ex, x[0], x[1], ints[0], ce_has_ignore, ce_ignore,
                                                        ce_weighted, ce_w, ce_flag)
                self._code_pending(hs[1], ce_classes, ce_ignore if ce_has_ignore else SLO_NO_IGNORE, True,
                                   "cross_entropy")
                if ints[0] == REDUCTION_NONE:
                    # reduction='none': the per-position losses (rows, 1) in the logits' leading shape (a free view)
                    t = self.tape.view_nd(self.ex, t, slo_leading_shape(self.tape.shape_of(x[0])))
        elif code == OPS_DETACH:
            _need("detach", n, 1, 0, ni, 0, nf)
            t = self.tape.detach(self.ex, x[0])
        elif code == OPS_FULL:
            if n != 0 or nf < 1 or ni < 1:
                raise Error("ops: full takes a shape and a value")
            if ni == 2:
                var f_rows = ints[0]
                var f_cols = ints[1]
                if f_rows <= 0 or f_cols <= 0 or f_rows > ((1 << 60) // 4) // f_cols:
                    raise Error("ops: full needs positive dimensions")
                var f_dst = self.tape.reserve(self.ex, f_rows * f_cols)
                var fa = Args()
                fa.p0 = f_dst
                # two float arguments: an integer tensor of their sum (masked_fill, tril and triu of an ids tensor,
                # autograd/tensor_ops.mojo _scalar_like)
                var f_ids = nf == 2
                fa.f0 = _integer_word(fs) if f_ids else fs[0]
                self.ex.launch[OP_FILL](fa, f_rows * f_cols)
                return self._constant(f_dst, f_rows, f_cols, 0, f_ids)
            # any other rank: the dims, one fill, a free view of the shape
            var fn_shape = rn_shape(ints, "ops: full")
            var fn_count = fn_shape.count()
            if fn_count > (1 << 60) // 4:
                raise Error("ops: full needs positive dimensions")
            var fn_dst = self.tape.reserve(self.ex, fn_count)
            var fna = Args()
            fna.p0 = fn_dst
            fna.f0 = fs[0]
            self.ex.launch[OP_FILL](fna, fn_count)
            var fn_t = self.tape.variable(self.ex, fn_dst, fn_shape.rows(), fn_shape.cols(), False)
            t = rn_as_shape(self.tape, self.ex, fn_t, fn_shape)
        elif code == OPS_EMBEDDING:
            # lane ag-embedding-op: table[ids] (Tape.embedding). ints: the
            # caller's ids as an input descriptor (lane ag-thin-glue2: address,
            # NumPy dtype number, item size, rows, cols, row and column byte
            # strides; any integer dtype and strides, flattened row-major) and
            # padding_idx (-1 none). The ids are cast on the executor to int32
            # words (autograd/cast_ops.mojo upload_cast_i32; values outside
            # int32 saturate and the embedding's id check refuses them) in a
            # session buffer that lives with the graph: it is returned at the
            # next reset or close, like a freed upload.
            # Lane ag-program-embedding: with two tensors (table, ids) the
            # ids are a tensor of int32 words (upload_ids) and ints is
            # [padding_idx]: the same words reach the same Tape.embedding, and
            # a program records the ids as a value.
            # Lane w995: two integers more are scale_grad_by_freq and
            # sparse, two floats are [max_norm, norm_type] (torch's
            # F.embedding); a call without them carries the words it carried.
            var e_more = 1 if n == 2 else 8
            if ni > e_more + 1 and ints[e_more + 1] != 0 and self.owned[self._slot(hs[0])] != 0:
                # `step` holds the optimizer to torch's rule for its gradient. (A program's replay names its parameters
                # by handles of the replay, which own no buffer and no step takes: its fit was admitted by
                # `refuse_sparse_program`, and nothing is noted a minibatch; lane w1051)
                # (a table once, and in a recorded graph alone: an inference loop that never resets kept a word a call)
                if self.tape.is_recording() and hs[0] not in self.sparse_tables:
                    self.sparse_tables.append(hs[0])
            var e_max = fs[0] if nf >= 2 else Float32(0.0)
            var e_p = fs[1] if nf >= 2 else Float32(2.0)
            if e_max > Float32(0.0):
                if self.int_words[self._slot(hs[0])]:
                    raise Error("ValueError: embedding: max_norm renormalizes a table of real numbers; weight holds "
                                + "integers")
                self.steps_forget(self.owned[self._slot(hs[0])])  # the table's rows may move: a step op re-checks them
            if n == 2:
                _need("embedding", n, 2, 1, ni, 0, nf)
                var e_tids = self._ids_of(x[1])
                t = self.tape.embedding(self.ex, x[0], e_tids, ints[0], words=self.int_words[self._slot(hs[0])],
                                        max_norm=e_max, norm_type=e_p, freq=ni > e_more and ints[e_more] != 0)
            else:
                _need("embedding", n, 1, 8, ni, 0, nf)
                var e_src = CastIn(
                    ints[0], cast_in_kind(ints[1], ints[2], "ops: embedding ids"), ints[2],
                    ints[3], ints[4], ints[5], ints[6],
                )
                e_src.check("ops: embedding ids")
                var e_n = e_src.count()
                var e_buf = self.ex.alloc(e_n)
                self.retired.append(Int(e_buf))
                upload_cast_i32(self.ex, e_buf, e_src, "ops: embedding ids")
                var e_ids = self.tape.ids(self.ex, e_buf, e_n)
                t = self.tape.embedding(self.ex, x[0], e_ids, ints[7], words=self.int_words[self._slot(hs[0])],
                                        max_norm=e_max, norm_type=e_p, freq=ni > e_more and ints[e_more] != 0)
        elif code == OPS_COPY:
            _need("copy", n, 1, 0, ni, 0, nf)
            var cx = self._slot(hs[0])
            # (lane w1463: the copy of a float64 tensor is `_op_run_wide`'s, which never comes here; the compare lane
            # w1456 made once a copy is gone)
            var c_count = self.rows[cx] * self.cols[cx]
            var c_rows = self.rows[cx]
            var c_cols = self.cols[cx]
            var c_shape = self.shapes[cx]
            var c_dst = self.tape.reserve(self.ex, c_count)
            var ca = Args()
            ca.p0 = self.tape.value_of(self.ex, x[0])
            ca.p1 = c_dst
            self.ex.launch[OP_COPY](ca, c_count)
            if self.tape.is_recording() and self.tape.requires_grad(x[0]):
                # torch.clone: the gradient flows back to x unchanged. The copied words are recorded as a reshape to x's
                # own shape over storage of their own (`Tape.reshaped`'s copy): its backward is the upstream gradient
                # itself, no arithmetic on the words either way
                t = self.tape._record_nd(self.ex, c_dst, c_shape, RESHAPE, [x[0]], Args())
            elif c_shape.ndim == 2:
                return self._constant(c_dst, c_rows, c_cols, 0, self.int_words[cx])
            else:
                var c_t = self.tape.variable(self.ex, c_dst, c_rows, c_cols, False)
                t = rn_as_shape(self.tape, self.ex, c_t, c_shape)
        elif code == OPS_RESHAPE_N:
            t = self._reshape_n(x, ints)
        elif code == OPS_PERMUTE:
            if n != 1 or ni < 1:
                raise Error("ops: permute takes one tensor and its axes")
            if ints[0] == 0:
                var p_axes = List[Int](capacity=ni - 1)
                for k in range(1, ni):  # small-loop(ni: at most 8 axes): argument parsing, no data
                    p_axes.append(ints[k])
                var p_nd = self.tape.ndim(x[0])
                t = self.tape.permute(self.ex, x[0], rn_check_permutation(p_axes, p_nd, "ops: permute"))
            else:
                _need("transpose", n, 1, 3, ni, 0, nf)
                t = self._swap(x[0], ints[1], ints[2])
        elif code == OPS_SUM_N or code == OPS_MEAN_N:
            if n != 1 or ni < 1:
                raise Error("ops: sum and mean take one tensor, keepdims and the axes")
            t = self._reduce_n(x[0], ints, code == OPS_MEAN_N, False)
        elif code == OPS_MAX:
            if n != 1 or ni < 1:
                raise Error("ops: max takes one tensor, keepdims and the axes")
            t = self._reduce_n(x[0], ints, False, True)
        elif code == OPS_CONCAT:
            _need("concat", 1, 1, 1, ni, 0, nf)
            if n < 1:
                raise Error("ops: concat takes at least one tensor")
            var cat_ids = 0
            for k in range(n):  # driver-loop: over concatenated value kinds
                cat_ids += Int(self.int_words[self._slot(hs[k])])
            if cat_ids > 0 and cat_ids < n:
                # torch.cat's type promotion: an integer tensor among floating-point ones is read as its values
                var cat = List[Tensor](capacity=n)
                for k in range(n):  # driver-loop: over concatenated value kinds
                    cat.append(self._ids_as_values(x[k]) if self.int_words[self._slot(hs[k])] else x[k])
                t = self._concat(cat, ints[0])
            else:
                t = self._concat(x, ints[0])
        elif code == OPS_NARROW:
            if n != 1 or ni < 4:
                raise Error("ops: split takes one tensor, the axis, the piece and the sizes or sections")
            t = self._piece(x[0], ints)
        elif code == OPS_TAKE:
            # lane ag-rankn-python: x's slices at integer ids along an axis
            # (plan 2.6). The ids arrive as embedding's do: an input
            # descriptor cast on the executor to int32 words in a session
            # buffer returned at the next reset or close. With two tensors
            # (x, ids; lane ag-program-embedding) the ids are a tensor of
            # int32 words and ints is [axis], as embedding's.
            if n == 2:
                _need("take", n, 2, 1, ni, 0, nf)
                var k_tids = self._ids_of(x[1])
                var kt_nd = self.tape.ndim(x[0])
                var kt_axis = rn_normalize_axis(ints[0], kt_nd if kt_nd > 0 else 1)
                t = rankn_take(self.tape, self.ex, x[0], k_tids, kt_axis, self.int_words[self._slot(hs[0])])
            else:
                _need("take", n, 1, 8, ni, 0, nf)
                var k_src = CastIn(
                    ints[0], cast_in_kind(ints[1], ints[2], "ops: take indices"), ints[2],
                    ints[3], ints[4], ints[5], ints[6],
                )
                k_src.check("ops: take indices")
                var k_n = k_src.count()
                var k_buf = self.ex.alloc(k_n)
                self.retired.append(Int(k_buf))
                upload_cast_i32(self.ex, k_buf, k_src, "ops: take indices")
                var k_ids = self.tape.ids(self.ex, k_buf, k_n)
                var k_nd = self.tape.ndim(x[0])
                var k_axis = rn_normalize_axis(ints[7], k_nd if k_nd > 0 else 1)
                t = rankn_take(self.tape, self.ex, x[0], k_ids, k_axis, self.int_words[self._slot(hs[0])])
        elif code == OPS_SOFTMAX_N or code == OPS_LOG_SOFTMAX_N:
            _need("softmax", n, 1, 1, ni, 0, nf)
            t = rn_softmax_along(self.tape, self.ex, x[0], ints[0], code == OPS_LOG_SOFTMAX_N)
        elif code == OPS_CONV2D:
            if n != 2 and n != 3:
                raise Error("ops: conv2d takes an input, a weight and an optional bias")
            _need("conv2d", 2, 2, 2, ni, 0, nf)
            if self.tape.ndim(x[0]) != 4 or self.tape.ndim(x[1]) != 4:
                raise Error("ops: conv2d takes x (N, C, H, W) and weight (out_channels, C, kh, kw)")
            if ints[0] < 1 or ints[1] < 0:
                raise Error("ops: conv2d needs stride >= 1 and padding >= 0")
            # the optional third integer: groups (1 when absent)
            var cg = ints[2] if ni > 2 else 1
            if cg < 1:
                raise Error("ops: conv2d needs groups >= 1")
            if n == 3:
                var oc = self.tape.dim(x[1], 0)
                if self.tape.shape_of(x[2]).count() != oc:
                    raise Error("ops: conv2d: the bias needs one value per output channel")
                var oc_dims = List[Int]()
                oc_dims.append(oc)
                var cb = rn_as_shape(self.tape, self.ex, x[2], rn_shape(oc_dims, "ops: conv2d"))
                t = rankn_conv2d(self.tape, self.ex, x[0], x[1], Optional[Tensor](cb), ints[0], ints[1], cg)
            else:
                t = rankn_conv2d(self.tape, self.ex, x[0], x[1], None, ints[0], ints[1], cg)
        elif code == OPS_MAXPOOL2D or code == OPS_AVGPOOL2D:
            _need("pool2d", n, 1, 2, ni, 0, nf)
            if self.tape.ndim(x[0]) != 4:
                raise Error("ops: pooling takes x (N, C, H, W)")
            if ints[0] < 1 or ints[1] < 1:
                raise Error("ops: pooling needs kernel_size >= 1 and stride >= 1")
            if code == OPS_MAXPOOL2D:
                t = rankn_max_pool2d(self.tape, self.ex, x[0], ints[0], ints[1])
            else:
                t = rankn_avg_pool2d(self.tape, self.ex, x[0], ints[0], ints[1])
        elif code >= OPS_IMP_FIRST and code <= OPS_IMP_LAST:
            # lane ag-import-kernels: the import elementwise family
            t = self._import_op(code, hs, x, ints, fs)
        # nn-blocks-scatter begin
        elif code == OPS_SCATTER_ADD:
            # [x, index (an ids tensor of src's shape), src], ints [dim] (autograd/nn_scatter.mojo)
            _need("scatter_add", n, 3, 1, ni, 0, nf)
            if self.int_words[self._slot(hs[0])] or self.int_words[self._slot(hs[2])]:
                raise Error("ValueError: ops: scatter_add: x and src must be floating-point tensors")
            var sc_slot = self._slot(hs[1])
            if not self.int_words[sc_slot]:
                raise Error("ValueError: ops: scatter_add: index must be an integer tensor made with Session.ids")
            t = nn_scatter_add(self.tape, self.ex, x[0], self.tape.value_of(self.ex, x[1]), self.shapes[sc_slot],
                               x[2], ints[0])
        elif code == OPS_SEGMENT_SUM or code == OPS_SEGMENT_MEAN or code == OPS_SEGMENT_MAX:
            # [data, segment_ids (an ids tensor, one id per row of data)], ints [num_segments]
            var sg_name = segment_op_name(code - OPS_SEGMENT_SUM)
            _need(sg_name, n, 2, 1, ni, 0, nf)
            if self.int_words[self._slot(hs[0])]:
                raise Error("ValueError: ops: " + sg_name + ": data must be a floating-point tensor")
            var sg_slot = self._slot(hs[1])
            if not self.int_words[sg_slot]:
                raise Error("ValueError: ops: " + sg_name + ": segment_ids must be an integer tensor made with Session.ids")
            t = nn_segment(self.tape, self.ex, x[0], self.tape.value_of(self.ex, x[1]), self.shapes[sg_slot].count(),
                           ints[0], code - OPS_SEGMENT_SUM)
        # nn-blocks-scatter end
        # nn-blocks-qkv begin: attention over q, k, v (reached only by codes no branch above took; nn-blocks-zerocost
        # moved it here from ahead of the primitive checks, where every later operation paid its compare)
        elif code == OPS_ATTENTION_QKV:
            return self._attention_qkv(hs, ints, fs, x)
        # nn-blocks-qkv end
        elif code == OPS_WEIGHTED_LOSS:
            # Lane rnn-parity-B: [prediction, target, weight], ints [loss code 24..28,
            # reduction], floats [delta]; reached only when weight= is given
            # (autograd/per_step_ops.mojo). nn-blocks (2026-11-25): moved from
            # mid-chain (after OPS_CROSS_ENTROPY, where every later operation paid
            # its compare) to the chain's tail, which no older operation reaches.
            _need("weighted loss", n, 3, 2, ni, 1, nf)
            if self.int_words[self._slot(hs[2])]:
                raise Error("ValueError: ops: a loss weight must be a floating-point tensor")
            var wl_flag = 0
            if ints[0] == OPS_CROSS_ENTROPY:
                # the weighted cross_entropy's codes: the unweighted form's deferred code check
                wl_flag = self._code_flag_word()
            if self.tape.is_recording() and self.tape.requires_grad(x[2]):  # lane w1097: refused in words (it was a constant)
                var wl_name: StaticString = "cross_entropy"
                if ints[0] == OPS_MSE:
                    wl_name = "mse_loss"
                elif ints[0] == OPS_MAE:
                    wl_name = "l1_loss"
                elif ints[0] == OPS_HUBER:
                    wl_name = "huber_loss"
                elif ints[0] == OPS_BCE_LOGITS:
                    wl_name = "binary_cross_entropy_with_logits"
                constant_operand[OPS_WEIGHTED_LOSS, 2](self.tape, x[2], wl_name, "weight")
            t = weighted_loss(self.tape, self.ex, x[0], x[1], x[2], ints[0], ints[1], fs[0], wl_flag)
            if ints[0] == OPS_CROSS_ENTROPY:
                self._code_pending(hs[1], self.tape.cols(x[0]), SLO_NO_IGNORE, True, "cross_entropy")
        else:
            # nn-blocks-scan / nn-blocks-cbw begin: the scan over a captured cell and a user-defined backward rule,
            # on the chain's no-match path (no other operation pays a compare for them). Both run captured nodes
            # (a cell, a custom op's programs) through the `nested` instance, which has neither branch, so no
            # function reaches itself (AGENTS.md part 6); scan cells bind their custom rules separately in _scan_cell.
            comptime if not nested:
                if code == OPS_SCAN:
                    return self._scan(hs, ints, fs)
                if code == OPS_CUSTOM_VJP:
                    return self._cbw_forward(hs, ints, fs, x)
            # nn-blocks-scan / nn-blocks-cbw end
            # session-ops begin: Sequential's layers as Session ops and the round's additions (codes 130..189), on the no-match path as well;
            # plain operations, so a scan cell or a custom operation's program (`nested`) may use them
            if code >= OPS_LAYER_FIRST and code <= OPS_LAYER_LAST:
                return self._layer_op(code, hs, ints, fs, x)
            # session-ops end
            # activation-ckpt: a checkpointed segment (autograd/nn_ckpt.mojo), after every other operation's test
            # (no existing operation pays its compare); its nodes run through the nested instance, which has no
            # checkpoint branch (ckpt_check_program refuses the nesting)
            comptime if not nested:
                if code == OPS_CHECKPOINT:
                    return self._ckpt(hs, ints, fs)
                if code == OPS_SCAN_CKPT:
                    return self._scan_ckpt_op(hs, ints, fs)
            if code == OPS_PROJECTED_LSTM:
                return self._projected_lstm(hs, ints, fs, x)
            if code == OPS_PROJECTED_LSTM_OUTPUT:
                _need("projected LSTM output", n, 3, 2, ni, 0, nf)
                if ints[1] != 0 and ints[1] != 1:
                    raise Error("ValueError: invalid projected LSTM direction")
                var view = projected_lstm_output(self.tape, self.ex, x[0], x[1], x[2], ints[0], ints[1] != 0)
                return self._add(view, 0, self.tape.requires_grad(view), 0)
            # scvi-1 begin: the special-function family (autograd/special_session.mojo), after every other test
            if code >= OPS_SPF_FIRST and code <= OPS_SPF_LAST:
                return self._special_op[nested](code, hs, ints, fs, x)
            # scvi-1 end
            # gnn-edge-1 begin: message passing with edge features (autograd/gnn_edge.mojo), after every other test
            if code >= OPS_GNN_FIRST and code <= OPS_GNN_LAST:
                return self._gnn_op(code, hs, ints, fs, x)
            # gnn-edge-1 end
            # onnx-ops-4 begin: ScatterND and non-maximum suppression, after every other test (no older operation
            # pays a compare for them)
            if code == OPS_SCATTER_ND:
                return self._scatter_nd(hs, ints, x)
            if code == OPS_NMS or code == OPS_NMS_COUNT:
                return self._nms(code, hs, ints, fs, x)
            # onnx-ops-4 end
            # fft-2 begin: the spectral family (autograd/spectral_session.mojo, 260..269), after every other test
            if code >= OPS_SPX_FIRST and code <= OPS_SPX_LAST:
                return self._spectral_op(code, hs, ints, fs, x)
            # fft-2 end
            # a pick under generation rules and beam search (codes 280..282), after every test of an older operation
            if is_ruled_generation_op(code):
                return self._ruled_generation_op(code, hs, ints, fs, x)
            # lane w877 begin: a public function as a node, and one more output of its call (autograd/function_node.mojo),
            # after every other operation's test: no existing operation pays a compare for them
            if code == OPS_FUNCTION:
                return self._function_node[nested](hs, ints, fs, x)
            if code == OPS_FUNCTION_OUTPUT:
                return self._function_output[nested](hs, ints, fs, x)
            # lane w877 end
            if code == OPS_ROW_ADJOINT:  # lane w886: held by the functions' gradient rules; after every other test
                for j in range(len(hs)):  # small-loop(two operand handles)
                    if self.int_words[self._slot(hs[j])]:
                        raise Error("ValueError: ops: the operands of this operation must be floating-point tensors")
                var gradient = row_adjoint(self.tape, self.ex, x, ints)
                return self._add(gradient, 0, False, 0)
            if code == OPS_PAIR_ADJOINT:  # lane w1026: held by the distances' gradient rules; after every other test
                for j in range(len(hs)):  # small-loop(at most five operand handles)
                    if self.int_words[self._slot(hs[j])]:
                        raise Error("ValueError: ops: the operands of this operation must be floating-point tensors")
                var folded = pair_adjoint(self.tape, self.ex, x, ints, fs)
                return self._add(folded, 0, False, 0)
            if code == OPS_WIDE:  # lane w1026: a rule's elementwise operations in float64; after every other test
                if len(ints) >= 1 and ints[0] == WIDE_FIELD:
                    return self._wide_field(hs, x)
                for j in range(len(hs)):  # small-loop(at most three operand handles)
                    if self.int_words[self._slot(hs[j])]:
                        raise Error("ValueError: ops: the operands of this operation must be floating-point tensors")
                    # lane w1456: a widening reads float32 numbers and every other kind float64 ones: the operand's
                    # mark says which it holds, where its halves would have been computed with before
                    if len(ints) >= 1 and self._is_wide(self._slot(hs[j])) == (ints[0] == WIDE_WIDEN):
                        raise Error("TypeError: ops: the wide operation " + String(ints[0]) + " takes "
                                    + (String("a float32 tensor") if ints[0] == WIDE_WIDEN
                                       else String("float64 tensors (Session.to(x, 'float64') casts one)")))
                var wide = wide_op(self.tape, self.ex, x, ints)
                # lane w1456: what the operation answers is a float64 tensor of the session (but a narrowing's, which
                # is float32): marked, so that no float32 operation reads its halves (`_wide_admit`)
                var wide_h = self._add(wide, 0, False, 0)
                if ints[0] != WIDE_NARROW:
                    wide_h = self._mark_wide(wide_h)
                return wide_h
            # lane w1176: a chain of elementwise steps as one node (autograd/op_declared.mojo OPC_CHAIN; a plan's own
            # node, which no program is captured with), after every other operation's test: none pays a compare for it.
            # Its steps run through the nested instance, which has no chain branch (AGENTS.md part 6)
            comptime if not nested:
                if code == OPS_CHAIN:
                    return self._chain(hs, ints, fs, x)
            # lane w1418: the pull of a program as one operation (autograd/program_pull.mojo; a derived program of a
            # program that calls the library holds it), after every other operation's test: none pays a compare for it.
            # The program it holds runs through `_recorded_node`, which reaches this instance by no path (AGENTS.md
            # part 6); the nested instance has no pull and says so in words
            comptime if not nested:
                if code == OPS_PROGRAM_PULL:
                    return self._pull_node[0](hs, ints, fs)
            if code == OPS_PROGRAM_PULL:
                raise Error("ValueError: ops: the derivative of a program that calls the library (program_pull) is taken "
                            + "where the program itself runs: not inside a scan's cell, a checkpointed segment, a custom "
                            + "operation or a derivative rule")
            if op_is_elementary(code):  # audit w1474a: log1p .. tan (320..324), after every other operation's test
                return self._special_op[nested](code, hs, ints, fs, x)
            raise Error("ops: unknown operation code " + String(code))
        if n >= 1 and _keeps_shape(code):
            # elementwise and row-wise ops keep x's full shape (a free view
            # when the op records only the matrix view)
            var ks = self.tape.shape_of(x[0])
            if ks.ndim != 2:
                t = rn_as_shape(self.tape, self.ex, t, ks)
        var result = self._add(t, 0, False, 0)
        self.int_words[self._slot(result)] = self._result_int_words(code, hs, ints)
        return result

    # ------------------------------------------------------------ the import family
    def _block_step(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """Block step op `code`: operands [x, weights, state, (words)]
        checked here (x float; weights an upload of floats; state and words
        declared state of the right kind), then the table's run on the
        device (lane x7b: the host arm on a host session), the result a new tensor of x's shape. The state is written
        in place. In a recording session (lanes x7, x56d) every step op is the zero-state prefill with its stages
        kept, recorded as one custom node over [x, weights] (StepOpRules differentiates it)."""
        var info = block_step_check(code, len(x), ints, fs)
        _ = info
        var recording = self.tape.is_recording()
        var bufs = List[FP](capacity=len(x))
        var counts = List[Int](capacity=len(x))
        for i in range(len(x)):  # small-loop(x: the op's three or four operands): operand checks, no data
            var slot = self._slot(hs[i])
            var buf = self.tape.value_of(self.ex, x[i])
            var kind = self._buffer_kind_of(Int(buf))
            if i == 0:
                if self.int_words[slot]:
                    raise Error("ValueError: ops: " + String(info.name) + ": x must hold floating-point values")
            elif i == 1:
                if kind == 0 or self.int_words[slot]:
                    raise Error("ValueError: ops: " + String(info.name)
                                + ": the weights must be one floating-point tensor made with upload_block (or tensor())")
            elif i == 2:
                if kind != OPS_BUFFER_STATE:
                    raise Error("ValueError: ops: " + String(info.name)
                                + ": the state must be a floating-point tensor declared state")
            elif kind != OPS_BUFFER_STATE_WORDS:
                raise Error("ValueError: ops: " + String(info.name)
                            + ": the state words must be an integer tensor declared state")
            bufs.append(buf)
            counts.append(self.shapes[slot].count())
        var sh = self.shapes[self._slot(hs[0])]
        var out = self.tape.reserve(self.ex, sh.count())
        if recording:
            # Lane x7: a recorded attention step (Program.fit's replay) is
            # the zero-state prefill with its stages kept, recorded as one
            # custom node over [x, weights]; its VJP is StepOpRules'
            # (autograd/rules_step_ops.mojo), keyed by the operands' storage.
            # Lane x56d: the Mamba steps the same way (tags 109-111).
            comptime if Self.E.IS_DEVICE:
                if code == OPS_ATTN_STEP:
                    _ = attn_step_train_run(rebind[DeviceExec](self.ex), self.steps, bufs, counts, ints, out)
                else:
                    _ = mamba_step_train_run(rebind[DeviceExec](self.ex), self.steps, code, bufs, counts, ints, fs,
                                             out)
            else:
                # lane x7b: the executor's host arm, the same zero-state
                # prefill over the host block body with its stages kept
                # (autograd/block_step_host.mojo, through Exec.step_run).
                self.ex.step_run(code, bufs, counts, ints, fs, out, True)
            var saved = Args()
            saved.p0 = bufs[1]
            saved.p1 = bufs[2]
            # Mamba-1 carries no words tensor: p2 keeps Args' placeholder (a
            # Pointer is non-nullable, so no address-0 FP)
            if len(bufs) > 3:
                saved.p2 = bufs[3]
            var rx = List[Tensor]()
            rx.append(x[0])
            rx.append(x[1])
            var rt = self.tape.custom_nd(self.ex, rx, out, sh, step_train_tag(code), saved)
            return self._add(rt, 0, self.tape.requires_grad(rt), 0)
        comptime if Self.E.IS_DEVICE:
            block_step_run(rebind[DeviceExec](self.ex), self.steps, code, bufs, counts, ints, fs, out)
        else:
            self.ex.step_run(code, bufs, counts, ints, fs, out, False)
        var t: Tensor
        if sh.ndim == 2:
            t = self.tape.variable(self.ex, out, sh.d[0], sh.d[1], False)
        else:
            t = self.tape.variable_nd(self.ex, out, sh, False)
        return self._add(t, 0, False, 0)

    def _linear15(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_LINEAR15 (lane fixed15-decode, 2026-11-25): [x (..., k),
        weights] ints [n, k] -> (..., n) under fixed15_v1, over the planes
        adopted for the weights tensor (autograd/block_step_ops.mojo
        `linear15_adopt`; the CausalLM decode program's head). Inference
        only, device only: the planes are device planes."""
        _need("linear15", len(x), 2, 2, len(ints), 0, len(fs))
        if self.tape.is_recording() and op_inference_only(OPS_LINEAR15):
            raise Error(String("ValueError: ops: linear15") + INFERENCE_ONLY_WORDS)
        var xs = self._slot(hs[0])
        var ws = self._slot(hs[1])
        if self.int_words[xs] or self.int_words[ws]:
            raise Error("ValueError: ops: linear15 takes floating-point x and weights")
        var n = ints[0]
        var k = ints[1]
        var sh = self.shapes[xs]
        var count = sh.count()
        if n < 1 or k < 1 or sh.ndim < 1 or sh.d[sh.ndim - 1] != k:
            raise Error("ValueError: ops: linear15: x must be (..., " + String(k) + ") and n positive")
        var m = count // k
        var xp = self.tape.value_of(self.ex, x[0])
        var wp = self.tape.value_of(self.ex, x[1])
        var y = self.tape.reserve(self.ex, m * n)
        comptime if Self.E.IS_DEVICE:
            linear15_run(rebind[DeviceExec](self.ex), self.steps, wp, xp, y, m, n, k)
        else:
            raise Error("ValueError: ops: linear15 runs on a GPU session (its planes are device planes)")
        var out_shape = sh
        out_shape.d[out_shape.ndim - 1] = n
        var t: Tensor
        if out_shape.ndim == 2:
            t = self.tape.variable(self.ex, y, out_shape.d[0], out_shape.d[1], False)
        else:
            t = self.tape.variable_nd(self.ex, y, out_shape, False)
        return self._add(t, 0, False, 0)

    def _lm_head_v2(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_LM_HEAD_V2: [hidden (rows x width, any rank), weight (vocab,
        width), codes (rows class values)] -> the (1, 1) mean loss. Recorded:
        one custom node over [hidden, weight] (LM_HEAD_V2_TAG, VJP in
        StepOpRules); the row statistics are tape storage until the reset."""
        # ints: none (no ignore_index, the form of before) or [ignore given, ignore_index]
        var lm_has_ignore = False
        var lm_ignore = -100
        if len(ints) == 2:
            lm_has_ignore = ints[0] == 1
            lm_ignore = ints[1]
            _need("lm_head_v2", len(x), 3, 2, len(ints), 0, len(fs))
        else:
            _need("lm_head_v2", len(x), 3, 0, len(ints), 0, len(fs))
        var hslot = self._slot(hs[0])
        var wslot = self._slot(hs[1])
        var cslot = self._slot(hs[2])
        if self.int_words[hslot] or self.int_words[wslot] or self.int_words[cslot]:
            raise Error("ValueError: ops: lm_head_v2 takes floating-point hidden, weight and class-value codes")
        var wshape = self.shapes[wslot]
        if wshape.ndim != 2:
            raise Error("ValueError: ops: lm_head_v2: the weight must be (vocab, width)")
        var vocab = wshape.d[0]
        var width = wshape.d[1]
        var count = self.shapes[hslot].count()
        if width < 1 or count % width != 0:
            raise Error("ValueError: ops: lm_head_v2: the hidden rows must have the weight's width")
        var rows = count // width
        if self.shapes[cslot].count() != rows:
            raise Error("ValueError: ops: lm_head_v2 takes one class code per hidden row")
        # lane neural-blocks-3-lm: the op's one recording (autograd/lm_head_v2_graph.mojo), shared with the
        # Sequential lm_head layer's token cross-entropy
        # 2026-12-16: the deferred code check (no launch, copy or wait): the head's codes launch flags a code that is
        # neither a token in [0, vocab) nor ignore_index and reads nothing past the vocabulary for it; the session's
        # next read-back refuses it by value and position. The masked form (an ignored row trains nothing, the mean
        # over the kept rows, autograd/lm_head_ignore.mojo, as torch) runs when the caller gives ignore_index, as the
        # trainer chooses it from what compile was asked
        var rt = graph_lm_head_v2(self.tape, self.ex, x[0], x[1], x[2], rows, vocab, width, lm_has_ignore, lm_ignore,
                                  self._code_flag_word())
        self._code_pending(hs[2], vocab, lm_ignore if lm_has_ignore else SLO_NO_IGNORE, True, "lm_head_loss")
        if not self.tape.is_recording():
            return self._add(rt, 0, False, 0)
        return self._add(rt, 0, self.tape.requires_grad(rt), 0)

    def _small_mlp(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_SMALL_MLP: [x (rows x in, any rank), w1 (hid, in), b1 (hid
        values), w2 (out, hid), b2 (out values)] -> the (rows, out) logits of
        linear(relu(linear(x, w1^T, b1)), w2^T, b2). Recorded: one custom
        node over the five operands (SMALL_MLP_TAG, VJP in StepOpRules); act,
        the backward scratch and the workspace are tape storage until the
        reset."""
        _need("small_mlp", len(x), 5, 0, len(ints), 0, len(fs))
        var slots = List[Int]()
        for i in range(5):  # small-loop(five operands): handle lookup, no data
            var sl = self._slot(hs[i])
            if self.int_words[sl]:
                raise Error("ValueError: ops: small_mlp takes floating-point operands")
            slots.append(sl)
        var s1 = self.shapes[slots[1]]
        var s3 = self.shapes[slots[3]]
        if s1.ndim != 2 or s3.ndim != 2:
            raise Error("ValueError: ops: small_mlp: the weights must be (hidden, inputs) and (outputs, hidden)")
        var hid = s1.d[0]
        var n_in = s1.d[1]
        var n_out = s3.d[0]
        if s3.d[1] != hid:
            raise Error("ValueError: ops: small_mlp: the second weight must take the hidden width")
        if self.shapes[slots[2]].count() != hid or self.shapes[slots[4]].count() != n_out:
            raise Error("ValueError: ops: small_mlp: each bias must hold one value per output of its layer")
        var count = self.shapes[slots[0]].count()
        if n_in < 1 or count % n_in != 0:
            raise Error("ValueError: ops: small_mlp: the input rows must have the first weight's width")
        var rows = count // n_in
        small_mlp_check(rows, n_in, hid, n_out)
        var recording = self.tape.is_recording()
        var ws_n = small_mlp_workspace_floats(rows, n_in, hid, n_out, recording)
        var vals = List[FP]()
        for i in range(5):  # small-loop(five operands): value pointers, no data
            vals.append(self.tape.value_of(self.ex, x[i]))
        var pre1 = self.tape.reserve(self.ex, rows * hid)
        var act = self.tape.reserve(self.ex, rows * hid)
        var pre2 = self.tape.reserve(self.ex, rows * n_out)
        var logits = self.tape.reserve(self.ex, rows * n_out)
        var ws = self.tape.reserve(self.ex, ws_n)
        var fb: List[FP] = [vals[0], vals[1], vals[2], vals[3], vals[4], pre1, act, pre2, logits, ws]
        var fd: List[Int] = [rows, n_in, hid, n_out, ws_n]
        comptime if Self.E.IS_DEVICE:
            small_mlp_forward_device(rebind[DeviceExec](self.ex), fb, fd)
        else:
            # the host arm (autograd/small_mlp_host.mojo) through the executor
            self.ex.small_mlp_host(False, fb, fd)
        if not recording:
            var t = self.tape.variable(self.ex, logits, rows, n_out, False)
            return self._add(t, 0, False, 0)
        var saved = Args()
        saved.p0 = act
        saved.p1 = self.tape.reserve(self.ex, rows * hid)
        saved.p2 = self.tape.reserve(self.ex, rows * hid)
        saved.p3 = ws
        saved.i0 = rows
        saved.i1 = n_in
        saved.i2 = hid
        saved.i3 = n_out
        saved.i4 = ws_n
        saved.i5 = 1 if self.tape.requires_grad(x[0]) else 0
        var rx = List[Tensor]()
        for i in range(5):  # small-loop(five operands): the node's parents
            rx.append(x[i])
        var rt = self.tape.custom(self.ex, rx, logits, rows, n_out, SMALL_MLP_TAG, saved)
        return self._add(rt, 0, self.tape.requires_grad(rt), 0)

    def _cnn_conv_block(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_CNN_CONV_BLOCK: [x (N, C, H, W), w (OC, C, k, k), b (1, OC)],
        ints [pad, pool (0 / 1), pool size] -> maxpool(relu(conv(x) + b))
        (stride 1), or relu(conv(x) + b) without the pool. Recorded: one
        custom node over [x, w, b] (CNN_CONV_BLOCK_TAG, VJP in StepOpRules);
        the pool winners and the saved im2col / conv output are tape storage
        until the reset (autograd/cnn_block_op.mojo)."""
        _need("cnn_conv_block", len(x), 3, 3, len(ints), 0, len(fs))
        var xslot = self._slot(hs[0])
        var wslot = self._slot(hs[1])
        var bslot = self._slot(hs[2])
        if self.int_words[xslot] or self.int_words[wslot] or self.int_words[bslot]:
            raise Error("ValueError: ops: cnn_conv_block takes floating-point inputs")
        var xs = self.shapes[xslot]
        var ws = self.shapes[wslot]
        if xs.ndim != 4 or ws.ndim != 4:
            raise Error("ValueError: ops: cnn_conv_block takes (N, C, H, W) images and an (OC, C, k, k) weight")
        var n = xs.d[0]
        var c = xs.d[1]
        var oc = ws.d[0]
        var ks = ws.d[2]
        if ws.d[1] != c or ws.d[3] != ks:
            raise Error("ValueError: ops: cnn_conv_block: the weight must be (OC, C, k, k) over the images' channels")
        if self.shapes[bslot].count() != oc:
            raise Error("ValueError: ops: cnn_conv_block takes one bias per output channel")
        var pad = ints[0]
        var pool = ints[1] != 0
        var ps = ints[2]
        if pad < 0 or (ints[1] != 0 and ints[1] != 1) or (pool and ps < 1):
            raise Error("ValueError: ops: cnn_conv_block takes ints [pad >= 0, pool 0 or 1, pool size >= 1]")
        var wd = cnn_block_words(n, c, xs.d[2], xs.d[3], oc, ks, pad, pool, ps)
        var cprm = wd[0].copy()
        var pprm = wd[1].copy()
        var od = cnn_block_out_dims(cprm, pprm, pool)
        var count = n * oc * od[0] * od[1]
        var xp = self.tape.value_of(self.ex, x[0])
        var wp = self.tape.value_of(self.ex, x[1])
        var bp = self.tape.value_of(self.ex, x[2])
        var dst = self.tape.reserve(self.ex, count)
        # the pool winners (int32 words in float storage of the same width)
        var idx = self.tape.reserve(self.ex, count if pool else 1)
        var recording = self.tape.is_recording()
        var keep = recording and cnn_block_keep(cprm, Self.E.IS_DEVICE)
        var sz = cnn_block_saved_sizes(cprm, Self.E.IS_DEVICE)
        # FP is non-nullable: without the saves, cols / yconv hold dst as a
        # placeholder that nothing reads (i10 = 0 says so), and the device
        # entry is handed address 0 ("not saved"), as before.
        var cols = dst
        var yconv = dst
        if keep:
            cols = self.tape.reserve(self.ex, sz[0])
            yconv = self.tape.reserve(self.ex, sz[1])
        comptime if Self.E.IS_DEVICE:
            # a public session: its queue is not the x_cnn entries' (BlockStepScratch). It drains its own queue
            # so the entry reads finished operands, and the entry waits (no may_defer) so that this session's next
            # op, download or reset, on its own queue, reads finished results (autograd/cnn_block_op.mojo Waits).
            var other = self.steps.cnn_other_queue
            if other:
                self.ex.sync()
            cnn_block_forward_device(
                xp, wp, bp, cprm, pprm, pool, dst, idx, Int(cols) if keep else 0, Int(yconv) if keep else 0, not other
            )
        else:
            # the host arm (autograd/cnn_block_host.mojo) through the executor
            var hcols = cols
            var hy = yconv
            var hb: List[FP] = [xp, wp, bp, dst, idx, hcols, hy]
            var hw: List[Int] = [1 if pool else 0, 1 if keep else 0]
            self.ex.cnn_op_host(CNN_HOST_BLOCK_FORWARD, hb, cprm, pprm, hw)
        var od_list: List[Int] = [n, oc, od[0], od[1]]
        var osh = rn_shape(od_list, "ops: cnn_conv_block")
        if not recording:
            var t = self.tape.variable_nd(self.ex, dst, osh, False)
            return self._add(t, 0, False, 0)
        var saved = Args()
        saved.p0 = idx
        saved.p1 = cols
        saved.p2 = yconv
        saved.i0 = n
        saved.i1 = c
        saved.i2 = xs.d[2]
        saved.i3 = xs.d[3]
        saved.i4 = oc
        saved.i5 = ks
        saved.i6 = pad
        saved.i7 = 1 if pool else 0
        saved.i8 = ps
        saved.i9 = 1 if self.tape.requires_grad(x[0]) else 0
        saved.i10 = 1 if keep else 0
        var rx = List[Tensor]()
        rx.append(x[0])
        rx.append(x[1])
        rx.append(x[2])
        var rt = self.tape.custom_nd(self.ex, rx, dst, osh, CNN_CONV_BLOCK_TAG, saved)
        return self._add(rt, 0, self.tape.requires_grad(rt), 0)

    def _cnn_linear(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_CNN_LINEAR: [h (n, d_in), w (d_out, d_in), b (1, d_out)] ->
        h w^T + b: CNNClassifier's head on the CNN's pinned GEMM plan
        (autograd/cnn_block_op.mojo). Recorded: one custom node over
        [h, w, b] (CNN_LINEAR_TAG, VJP in StepOpRules)."""
        _need("cnn_linear", len(x), 3, 0, len(ints), 0, len(fs))
        var hslot = self._slot(hs[0])
        var wslot = self._slot(hs[1])
        var bslot = self._slot(hs[2])
        if self.int_words[hslot] or self.int_words[wslot] or self.int_words[bslot]:
            raise Error("ValueError: ops: cnn_linear takes floating-point inputs")
        var wsh = self.shapes[wslot]
        if wsh.ndim != 2:
            raise Error("ValueError: ops: cnn_linear: the weight must be (outputs, inputs)")
        var d_out = wsh.d[0]
        var d_in = wsh.d[1]
        var count = self.shapes[hslot].count()
        if d_in < 1 or count % d_in != 0:
            raise Error("ValueError: ops: cnn_linear: the input rows must have the weight's width")
        if self.shapes[bslot].count() != d_out:
            raise Error("ValueError: ops: cnn_linear takes one bias per output")
        var n = count // d_in
        var hp = self.tape.value_of(self.ex, x[0])
        var wp = self.tape.value_of(self.ex, x[1])
        var bp = self.tape.value_of(self.ex, x[2])
        var dst = self.tape.reserve(self.ex, n * d_out)
        comptime if Self.E.IS_DEVICE:
            # a public session: drain its own queue first, and the entry waits for its results (as conv_block)
            var other = self.steps.cnn_other_queue
            if other:
                self.ex.sync()
            cnn_linear_forward_device(hp, wp, bp, n, d_in, d_out, dst, not other)
        else:
            var hb: List[FP] = [hp, wp, bp, dst]
            var hw: List[Int] = [n, d_in, d_out]
            self.ex.cnn_op_host(CNN_HOST_LINEAR_FORWARD, hb, List[Int32](), List[Int32](), hw)
        if not self.tape.is_recording():
            var t = self.tape.variable(self.ex, dst, n, d_out, False)
            return self._add(t, 0, False, 0)
        var saved = Args()
        saved.i0 = n
        saved.i1 = d_in
        saved.i2 = d_out
        var rx = List[Tensor]()
        rx.append(x[0])
        rx.append(x[1])
        rx.append(x[2])
        var rt = self.tape.custom(self.ex, rx, dst, n, d_out, CNN_LINEAR_TAG, saved)
        return self._add(rt, 0, self.tape.requires_grad(rt), 0)

    # scvi-1 begin
    def _special_op[nested: Bool = False](
        mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]
    ) raises -> Int:
        """Session codes 240..249 and 320..324 (autograd/special_session.mojo): lgamma, digamma, randn_like and the NB / ZINB /
        Poisson log-likelihoods. Every operand is a floating-point tensor; the result holds floats. A draw (246..248) of
        parameters that require a gradient refuses a backward that needs it (`_drawn`; lane w1097: it was a constant)."""
        for j in range(len(hs)):  # small-loop(hs: one to four operand handles): handle metadata, no data
            if self.int_words[self._slot(hs[j])]:
                raise Error("ValueError: ops: the operands of this operation must be floating-point tensors")
        var t = spf_session_op(self.tape, self.ex, code, x, ints, fs)
        var h = self._add(t, 0, False, 0)
        if op_draws(code) and self.tape.is_recording():
            for j in range(len(x)):  # small-loop(a draw's parameters: one or two)
                if self.tape.requires_grad(x[j]):
                    comptime if nested:
                        self._retire(self._slot(h))
                        raise Error(fn_cell_refusal(String("Session.") + spf_session_name(code)))
                    else:
                        return self._drawn(code, hs, x, h)
        return h

    def _drawn(mut self, code: Int, hs: List[Int], x: List[Tensor], h: Int) raises -> Int:
        """Lane w1097: draw `h` of parameters that require a gradient, in a recorded graph, as a node that refuses a backward
        which needs their gradient, in words and before any gradient is written (`_function_refuse`): a draw is no smooth
        map of its parameters. Used as a constant, or never reached by a backward, it refuses nothing. Reached by no other
        call; the node is bound once per shape per session, as a function without a rule is, and its words are made once per
        code per session (`FnNodes.draws`): a draw of a training step reads one dictionary."""
        var pi = -1
        var kept = self.fnn.draws.find(code)
        if kept:
            pi = kept.value()
        else:
            var name = String("Session.") + spf_session_name(code)
            var words = fn_node_words(name, String("{}"))
            var made = FnPlan()
            made.words = len(words)
            made.key = fn_key_of(words)
            made.name = name.copy()
            made.arguments = String("{}")
            made.n_inputs = len(hs)
            made.primary = 0
            pi = self.fnn.add(made^)
            self.fnn.draws[code] = pi
        var plan = FnPlan()
        swap(plan, self.fnn.plans[pi])
        var wrapped = h
        try:
            var t = self.tensors[self._slot(h)]
            self.fnn.enter(self.ex, t._owner, t._generation)
            wrapped = self._function_graph_bound(plan, hs, x, h, -1, 0)
            var last = len(self.fnn.refusals) - 1
            self.fnn.refusals[last].why = String(DRAW_WORDS)
        finally:
            swap(plan, self.fnn.plans[pi])
        return wrapped
    # scvi-1 end

    # gnn-edge-1 begin
    def _gnn_op(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """Session codes 300..309 (autograd/gnn_edge.mojo): nn_conv, dmpnn, mesh_block. Each operand's kind (an
        ids tensor or floats) is handed over; the operation checks every role. The result holds floats."""
        var iw = List[Bool](capacity=len(hs))
        # lane devices-gaps-b: an ids operand that is a session upload (OPS_BUFFER_UPLOAD: its words change only
        # through load_into / load_block / declare_state, which drop its entries) is keyed by its address, so its
        # check and its runs are made once for the session (GnnIndexCache); any other operand is keyed 0
        var keys = List[Int](capacity=len(hs))
        for j in range(len(hs)):  # driver-loop: over the operation's operand handles (model structure), metadata only
            var ids = self.int_words[self._slot(hs[j])]
            iw.append(ids)
            var key = 0
            if ids:
                var addr = Int(self.tape.value_of(self.ex, x[j]))
                if self._buffer_kind_of(addr) == OPS_BUFFER_UPLOAD:
                    key = addr
            keys.append(key)
        if code == OPS_GNN_DMPNN and len(ints) == 18 and ints[17] == 1 and ints[11] == 1:
            # dmpnn(batch_norm=True) in training writes its running statistics (the last two operands) in place:
            # carried state only, as Session.batch_norm
            for k in range(len(hs) - 2, len(hs)):  # small-loop(2: running mean, running var): buffer metadata
                if self._buffer_kind_of(Int(self.tape.value_of(self.ex, x[k]))) != OPS_BUFFER_STATE:
                    raise Error("ValueError: ops: dmpnn: bn_running_mean and bn_running_var are updated in place in "
                                + "training; make them with Session.state")
        var t = gnn_session_op(self.tape, self.ex, code, x, iw, ints, fs, self.gnn_cache, keys)
        return self._add(t, 0, False, 0)

    def _gnn_forget(mut self, addr: Int):
        """The ids buffer at `addr` changed or was freed: its kept edge indices go (their run buffers are freed at
        the next reset, after the graph that may still read them)."""
        self.gnn_cache.forget(addr, self.retired)
    # gnn-edge-1 end
    # onnx-ops-4 begin
    def _scatter_nd(mut self, hs: List[Int], ints: List[Int], x: List[Tensor]) raises -> Int:
        """Session code 117 (autograd/nn_scatter.mojo nn_scatter_nd): [data, indices, updates], ints [reduction
        kind]. data, indices (integer positions as float values) and updates are floating-point tensors."""
        _need("scatter_nd", len(x), 3, 1, len(ints), 0, 0)
        for j in range(3):  # small-loop(three operand handles): handle metadata, no data
            if self.int_words[self._slot(hs[j])]:
                raise Error("ValueError: ops: scatter_nd: data, indices and updates must be floating-point tensors "
                            + "(indices hold integer positions as float values)")
        var t = nn_scatter_nd(self.tape, self.ex, x[0], x[1], x[2], ints[0])
        return self._add(t, 0, False, 0)

    def _nms(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """Session codes 250 and 251 (autograd/nms.mojo): the selected indices of non-maximum suppression in the
        fixed-shape form, [boxes, scores], ints [max_output_boxes_per_class, center_point_box, score threshold
        given], floats [iou_threshold, score_threshold]; and their count, [selected indices]. Both results are
        int32 words (ids tensors). Lane onnx-ops-5: an optional fourth integer of code 250, the form, 1 returns the
        selected indices as float values (the ONNX importer's form for a block other nodes read), 0 (or absent)
        int32 words."""
        var t: Tensor
        var as_float = False
        if code == OPS_NMS:
            _need("non_max_suppression", len(x), 2, 3, len(ints), 2, len(fs))
            if self.int_words[self._slot(hs[0])] or self.int_words[self._slot(hs[1])]:
                raise Error("ValueError: ops: non_max_suppression: boxes and scores must be floating-point tensors")
            if ints[2] != 0 and ints[2] != 1:
                raise Error("ValueError: ops: non_max_suppression: the score-threshold flag must be 0 or 1")
            if len(ints) > 3:
                if ints[3] != 0 and ints[3] != 1:
                    raise Error("ValueError: ops: non_max_suppression: the form word must be 0 (int32 words) or 1 "
                                + "(float values)")
                as_float = ints[3] == 1
            t = nms_select(self.tape, self.ex, x[0], x[1], ints[0], fs[0], fs[1], ints[2] != 0, ints[1], as_float)
        else:
            _need("non_max_suppression count", len(x), 1, 0, len(ints), 0, len(fs))
            if not self.int_words[self._slot(hs[0])]:
                raise Error("ValueError: ops: non_max_suppression count: the selected indices must be the integer "
                            + "tensor non_max_suppression returns")
            t = nms_count(self.tape, self.ex, x[0])
        var result = self._add(t, 0, False, 0)
        self.int_words[self._slot(result)] = not as_float
        return result
    # onnx-ops-4 end

    # fft-2 begin
    def _spectral_op(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """Session codes 260..269 (autograd/spectral_session.mojo): fft, ifft, rfft, irfft and the AFNO2D block.
        Every operand is a floating-point tensor (complex values as a last axis of 2); the result holds floats."""
        for j in range(len(hs)):  # small-loop(hs: one to five operand handles): handle metadata, no data
            if self.int_words[self._slot(hs[j])]:
                raise Error("ValueError: ops: the operands of this operation must be floating-point tensors")
        if len(self.tape.fft_rule) == 0 and code < OPS_SPX_ADJOINT and self.tape.is_recording():
            # lane w1119: the first transform this tape records of a value that requires a gradient: its derivative's
            # numbers, the FFT family's (the adjoints' nodes, from OPS_SPX_ADJOINT on, hold their own)
            for j in range(len(x)):  # small-loop(the operands: one to five)
                if self.tape.requires_grad(x[j]):
                    self.tape.fft_rule = fn_rule_fft_words()
                    break
        var t = spx_session_op(self.tape, self.ex, code, x, ints, fs)
        return self._add(t, 0, False, 0)
    # fft-2 end

    def _projected_lstm(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        if len(ints) != 5:
            raise Error("ValueError: projected LSTM needs five option flags")
        for j in range(5):  # driver-loop: over the serialized option flags
            if ints[j] != 0 and ints[j] != 1:
                raise Error("ValueError: invalid projected LSTM option flag")
        _need("projected LSTM", len(x), 6 + ints[2] + ints[3] + ints[4], 5, len(ints), 0, len(fs))
        for j in range(len(hs)):  # driver-loop: over bound operands
            if self.int_words[self._slot(hs[j])]:
                raise Error("ValueError: projected LSTM operands must be floating-point tensors")
        var h0 = Optional[Tensor](None)
        var c0 = Optional[Tensor](None)
        var lengths = Optional[Tensor](None)
        if ints[2] != 0:
            h0 = x[6]
        if ints[3] != 0:
            c0 = x[6 + ints[2]]
        if ints[4] != 0:
            lengths = x[6 + ints[2] + ints[3]]
            var shape = self.tape.shape_of(x[0])
            if shape.ndim != 3:
                raise Error("ValueError: projected LSTM expects (steps, batch, inputs)")
            projected_lstm_check_lengths(self.tape, self.ex, lengths.value(), shape.d[1], shape.d[0])
        var result = projected_lstm(self.tape, self.ex, x[0], x[1], x[2], x[3], x[4], x[5], ints[0] == 1, h0, c0, lengths)
        var y = result[0]
        if ints[1] != 0:
            var yy = self.tape.view_nd(self.ex, y, ShapeN.matrix(self.tape.shape_of(y).count(), 1))
            var c = result[2]
            var cc = self.tape.view_nd(self.ex, c, ShapeN.matrix(self.tape.shape_of(c).count(), 1))
            y = rankn_concat(self.tape, self.ex, [yy, cc], 0)
        return self._add(y, 0, self.tape.requires_grad(y), 0)

    def _rnn_scan(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_RNN_SCAN: [x (steps * batch rows of inputs, time-major),
        weight_ih (G H, inputs), weight_hh (G H, H), bias_ih (G H values),
        bias_hh (G H values)], ints [cell, steps, batch] -> h_1..h_T as a
        (steps * batch, H) tensor, from a zero initial state. The trainer's
        layer (`rnn_scan_op`); recorded as its two custom nodes, which
        StepOpRules hands to RecurrentRules."""
        if len(ints) >= 8:
            # Lane rnn-parity-B: the layer's options (h_0, c_0, lengths, reverse, the final cell state);
            # a call without them sends three integers and runs the words below unchanged.
            return self._rnn_scan_options(hs, ints, fs, x)
        _need("rnn_scan", len(x), 5, 3, len(ints), 0, len(fs))
        for i in range(5):  # small-loop(five operands): operand kinds, no data
            if self.int_words[self._slot(hs[i])]:
                raise Error("ValueError: ops: a recurrent layer takes floating-point tensors")
            # lane w1106i: the layer reads its operands' words: a view (a permuted batch-first sequence, two directions side
            # by side) is copied once here; it ended in "a view whose values are not copied yet". One compare an operand
            self.tape.materialize(self.ex, x[i])
        var rt = rnn_scan_op(self.tape, self.ex, x[0], x[1], x[2], x[3], x[4], ints[0], ints[1], ints[2])
        return self._add(rt, 0, self.tape.requires_grad(rt), 0)

    def _rnn_scan_options(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_RNN_SCAN with options (lane rnn-parity-B): ints [cell, steps, batch, reverse, has h_0, has c_0,
        has lengths, cell state out] and, after the five operands, h_0 (B x H values), c_0 (B x H, LSTM) and
        lengths (B float32 values, each in [1, steps]) when given. h_0 / c_0 are the initial state (differentiated
        when they require a gradient, lane w642b); `lengths` zeroes each row's padded inputs (rnn_zero_padded) and the cell carries
        its state through them (rnn_scan_op); `reverse` walks time T - 1 down to 0, the output in time order.
        With `cell state out` (an LSTM) the result is ((T + 1) B, H): the T B output rows, then the final cell
        state's B rows (differentiable in a recording session: rnn_cell_last), which the caller splits (autograd/ops_block_frontend.mojo session_rnn)."""
        var cell = ints[0]
        var T = ints[1]
        var B = ints[2]
        var reverse = ints[3] != 0
        var has_h0 = ints[4] != 0
        var has_c0 = ints[5] != 0
        var has_len = ints[6] != 0
        var cell_out = ints[7] != 0
        var want = 5 + (1 if has_h0 else 0) + (1 if has_c0 else 0) + (1 if has_len else 0)
        _need("rnn_scan", len(x), want, 8, len(ints), 0, len(fs))
        for i in range(want):  # small-loop(at most eight operands): operand kinds, no data
            if self.int_words[self._slot(hs[i])]:
                raise Error("ValueError: ops: a recurrent layer takes floating-point tensors")
            self.tape.materialize(self.ex, x[i])  # (as in `_rnn_scan`: lane w1106i)
        if (has_c0 or cell_out) and cell != CELL_LSTM:
            raise Error("ValueError: ops: only an LSTM has a cell state (c_0)")
        # lane w642b (PyTorch alignment N5, defect 9; replaces lane w642's refusal): torch differentiates the initial
        # state h_0 / c_0 and the final cell state c_n, and so does this layer now. In a recording session an h_0 /
        # c_0 that requires a gradient becomes an edge of the layer's node (rules_recurrent.mojo rnn_layer, its
        # backward _initial_state_grad), and return_state's c_n a node whose gradient starts the layer's cell
        # adjoint (rnn_cell_last, the seeded dc). Read once per call (one recording read, at most two requires-grad
        # reads); a call without them records and runs what it did before.
        var recording = self.tape.is_recording()
        var H = self.tape.cols(x[2])
        var at = 5
        var h0 = Optional[FP](None)
        var c0 = Optional[FP](None)
        var h0_grad = Optional[Tensor](None)
        var c0_grad = Optional[Tensor](None)
        if has_h0:
            if self.tape.shape_of(x[at]).count() != B * H or self.tape.cols(x[at]) != H:
                raise Error("ValueError: ops: h_0 must be (batch, hidden): " + String(B) + " x " + String(H))
            h0 = Optional[FP](self.tape.value_of(self.ex, x[at]))
            if recording and self.tape.requires_grad(x[at]):
                h0_grad = Optional[Tensor](x[at])
            at += 1
        if has_c0:
            if self.tape.shape_of(x[at]).count() != B * H or self.tape.cols(x[at]) != H:
                raise Error("ValueError: ops: c_0 must be (batch, hidden): " + String(B) + " x " + String(H))
            c0 = Optional[FP](self.tape.value_of(self.ex, x[at]))
            if recording and self.tape.requires_grad(x[at]):
                c0_grad = Optional[Tensor](x[at])
            at += 1
            if not has_h0:
                # c_0 alone: the hidden state starts at zero (PyTorch's h_0 default)
                var hz = self.tape.reserve(self.ex, B * H)
                _seq_fill(self.ex, hz, B * H, Float32(0.0))
                h0 = Optional[FP](hz)
        var lens = Optional[FP](None)
        var xin = x[0]
        if has_len:
            if self.tape.shape_of(x[at]).count() != B:
                raise Error("ValueError: ops: lengths must hold one length per sequence (" + String(B) + " values)")
            var lp = self.tape.value_of(self.ex, x[at])
            lens = Optional[FP](lp)
            xin = rnn_zero_padded(self.tape, self.ex, x[0], lp, T, B)
        var c_last = Optional[FP](None)
        var dc_seed = Optional[FP](None)
        if cell_out:
            c_last = Optional[FP](self.tape.reserve(self.ex, B * H))
            if recording:
                # lane w642b: the layer's dc, kept for c_n's node (rnn_cell_last)
                dc_seed = Optional[FP](self.tape.reserve(self.ex, B * H))
        var rt = rnn_scan_op(self.tape, self.ex, xin, x[1], x[2], x[3], x[4], cell, T, B, lens, reverse, h0, c0,
                             c_last, h0_grad, c0_grad, dc_seed)
        if cell_out:
            var ct = rnn_cell_last(self.tape, self.ex, rt, c_last.value(),
                                   dc_seed.value() if dc_seed else c_last.value(), B, H)
            var parts = List[Tensor]()
            parts.append(rt)
            parts.append(ct)
            rt = rankn_concat(self.tape, self.ex, parts, 0)
        return self._add(rt, 0, self.tape.requires_grad(rt), 0)

    def _lm_embedding(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_LM_EMBEDDING: [table (vocab, width), ids (n int32 words)],
        ints [padding_idx] -> the (n, width) rows. OPS_EMBEDDING's refusals,
        forward and words; recorded as one custom node over [table]
        (LM_EMBEDDING_TAG, VJP in StepOpRules: the trainer's embedding
        backward on a device session, the executor's on the host). The VJP's
        run scratch is tape storage until the reset."""
        _need("lm_embedding", len(x), 2, 1, len(ints), 0, len(fs))
        var tslot = self._slot(hs[0])
        var islot = self._slot(hs[1])
        if self.int_words[tslot] or not self.int_words[islot]:
            raise Error("ValueError: ops: lm_embedding takes a floating-point table and int32 ids")
        var tshape = self.shapes[tslot]
        if tshape.ndim != 2:
            raise Error("ValueError: ops: lm_embedding: the table must be (vocab, width)")
        var vocab = tshape.d[0]
        var width = tshape.d[1]
        var n = self.shapes[islot].count()
        var pad = ints[0]
        embedding_refuse_shape(n, vocab, width, pad)
        var tp = self.tape.value_of(self.ex, x[0])
        var ip = self.tape.value_of(self.ex, x[1])
        var cw = embedding_check_words(n)
        var scratch_a = self.tape.reserve(self.ex, cw)
        var scratch_b = self.tape.reserve(self.ex, cw)
        embedding_refuse_ids(self.ex, ip, n, vocab, scratch_a, scratch_b)
        var y = self.tape.reserve(self.ex, n * width)
        embedding_forward_into(self.ex, tp, ip, y, n, width)
        if not self.tape.is_recording():
            var t = self.tape.variable(self.ex, y, n, width, False)
            return self._add(t, 0, False, 0)
        # Run scratch for either arm: the device's counts | run_begin | perm,
        # the host's run_begin | perm | keys (autograd/embedding_ops.mojo).
        var words = lm_embedding_scratch_words(vocab, n)
        var host_words = vocab + 1 + 2 * embedding_perm_words(AG_EMB_PLAN_SORT, n)
        if host_words > words:
            words = host_words
        var saved = Args()
        saved.p0 = ip
        saved.p1 = self.tape.reserve(self.ex, words)
        saved.i0 = n
        saved.i1 = vocab
        saved.i2 = width
        saved.i3 = pad
        var rx = List[Tensor]()
        rx.append(x[0])
        var rt = self.tape.custom(self.ex, rx, y, n, width, LM_EMBEDDING_TAG, saved)
        return self._add(rt, 0, self.tape.requires_grad(rt), 0)

    # nn-blocks-qkv begin
    # session-ops begin: Sequential's layers as Session ops (autograd/session_layer_rules.mojo has the codes)
    def _layer_op(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """Session codes OPS_LAYER_FIRST..OPS_LAYER_LAST: the family's method records the SAME tape nodes as the
        Sequential layer (its forward function), and a recording session notes that its graph now holds a layer
        node, so its backward differentiates with LayerRules (tested once per backward call)."""
        var t: Tensor
        if code < OPS_LAYER_POOL_FIRST:
            t = self._layer_conv(code, hs, ints, fs, x)
        elif code < OPS_LAYER_RESIZE_FIRST:
            t = self._layer_pool(code, hs, ints, fs, x)
        elif code < OPS_LAYER_REST_FIRST:
            t = self._layer_resize(code, hs, ints, fs, x)
        elif code < OPS_LAYER_EXTRA_FIRST:
            t = self._layer_rest(code, hs, ints, fs, x)
        else:
            t = self._layer_extra(code, hs, ints, fs, x)
        if self.tape.is_recording():
            self.layer_nodes = True
        var result = self._add(t, 0, False, 0)
        # session-ops-extra: topk's indices are int32 words (an ids tensor); every other layer op returns floats
        self.int_words[self._slot(result)] = session_ops_extra_int_result(code) or code == OPS_POOL_INDICES
        return result

    # session-ops-conv begin: codes 130..139 (sub-lane session-ops-conv replaces this body)
    def _layer_conv(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Tensor:
        """The convolutions (autograd/session_ops_conv.mojo): conv1d, conv2d with dilation or per-axis words,
        conv3d, conv_transpose1d / 2d, each the forward function Sequential's layer calls (its node, its bits).
        ints: the words the door resolved (that file's header); no float arguments."""
        if len(fs) != 0:
            raise Error("ValueError: ops: " + session_conv_name(code) + " takes no float arguments")
        for i in range(len(hs)):  # small-loop(hs: x, weight and an optional bias): admission, no data
            if self.int_words[self._slot(hs[i])]:
                raise Error("TypeError: ops: " + session_conv_name(code)
                            + ": x, weight and bias must be floating-point tensors, not Session.ids tensors")
        return session_conv_forward(self.tape, self.ex, code, ints, x)
    # session-ops-conv end


    # session-ops-pool begin: codes 140..149 (sub-lane session-ops-pool replaces this body)
    def _layer_pool(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Tensor:
        """The pools (autograd/session_ops_pool.mojo): 1-D, 2-D with PyTorch's options, 3-D max / avg, adaptive
        avg 1-D / 2-D / 3-D and adaptive max 1-D / 2-D, each through the forward function Sequential's layer calls.
        x [input]; ints pool_int_count(code) words (the ops door writes them)."""
        if code > OPS_POOL_LAST:
            raise Error("ops: unknown operation code " + String(code))
        if code == OPS_POOL_INDICES:
            # return_indices: [input], ints [the max pool's code, its words]
            if len(ints) < 1 or len(x) != 1 or len(fs) != 0:
                raise Error("ValueError: ops: return_indices takes one input and the max pool's code and words")
            var inner = ints[0]
            if inner != OPS_POOL_MAX1D and inner != OPS_POOL_MAX2D and inner != OPS_POOL_MAX3D and inner != OPS_POOL_ADAPTIVE_MAX:
                raise Error("ValueError: ops: return_indices: pool code " + String(inner) + " is not a max pool")
            if len(ints) != 1 + pool_int_count(inner):
                raise Error("ValueError: ops: return_indices: the max pool takes " + String(pool_int_count(inner))
                            + " words, got " + String(len(ints) - 1))
            if self.int_words[self._slot(hs[0])]:
                raise Error("ValueError: ops: return_indices: x must be a floating-point tensor")
            return session_pool_indices(self.tape, self.ex, x[0], ints)
        var what = pool_op_name(code, ints)
        _need(what, len(x), 1, pool_int_count(code), len(ints), 0, len(fs))
        if self.int_words[self._slot(hs[0])]:
            raise Error("ValueError: ops: " + what + ": x must be a floating-point tensor")
        return session_pool(self.tape, self.ex, code, x[0], ints)
    # session-ops-pool end


    # session-ops-resize begin: codes 150..159 (sub-lane session-ops-resize replaces this body)
    def _layer_resize(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Tensor:
        """Resampling and rearranging (interpolate, pixel_shuffle / unshuffle, reflection / replication pad):
        the Sequential layers' own forward functions (autograd/session_ops_resize.mojo)."""
        if len(x) != 1:
            raise Error("ops: resampling and padding operations take one tensor")
        if self.int_words[self._slot(hs[0])]:
            raise Error("TypeError: interpolate, pixel_shuffle, pixel_unshuffle and pad with a mode take a "
                        + "floating-point tensor")
        if code == OPS_INTERPOLATE:
            return session_interpolate(self.tape, self.ex, x[0], ints, fs)
        if code == OPS_PIXEL_SHUFFLE or code == OPS_PIXEL_UNSHUFFLE:
            return session_pixel_shuffle(self.tape, self.ex, x[0], ints, code == OPS_PIXEL_UNSHUFFLE)
        if code == OPS_PAD_MODE:
            return session_pad_mode(self.tape, self.ex, x[0], ints)
        if code == OPS_INTERPOLATE3D:
            # lane onnx-ops-3 (after every older code): the 3-D upsampling the ONNX importer records
            return session_interpolate3d(self.tape, self.ex, x[0], ints, fs)
        if code == OPS_RESAMPLE:
            # 2026-12-16: interpolate's 'bicubic', 'trilinear', 'area', 'nearest-exact' and antialias=True
            return session_resample(self.tape, self.ex, x[0], ints, fs)
        raise Error("ops: unknown operation code " + String(code))
    # session-ops-resize end


    # session-ops-rest begin: codes 160..179 (autograd/session_ops_rest.mojo has the forward glue)
    def _layer_rest(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Tensor:
        """Norms, activations with parameters, multi-head attention, positional encoding, the losses and the raw
        state-space scans. The operands and words of each code (read once by the ops door at UNPACK):
          160 batch_norm, 162 instance_norm: [x, (running_mean, running_var), (weight, bias)], ints [training
              (instance_norm: use_input_stats), running given, affine], floats [momentum, eps]
          161 group_norm: [x, (weight, bias)], ints [num_groups, affine], floats [eps]
          163 prelu [x, weight]; 164 mish [x]
          165 multihead_attention: [query, key, in-projection (PyTorch's (out, in): self (3E, E); cross Wq (E, E), then
              [Wk; Wv] (2E, kdim)), out_proj_weight, (in_proj_bias (cross: bq, then [bk | bv]), out_proj_bias),
              (key_lengths)], ints [num_heads, self-attention, bias, is_causal, key_lengths given, training,
              seed low, seed high, counter], floats [dropout_p]
          166 positional_encoding: [x], ints [training, seed low, seed high, counter], floats [dropout_p]
          167 smooth_l1_loss [input, target] ints [reduction] floats [beta]; 168 nll_loss [input, target ids]
              ints [reduction]; 169 kl_div [input, target] ints [reduction (2 batchmean)]; 170
              binary_cross_entropy_with_logits [input, target] ints [reduction] floats [pos_weight]
          171 ctc_loss: [log_probs, targets, input_lengths, target_lengths] (each of the last three float values
              or Session.ids), ints [blank, reduction, zero_infinity]
          172 selective_scan [u, delta, A_log, B, C, D]; 173 ssd_scan [x, dt, A_log, D]; 174 trapezoid_scan
              [v, k, q, dt, A, trap, D] ints [heads]"""
        var n = len(x)
        var ni = len(ints)
        var nf = len(fs)
        var name = sor_name(code)
        if code < SOR_FIRST or code > SOR_LAST:
            raise Error("ops: unknown operation code " + String(code))
        # every operand is a floating-point tensor, except the class ids of nll_loss and the targets and lengths
        # of ctc_loss (either kind)
        for k in range(n):  # small-loop(n: the op's operands, at most 9): handle metadata, no data
            var ids_ok = ((code == SOR_NLL or code == SOR_CE_CLASSES) and k == 1) or (code == SOR_CTC and k >= 1) or (
                code == SOR_MHA and ni >= 10 and ints[9] == 1
                and k == n - 1 - (1 if (ni >= 11 and ints[10] == 1) else 0))  # a boolean attn_mask (before a value)
            if self.int_words[self._slot(hs[k])] and not ids_ok:
                raise Error("ValueError: ops: " + name + ": operand " + String(k)
                            + " must be a floating-point tensor (made with Session.tensor)")
        if code == SOR_BATCH_NORM or code == SOR_INSTANCE_NORM:
            if ni < 3 or nf < 2:
                _need(name, n, 1, 3, ni, 2, nf)
            var has_run = ints[1] == 1
            var affine = ints[2] == 1
            _need(name, n, 1 + (2 if has_run else 0) + (2 if affine else 0), 3, ni, 2, nf)
            var rm: Optional[Tensor] = None
            var rv: Optional[Tensor] = None
            var w: Optional[Tensor] = None
            var b: Optional[Tensor] = None
            var at = 1
            if has_run:
                if ints[0] == 1:
                    # training (use_input_stats) writes the running statistics in place: carried state only
                    for k in range(1, 3):  # small-loop(2: running_mean, running_var): buffer metadata, no data
                        if self._buffer_kind_of(Int(self.tape.value_of(self.ex, x[k]))) != OPS_BUFFER_STATE:
                            raise Error("ValueError: ops: " + name + ": running_mean and running_var are updated "
                                        + "in place in training; make them with Session.state")
                rm = Optional[Tensor](x[1])
                rv = Optional[Tensor](x[2])
                at = 3
            if affine:
                w = Optional[Tensor](x[at])
                b = Optional[Tensor](x[at + 1])
            if code == SOR_BATCH_NORM:
                return sor_batch_norm(self.tape, self.ex, x[0], rm, rv, w, b, ints[0] == 1, fs[0], fs[1])
            return sor_instance_norm(self.tape, self.ex, x[0], rm, rv, w, b, ints[0] == 1, fs[0], fs[1])
        if code == SOR_GROUP_NORM:
            if ni < 2:
                _need(name, n, 1, 2, ni, 1, nf)
            var g_affine = ints[1] == 1
            _need(name, n, 3 if g_affine else 1, 2, ni, 1, nf)
            var gw: Optional[Tensor] = None
            var gb: Optional[Tensor] = None
            if g_affine:
                gw = Optional[Tensor](x[1])
                gb = Optional[Tensor](x[2])
            return sor_group_norm(self.tape, self.ex, x[0], ints[0], gw, gb, fs[0])
        if code == SOR_PRELU:
            _need(name, n, 2, 0, ni, 0, nf)
            return sor_prelu(self.tape, self.ex, x[0], x[1])
        if code == SOR_MISH:
            _need(name, n, 1, 0, ni, 0, nf)
            return sor_mish(self.tape, self.ex, x[0])
        if code == SOR_MHA:
            if ni < 10:
                _need(name, n, 4, 10, ni, 1, nf)
            var self_attn = ints[1] == 1
            var bias = ints[2] == 1
            var lens = ints[4] == 1
            var has_mask = ints[9] == 1
            # ints[10] (2026-12-16): a value tensor that is not the key, the last operand
            var has_value = ni >= 11 and ints[10] == 1
            var cross = 0 if self_attn else 1
            _need(name, n, 4 + cross + ((2 + cross) if bias else 0) + (1 if lens else 0) + (1 if has_mask else 0)
                  + (1 if has_value else 0), 10 if ni < 11 else 11, ni, 1, nf)
            var w_kv: Optional[Tensor] = None
            if not self_attn:
                w_kv = Optional[Tensor](x[3])
            var wo = x[3 + cross]
            var b_in: Optional[Tensor] = None
            var b_kv: Optional[Tensor] = None
            var bo: Optional[Tensor] = None
            var at = 4 + cross
            if bias:
                b_in = Optional[Tensor](x[at])
                if not self_attn:
                    b_kv = Optional[Tensor](x[at + 1])
                bo = Optional[Tensor](x[at + 1 + cross])
                at += 2 + cross
            var kl: Optional[Tensor] = None
            if lens:
                kl = Optional[Tensor](x[at])
                at += 1
            var am: Optional[Tensor] = None
            var am_bool = False
            if has_mask:
                am = Optional[Tensor](x[at])
                am_bool = self.int_words[self._slot(hs[at])]  # a Session.ids mask is boolean, a float one additive
                at += 1
            var vt: Optional[Tensor] = None
            if has_value:
                vt = Optional[Tensor](x[at])  # a floating-point tensor (the operand loop above refused ids)
            return sor_multihead_attention(self.tape, self.ex, x[0], x[0] if self_attn else x[1], self_attn, ints[0],
                                            x[2], b_in, w_kv, b_kv, wo, bo, kl, ints[3] == 1, fs[0], ints[5] == 1,
                                            _seed(ints[6], ints[7]), ints[8], am, am_bool, vt)
        if code == SOR_POS_ENC:
            _need(name, n, 1, 4, ni, 1, nf)
            return sor_positional_encoding(self.tape, self.ex, x[0], fs[0], ints[0] == 1, _seed(ints[1], ints[2]),
                                           ints[3])
        if code == SOR_SMOOTH_L1:
            _need(name, n, 2, 1, ni, 1, nf)
            return sor_smooth_l1_loss(self.tape, self.ex, x[0], x[1], ints[0], fs[0])
        if code == SOR_NLL:
            # [input, target ids, (class weight)], ints [reduction, ignore_index, weight given]
            if ni < 3:
                _need(name, n, 2, 3, ni, 0, nf)
            var nll_w = ints[2] == 1
            _need(name, n, 3 if nll_w else 2, 3, ni, 0, nf)
            if not self.int_words[self._slot(hs[1])]:
                raise Error("ValueError: ops: nll_loss: target must be class ids made with Session.ids")
            var nll_weight: Optional[Tensor] = None
            if nll_w:
                constant_operand[SOR_NLL, 2](self.tape, x[2], "nll_loss", "weight")
                nll_weight = Optional[Tensor](x[2])
            # the deferred code check: the one-hot launch flags a bad id, the next read-back refuses it
            var nll_out = sor_nll_loss(self.tape, self.ex, x[0], x[1], ints[0], ints[1], nll_weight,
                                       self._code_flag_word())
            self._code_pending(hs[1], self.tape.cols(x[0]), ints[1], False, "nll_loss")
            return nll_out
        if code == SOR_KL_DIV:
            # ints [reduction, log_target]
            _need(name, n, 2, 2, ni, 0, nf)
            return sor_kl_div(self.tape, self.ex, x[0], x[1], ints[0], ints[1] == 1)
        if code == SOR_BCE_POS_WEIGHT:
            # [input, target, (weight), (pos_weight tensor)], ints [reduction, weight given, pos_weight a tensor]
            if ni < 3:
                _need(name, n, 2, 3, ni, 1, nf)
            var bw = ints[1] == 1
            var bpw = ints[2] == 1
            _need(name, n, 2 + (1 if bw else 0) + (1 if bpw else 0), 3, ni, 1, nf)
            var b_weight: Optional[Tensor] = None
            var b_pw: Optional[Tensor] = None
            if bw:
                constant_operand[SOR_BCE_POS_WEIGHT, 2](self.tape, x[2], "binary_cross_entropy_with_logits", "weight")
                b_weight = Optional[Tensor](x[2])
            if bpw:
                constant_operand[SOR_BCE_POS_WEIGHT, 2](self.tape, x[3 if bw else 2], "binary_cross_entropy_with_logits", "pos_weight")
                b_pw = Optional[Tensor](x[3 if bw else 2])
            return sor_bce_with_logits(self.tape, self.ex, x[0], x[1], ints[0], fs[0], b_weight, b_pw)
        if code == SOR_CTC:
            _need(name, n, 4, 3, ni, 0, nf)
            return sor_ctc_loss(self.tape, self.ex, x[0], x[1], self.int_words[self._slot(hs[1])], x[2],
                                self.int_words[self._slot(hs[2])], x[3], self.int_words[self._slot(hs[3])], ints[0],
                                ints[1], ints[2] == 1)
        if code == SOR_SELECTIVE_SCAN:
            _need(name, n, 6, 0, ni, 0, nf)
            return sor_selective_scan(self.tape, self.ex, x[0], x[1], x[2], x[3], x[4], x[5])
        if code == SOR_SSD_SCAN:
            _need(name, n, 4, 0, ni, 0, nf)
            return sor_ssd_scan(self.tape, self.ex, x[0], x[1], x[2], x[3])
        if code == SOR_TRAPEZOID_SCAN:
            _need(name, n, 7, 1, ni, 0, nf)
            return sor_trapezoid_scan(self.tape, self.ex, x[0], x[1], x[2], x[3], x[4], x[5], x[6], ints[0])
        if code == SOR_CE_CLASSES:
            # [logits, codes (float values or ids), (class weight), (position weight)], ints [reduction, ignore
            # given, ignore_index, class weight given, position weight given], floats [label_smoothing]
            if ni < 5:
                _need(name, n, 2, 5, ni, 1, nf)
            var ce_cw = ints[3] == 1
            var ce_pw = ints[4] == 1
            _need(name, n, 2 + (1 if ce_cw else 0) + (1 if ce_pw else 0), 5, ni, 1, nf)
            var cw: Optional[Tensor] = None
            var pw: Optional[Tensor] = None
            if ce_cw:
                constant_operand[SOR_CE_CLASSES, 2](self.tape, x[2], "cross_entropy", "weight")
                cw = Optional[Tensor](x[2])
            if ce_pw:
                constant_operand[SOR_CE_CLASSES, 2](self.tape, x[3 if ce_cw else 2], "cross_entropy", "the weight of the positions")
                pw = Optional[Tensor](x[3 if ce_cw else 2])
            var ce_ids = self.int_words[self._slot(hs[1])]
            var ce_out = slo_cross_entropy_classes(self.tape, self.ex, x[0], x[1], ce_ids, ints[0], ints[1] == 1,
                                                   ints[2], cw, pw, fs[0], self._code_flag_word())
            self._code_pending(hs[1], self.tape.cols(x[0]), ints[2] if ints[1] == 1 else SLO_NO_IGNORE, not ce_ids,
                               "cross_entropy")
            return ce_out
        raise Error("ops: unknown operation code " + String(code))
    # session-ops-rest end


    # session-ops-extra begin: codes 180..189 (sub-lane session-ops-extra replaces this body)
    def _layer_extra(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Tensor:
        """sequence_mask, topk, gather along an axis, logsumexp and the soft-target cross-entropy
        (autograd/session_ops_extra.mojo has the words, launches and refusals of each)."""
        var n = len(x)
        var ni = len(ints)
        var nf = len(fs)
        if code == OPS_SEQUENCE_MASK:
            # [lengths], ints [max_length]
            _need("sequence_mask", n, 1, 1, ni, 0, nf)
            if self.int_words[self._slot(hs[0])]:
                raise Error("ValueError: ops: sequence_mask: lengths must be a floating-point tensor (one length per"
                            + " sequence, as Session.scan takes)")
            return sox_sequence_mask(self.tape, self.ex, x[0], ints[0])
        if code == OPS_TOPK_INDICES:
            # [x], ints [k, axis, largest (0, 1)]
            _need("topk", n, 1, 3, ni, 0, nf)
            if self.int_words[self._slot(hs[0])]:
                raise Error("ValueError: ops: topk: x must be a floating-point tensor")
            return sox_topk_indices(self.tape, self.ex, x[0], ints[0], ints[1], ints[2] != 0)
        if code == OPS_GATHER_AXIS:
            # [x, index (an ids tensor)], ints [axis]
            _need("gather", n, 2, 1, ni, 0, nf)
            if self.int_words[self._slot(hs[0])]:
                raise Error("ValueError: ops: gather: x must be a floating-point tensor")
            var gi = self._slot(hs[1])
            if not self.int_words[gi]:
                raise Error("ValueError: ops: gather: index must be an integer tensor made with Session.ids or"
                            + " returned by Session.topk")
            return sox_gather(self.tape, self.ex, x[0], ints[0], self.tape.value_of(self.ex, x[1]), self.shapes[gi])
        if code == OPS_LOGSUMEXP:
            # [x], ints [axis, keepdims (0, 1)]
            _need("logsumexp", n, 1, 2, ni, 0, nf)
            if self.int_words[self._slot(hs[0])]:
                raise Error("ValueError: ops: logsumexp: x must be a floating-point tensor")
            return sox_logsumexp(self.tape, self.ex, x[0], ints[0], ints[1] != 0)
        if code == OPS_SOFT_CROSS_ENTROPY or code == OPS_SOFT_CROSS_ENTROPY_WEIGHTED:
            # [logits, target (a distribution of the logits' shape), (weight)], ints [reduction]
            var weighted = code == OPS_SOFT_CROSS_ENTROPY_WEIGHTED
            _need("cross_entropy", n, 3 if weighted else 2, 1, ni, 0, nf)
            for q in range(n):  # small-loop(n: two or three operands): operand kinds, no data
                if self.int_words[self._slot(hs[q])]:
                    raise Error("ValueError: ops: cross_entropy: logits, a target distribution and a weight must be"
                                + " floating-point tensors")
            if weighted:
                constant_operand[OPS_SOFT_CROSS_ENTROPY_WEIGHTED, 2](self.tape, x[2], "cross_entropy", "weight")
                return sox_soft_cross_entropy(self.tape, self.ex, x[0], x[1], ints[0], Optional[Tensor](x[2]))
            return sox_soft_cross_entropy(self.tape, self.ex, x[0], x[1], ints[0], None)
        if code == OPS_SOFT_CROSS_ENTROPY_OPTIONS:
            # [logits, target distribution, (position weight), (class weight)], ints [reduction, position weight
            # given, class weight given], floats [label_smoothing]
            if ni < 3:
                _need("cross_entropy", n, 2, 3, ni, 1, nf)
            var so_pw = ints[1] == 1
            var so_cw = ints[2] == 1
            _need("cross_entropy", n, 2 + (1 if so_pw else 0) + (1 if so_cw else 0), 3, ni, 1, nf)
            for q in range(n):  # small-loop(n: two to four operands): operand kinds, no data
                if self.int_words[self._slot(hs[q])]:
                    raise Error("ValueError: ops: cross_entropy: logits, a target distribution and the weights must"
                                + " be floating-point tensors")
            var so_pwt: Optional[Tensor] = None
            var so_cwt: Optional[Tensor] = None
            if so_pw:
                constant_operand[OPS_SOFT_CROSS_ENTROPY_OPTIONS, 2](self.tape, x[2], "cross_entropy", "the weight of the positions")
                so_pwt = Optional[Tensor](x[2])
            if so_cw:
                constant_operand[OPS_SOFT_CROSS_ENTROPY_OPTIONS, 2](self.tape, x[3 if so_pw else 2], "cross_entropy", "weight")
                so_cwt = Optional[Tensor](x[3 if so_pw else 2])
            return slo_soft_cross_entropy(self.tape, self.ex, x[0], x[1], ints[0], so_pwt, so_cwt, fs[0])
        if code == OPS_BAG_IDS:
            # [ids, (offsets)] (ids tensors), ints [padding_idx (-1 none), include_last_offset]
            _need("embedding_bag", n, 2 if n == 2 else 1, 2, ni, 0, nf)
            for q in range(n):  # small-loop(n: one or two operands): operand kinds, no data
                if not self.int_words[self._slot(hs[q])]:
                    raise Error("ValueError: ops: embedding_bag: input and offsets must be integer tensors made with"
                                + " Session.ids")
            var bg_in = self.tape.value_of(self.ex, x[0])
            var bg_off = self.tape.value_of(self.ex, x[1]) if n == 2 else bg_in
            return sox_bag_ids(self.tape, self.ex, bg_in, self.shapes[self._slot(hs[0])], bg_off,
                               self.shapes[self._slot(hs[1])].count() if n == 2 else 0, ints[0], ints[1] != 0)
        # nn-3d-infer: flip after every code of before; [x], ints the axes (torch.flip's dims, any count)
        if code == OPS_FLIP:
            if n != 1 or nf != 0:
                raise Error("ops: flip takes one tensor and its axes")
            if self.int_words[self._slot(hs[0])]:
                raise Error("ValueError: ops: flip: x must be a floating-point tensor")
            return rankn_flip(self.tape, self.ex, x[0], rn_flip_mask(ints, self.tape.shape_of(x[0]).ndim, "flip"))
        raise Error("ops: unknown operation code " + String(code))
    # session-ops-extra end
    # session-ops end

    def _attention_qkv(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_ATTENTION_QKV: [q, k, v] or [q, k, v, mask], ints [causal (0, 1), scale given (0, 1), mask kind
        (0 none, 1 boolean: ids words, nonzero attends, PyTorch's boolean mask; 2 additive: float values added to
        the scaled scores, PyTorch's float mask), optionally enable_gqa (0, 1; absent: 1)], floats [scale] ->
        softmax(scale q k^T + mask) v
        (autograd/nn_qkv.mojo qkv_attention: its shapes, refusals and launches). The door reads the kind from
        the mask tensor once and the call records it, so a program's replay reads the mask the same way."""
        if len(x) != 3 and len(x) != 4:
            raise Error("ValueError: attention takes q, k, v and an optional mask")
        if len(ints) < 3 or len(fs) < 1:
            raise Error("ops: attention takes 3 integers and 1 float")
        if (len(x) == 4) != (ints[2] == 1 or ints[2] == 2) or ints[2] < 0 or ints[2] > 2:
            raise Error("ops: attention: the mask kind must be 1 or 2 with a mask and 0 without one")
        for i in range(3):  # small-loop(three operands): operand kinds, no data
            if self.int_words[self._slot(hs[i])]:
                raise Error("ValueError: attention: q, k and v must be floating-point tensors")
        var mask = Optional[Tensor](None)
        if len(x) == 4:
            mask = Optional[Tensor](x[3])
        var mask_bool = ints[2] == 1
        # lane w642 (N4): an optional fourth word, torch's enable_gqa (0 refuses query heads that differ from the
        # key/value heads); a program recorded with three words keeps grouped-query attention allowed
        var t = qkv_attention(self.tape, self.ex, x[0], x[1], x[2], mask, mask_bool, ints[0] != 0, ints[1] != 0,
                              fs[0], len(ints) < 4 or ints[3] != 0)
        return self._add(t, 0, False, 0)
    # nn-blocks-qkv end

    def _generation_op(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """Generation op `code` (autograd/generation_ops.mojo): operand 0 the
        logits (pick, floating point) or the ids (alive), operand 1 the rows
        int32 state words, written in place by the pick."""
        generation_op_check(code, len(x), ints, fs)
        var name = String(generation_op_name(code))
        if self.tape.is_recording() and op_inference_only(code):
            raise Error("ValueError: ops: " + name + INFERENCE_ONLY_WORDS)
        var rslot = self._slot(hs[1])
        var rp = self.tape.value_of(self.ex, x[1])
        if self._buffer_kind_of(Int(rp)) != OPS_BUFFER_STATE_WORDS:
            raise Error("ValueError: ops: " + name + ": the rows must be an integer tensor declared state")
        var n_rows = self.shapes[rslot].count()
        var b = ints[0]
        var t: Tensor
        var int_result = False
        comptime if Self.E.IS_DEVICE:
            if code == OPS_LM_PICK:
                var lslot = self._slot(hs[0])
                if self.int_words[lslot]:
                    raise Error("ValueError: ops: lm_pick: the logits must hold floating-point values")
                var lp = self.tape.value_of(self.ex, x[0])
                var out = self.tape.reserve(self.ex, b)
                var n_scratch = lm_pick_scratch_words(b, ints[1], ints[3])
                var keys = self.tape.reserve(self.ex, n_scratch[0])
                var order = self.tape.reserve(self.ex, n_scratch[0])
                var work = self.tape.reserve(self.ex, n_scratch[1])
                lm_pick_run(rebind[DeviceExec](self.ex), lp, self.shapes[lslot].count(), rp, n_rows, ints, fs,
                            out, keys, order, work)
                t = self.tape.variable(self.ex, out, b, 1, False)
                int_result = True
            else:
                var out = self.tape.reserve(self.ex, 1)
                lm_alive_run(rebind[DeviceExec](self.ex), rp, n_rows, b, out)
                t = self.tape.variable(self.ex, out, 1, 1, False)
        else:
            # lane x56d: the executor's host arm (autograd/generation_host.mojo
            # through Exec.gen_pick / gen_alive), the same rule over host storage
            if code == OPS_LM_PICK:
                var lslot = self._slot(hs[0])
                if self.int_words[lslot]:
                    raise Error("ValueError: ops: lm_pick: the logits must hold floating-point values")
                var lp = self.tape.value_of(self.ex, x[0])
                var out = self.tape.reserve(self.ex, b)
                self.ex.gen_pick(lp, self.shapes[lslot].count(), rp, n_rows, ints, fs, out)
                t = self.tape.variable(self.ex, out, b, 1, False)
                int_result = True
            else:
                var out = self.tape.reserve(self.ex, 1)
                self.ex.gen_alive(rp, n_rows, b, out)
                t = self.tape.variable(self.ex, out, 1, 1, False)
        var h = self._add(t, 0, False, 0)
        self.int_words[self._slot(h)] = int_result
        return h

    def _ruled_generation_op(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32],
                             x: List[Tensor]) raises -> Int:
        """A pick under generation rules (autograd/generation_ops.mojo), a step of beam search or a block's cache gather
        (autograd/generation_beam_ops.mojo). Operand 1 is the rows state; the gather's operand 2 the block's declared state
        and operand 3 its integer words."""
        var name = String(generation_op_name(code))
        if self.tape.is_recording() and op_inference_only(code):
            raise Error("ValueError: ops: " + name + INFERENCE_ONLY_WORDS)
        if (len(x) != 2 if code == OPS_LM_BEAM or code == OPS_LM_RULED_PICK else (len(x) != 3 and len(x) != 4)):
            raise Error("ValueError: ops: " + name + ": the operands are not its own")
        var words = self.tape.value_of(self.ex, x[1])
        if self._buffer_kind_of(Int(words)) != OPS_BUFFER_STATE_WORDS:
            raise Error("ValueError: ops: " + name + ": the rows must be an integer tensor declared state")
        comptime if Self.E.IS_DEVICE:
            var source = self.tape.value_of(self.ex, x[0])
            var n_source = self.shapes[self._slot(hs[0])].count()
            var rows = ints[0]
            var dst: FP
            if code == OPS_LM_BEAM:
                lm_beam_check(ints, fs, n_source, self.shapes[self._slot(hs[1])].count())
                rows = ints[0] * ints[2]
                dst = self.tape.reserve(self.ex, rows)
                var n = LmBeamScratch(ints)
                var s = LmBeamBuffers(
                    self.tape.reserve(self.ex, n.work), self.tape.reserve(self.ex, n.sums),
                    self.tape.reserve(self.ex, n.logprobs), self.tape.reserve(self.ex, n.sort),
                    self.tape.reserve(self.ex, n.sort), self.tape.reserve(self.ex, n.merge),
                    self.tape.reserve(self.ex, n.gathered), self.tape.reserve(self.ex, n.ruled),
                    self.tape.reserve(self.ex, n.cut), self.tape.reserve(self.ex, n.second))
                lm_beam_run(rebind[DeviceExec](self.ex), source, n_source, words, ints, fs, dst, s)
            elif code == OPS_LM_RULED_PICK:
                lm_ruled_pick_check(ints, fs)
                dst = self.tape.reserve(self.ex, rows)
                var n = lm_pick_scratch_words(rows, ints[1], ints[3])
                var keys = self.tape.reserve(self.ex, n[0])
                var order = self.tape.reserve(self.ex, n[0])
                var work = self.tape.reserve(self.ex, n[1])
                var scores = self.tape.reserve(self.ex, rows * ints[1])
                var second = self.tape.reserve(self.ex, ruled_words(rows, ints[1]) if ints[3] == LM_PICK_SAMPLE else 1)
                lm_ruled_pick_run(rebind[DeviceExec](self.ex), source, n_source, words, self.shapes[self._slot(hs[1])].count(),
                                  ints, fs, dst, keys, order, work, scores, second)
            else:
                var held = self.tape.reserve(self.ex, lm_beam_cache_floats(ints, n_source,
                                             self.shapes[self._slot(hs[2])].count(), len(x) == 4))
                var cache = self.tape.value_of(self.ex, x[2])
                if self._buffer_kind_of(Int(cache)) != OPS_BUFFER_STATE:
                    raise Error("ValueError: ops: " + name + ": the cache must be a tensor declared state")
                dst = self.tape.reserve(self.ex, rows)
                var length = self.tape.value_of(self.ex, x[3]) if len(x) == 4 else words
                lm_beam_cache_run(rebind[DeviceExec](self.ex), source, words, cache, length, ints, held, dst)
            var h = self._add(self.tape.variable(self.ex, dst, rows, 1, False), 0, False, 0)
            self.int_words[self._slot(h)] = True
            return h
        else:
            raise Error("ValueError: ops: " + name + " runs in a GPU session (CausalLM's host decode makes the same step"
                        + " without one)")

    def _ids_as_values(mut self, x: Tensor) raises -> Tensor:
        """The integers of an int32-word tensor as floating-point values (one
        launch, OP_ONE_HOT's value form), x's shape, no gradient."""
        var s = self.tape.shape_of(x)
        var count = s.count()
        var a = Args()
        a.p0 = self.tape.value_of(self.ex, x)
        var dst = self.tape.reserve(self.ex, count)
        a.p1 = dst
        a.i0 = 1
        a.i1 = 1
        self.ex.launch[OP_ONE_HOT](a, count)
        var t = self.tape.variable(self.ex, dst, s.rows(), s.cols(), False)
        return rn_as_shape(self.tape, self.ex, t, s)

    def _chain(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_CHAIN (lane w1176): a run of elementwise operations, each reading the one before it, as one node of a
        plan. ONE launch where it computes what the steps compute (autograd/chain_api.mojo `chain_launch`: no operand of
        int32 words, none differentiated, shapes the one launch serves); else THE STEPS, one by one, each through the door
        it was recorded at (`_op_run`, the nested instance), so that a shape, a kind of words or a gradient the one
        launch does not serve gets the recorded operations and their own refusals. The same words either way
        (autograd/import_ops.mojo THE CHAIN). Once a chain node of a run.
        THE STEPS' WAY ALLOCATES NOTHING (audit w1251a). It is the way of EVERY chain in a build without the chain's
        kernels (autograd/chain_rule.mojo CHAIN_KERNEL: an Apple GPU build), so it is a path every run of such a build
        takes: lane w1251's form made three lists a step a run there, where the replay of the same operations before
        the chain pass read each node's prepared lists (AGENTS.md "No refactor adds cost on a hot path": no heap
        allocation a call). The three lists are the session's own capacity (`chain_hs`, `chain_ints`, `chain_fs`),
        moved into this call and back as `_op_run` moves `op_tensors`; a step refills them: its one or two handles (the
        replay fills a node's handles a run too) and its few recorded words. # driver-loop: over a chain's steps"""
        var whole = True
        for j in range(len(hs)):  # small-loop(a chain's operands: at most seven)
            if self.int_words[self._slot(hs[j])]:
                whole = False
        if whole:
            var made = chain_launch(self.tape, self.ex, x, ints, fs)
            if made:
                var fused = self._add(made.value(), 0, False, 0)
                self.int_words[self._slot(fused)] = False
                return fused
        var steps = chain_steps(ints, fs, len(hs))  # (every word checked before a step is read)
        var carried = hs[0]
        var mine = False  # `carried` is a handle a step of this call made (retired once the next step has read it)
        var at = 1
        var f_at = 0
        # (the session's capacity, moved into the call: the nested door changes the session and may not borrow its fields)
        var step_hs = List[Int]()
        var step_ints = List[Int]()
        var step_fs = List[Float32]()
        swap(step_hs, self.chain_hs)
        swap(step_ints, self.chain_ints)
        swap(step_fs, self.chain_fs)
        try:
            for _ in range(steps):  # small-loop(a chain's steps: at most six)
                var code = ints[at]
                var ni = ints[at + 3]
                var nf = ints[at + 4 + ni]
                step_hs.clear()
                step_ints.clear()
                step_fs.clear()
                step_hs.append(carried if ints[at + 1] == CHAIN_REG else hs[ints[at + 1]])
                if ints[at + 2] != CHAIN_NONE:
                    step_hs.append(carried if ints[at + 2] == CHAIN_REG else hs[ints[at + 2]])
                for q in range(ni):  # small-loop(a step's recorded integers)
                    step_ints.append(ints[at + 4 + q])
                for q in range(nf):  # small-loop(a step's recorded floats)
                    step_fs.append(fs[f_at + q])
                # (`carried` is in no list of the caller's: it goes once this step has read it, also where the step
                # refuses)
                var h = 0
                try:
                    h = self._op_run[True](code, step_hs, step_ints, step_fs)
                finally:
                    if mine:
                        var slot = (carried & _SLOT_MASK) - 1
                        if slot >= 0 and slot < len(self.live) and self.live[slot]:
                            self._retire(slot)
                carried = h
                mine = True
                at += 5 + ni
                f_at += nf
        finally:
            step_hs.clear()
            step_ints.clear()
            step_fs.clear()
            swap(step_hs, self.chain_hs)
            swap(step_ints, self.chain_ints)
            swap(step_fs, self.chain_fs)
        return carried

    def _import_op(
        mut self, code: Int, hs: List[Int], x: List[Tensor], ints: List[Int], fs: List[Float32]
    ) raises -> Tensor:
        """Session codes OPS_ERF .. OPS_PAD (lane ag-import-kernels): the
        argument checks, then one call of autograd/import_api.mojo. `hs`: the
        operands' handles, read for their kind by the operations that move
        integer tensors (where, pad, index)."""
        var n = len(x)
        var ni = len(ints)
        var nf = len(fs)
        if code == OPS_ERF:
            _need("erf", n, 1, 0, ni, 0, nf)
            return imp_unary(self.tape, self.ex, x[0], IMP_ERF)
        if code == OPS_GELU:
            _need("gelu", n, 1, 1, ni, 0, nf)
            if ints[0] != 0 and ints[0] != 1:
                raise Error("ops: gelu approximate must be 0 (erf) or 1 (tanh)")
            return imp_unary(self.tape, self.ex, x[0], IMP_GELU_TANH if ints[0] == 1 else IMP_GELU_ERF)
        if code == OPS_SOFTPLUS:
            _need("softplus", n, 1, 0, ni, 0, nf)
            return imp_unary(self.tape, self.ex, x[0], IMP_SOFTPLUS)
        if code == OPS_SILU:
            _need("silu", n, 1, 0, ni, 0, nf)
            return imp_unary(self.tape, self.ex, x[0], IMP_SILU)
        if code == OPS_LEAKY_RELU:
            _need("leaky_relu", n, 1, 0, ni, 1, nf)
            return imp_unary(self.tape, self.ex, x[0], IMP_LEAKY_RELU, fs[0])
        if code == OPS_ELU:
            _need("elu", n, 1, 0, ni, 1, nf)
            return imp_unary(self.tape, self.ex, x[0], IMP_ELU, fs[0])
        if code == OPS_HARD_SIGMOID:
            _need("hard_sigmoid", n, 1, 0, ni, 2, nf)
            return imp_unary(self.tape, self.ex, x[0], IMP_HARD_SIGMOID, fs[0], fs[1])
        if code == OPS_HARD_SWISH:
            _need("hard_swish", n, 1, 0, ni, 0, nf)
            # x * hard_sigmoid(x) with alpha = 1/6 and beta = 1/2 (ONNX HardSwish)
            return imp_unary(self.tape, self.ex, x[0], IMP_HARD_SWISH, identical_div(Float32(1), Float32(6)), Float32(0.5))
        if code == OPS_CLIP:
            _need("clip", n, 1, 0, ni, 2, nf)
            if fs[0] > fs[1]:
                raise Error("ops: clip needs low <= high")
            return imp_unary(self.tape, self.ex, x[0], IMP_CLIP, fs[0], fs[1])
        if code >= OPS_ABS and code <= OPS_RECIPROCAL:
            _need("elementwise", n, 1, 0, ni, 0, nf)
            var kind = IMP_ABS
            if code == OPS_FLOOR:
                kind = IMP_FLOOR
            elif code == OPS_CEIL:
                kind = IMP_CEIL
            elif code == OPS_ROUND:
                kind = IMP_ROUND
            elif code == OPS_SIN:
                kind = IMP_SIN
            elif code == OPS_COS:
                kind = IMP_COS
            elif code == OPS_SIGN:
                kind = IMP_SIGN
            elif code == OPS_RECIPROCAL:
                kind = IMP_RECIPROCAL
            return imp_unary(self.tape, self.ex, x[0], kind)
        if code == OPS_POW:
            if n == 1:
                _need("pow", n, 1, 0, ni, 1, nf)
                return imp_unary(self.tape, self.ex, x[0], IMP_POW_SCALAR, fs[0])
            _need("pow", n, 2, 0, ni, 0, nf)
            return imp_binary(self.tape, self.ex, x[0], x[1], IMP_POW)
        if code == OPS_MINIMUM or code == OPS_MAXIMUM:
            _need("minimum and maximum", n, 2, 0, ni, 0, nf)
            return imp_binary(self.tape, self.ex, x[0], x[1], IMP_MINIMUM if code == OPS_MINIMUM else IMP_MAXIMUM)
        if code == OPS_WHERE:
            _need("where", n, 3, 0, ni, 0, nf)
            var c_ids = self.int_words[self._slot(hs[0])]
            var w_ids = self.int_words[self._slot(hs[1])]
            if w_ids != self.int_words[self._slot(hs[2])]:
                # torch.where's type promotion: the integer operand is read as its values
                if w_ids:
                    var w_input = self._ids_as_values(x[1])
                    return imp_where(self.tape, self.ex, x[0], w_input, x[2], c_ids)
                var w_other = self._ids_as_values(x[2])
                return imp_where(self.tape, self.ex, x[0], x[1], w_other, c_ids)
            return imp_where(self.tape, self.ex, x[0], x[1], x[2], c_ids)
        if code == OPS_COMPARE:
            _need("compare", n, 2, 1, ni, 0, nf)
            if ints[0] < 0 or ints[0] > 5:
                raise Error("ops: the comparison must be 0 (eq), 1 (gt), 2 (lt), 3 (ge), 4 (le) or 5 (ne)")
            return imp_binary(self.tape, self.ex, x[0], x[1], IMP_EQ + ints[0])
        if code == OPS_LOGICAL:
            if ni < 1:
                raise Error("ops: logical takes its kind")
            if ints[0] == 0:
                _need("logical_not", n, 1, 1, ni, 0, nf)
                return imp_unary(self.tape, self.ex, x[0], IMP_NOT)
            if ints[0] != 1 and ints[0] != 2:
                raise Error("ops: the logical kind must be 0 (not), 1 (and) or 2 (or)")
            _need("logical_and and logical_or", n, 2, 1, ni, 0, nf)
            return imp_binary(self.tape, self.ex, x[0], x[1], IMP_AND if ints[0] == 1 else IMP_OR)
        if code == OPS_EXPAND:
            if n != 1 or ni < 1:
                raise Error("ops: expand takes one tensor and a shape")
            return imp_expand(self.tape, self.ex, x[0], ints)
        if code == OPS_ARGMAX:
            _need("argmax", n, 1, 3, ni, 0, nf)
            if ints[1] != 0 and ints[1] != 1:
                raise Error("ops: argmax keepdims must be 0 or 1")
            return imp_argmax(self.tape, self.ex, x[0], ints[0], ints[1] == 1, ints[2])
        if code == OPS_PAD:
            if n != 1 or nf < 1:
                raise Error("ops: pad takes one tensor, its pads and the value")
            # an integer tensor is padded with the integer
            var fill = _integer_word(fs) if self.int_words[self._slot(hs[0])] else fs[0]
            return imp_pad(self.tape, self.ex, x[0], ints, fill)
        if code == OPS_ANY_ALL:
            # any: the largest of the nonzero tests (0 or 1, order-free);
            # all: not any of the zero tests. No gradient.
            if n != 1 or ni < 2:
                raise Error("ops: any and all take one tensor, the kind, keepdims and the axes")
            if ints[0] != 0 and ints[0] != 1:
                raise Error("ops: the kind must be 0 (any) or 1 (all)")
            var tests = imp_unary(self.tape, self.ex, x[0], IMP_BOOL if ints[0] == 0 else IMP_NOT)
            var rest = List[Int]()
            for k in range(1, ni):  # small-loop(ni: keepdims and at most 8 axes): argument parsing, no data
                rest.append(ints[k])
            var m = self._reduce_n(tests, rest, False, True)
            if ints[0] == 1:
                return imp_unary(self.tape, self.ex, m, IMP_NOT)
            return m
        if code == OPS_CUMSUM:
            _need("cumsum", n, 1, 3, ni, 0, nf)
            if (ints[1] != 0 and ints[1] != 1) or (ints[2] != 0 and ints[2] != 1):
                raise Error("ops: cumsum exclusive and reverse must be 0 or 1")
            return imp_cumsum(self.tape, self.ex, x[0], ints[0], ints[1] == 1, ints[2] == 1)
        if code == OPS_INDEX:
            if n < 2 or ni != n - 1:
                raise Error("ops: index takes a tensor, its index tensors and one axis for each")
            var idx = List[Tensor]()
            for k in range(1, n):  # small-loop(n: the index tensors, at most 8): handle lists, no data
                idx.append(x[k])
            return imp_gather_nd(self.tape, self.ex, x[0], idx, ints, self.int_words[self._slot(hs[0])])
        raise Error("ops: unknown operation code " + String(code))

    # ------------------------------------------------------------ rank-N helpers
    def _binary(mut self, x: Tensor, y: Tensor, op: Int) raises -> Tensor:
        """x op y: two matrices take the tape's 2-D op (its words and
        broadcasts, unchanged); any other ranks the fold lane's rankn_binary
        (NumPy broadcasting; trailing broadcasts route back to the 2-D op)."""
        if self.tape.ndim(x) == 2 and self.tape.ndim(y) == 2:
            if op == ADD:
                return self.tape.add(self.ex, x, y)
            if op == SUBTRACT:
                return self.tape.subtract(self.ex, x, y)
            if op == MULTIPLY:
                return self.tape.multiply(self.ex, x, y)
            return self.tape.divide(self.ex, x, y)
        return rankn_binary(self.tape, self.ex, x, y, op)

    def _swap(mut self, x: Tensor, a: Int, b: Int) raises -> Tensor:
        """x with axes a and b swapped: on a matrix the tape's transpose
        (its view and words), otherwise a permute view."""
        var nd = self.tape.ndim(x)
        if nd < 2:
            raise Error("ops: transpose takes a tensor of at least 2 dimensions")
        var aa = rn_normalize_axis(a, nd)
        var bb = rn_normalize_axis(b, nd)
        if nd == 2 and aa != bb:
            return self.tape.transpose(self.ex, x)
        var axes = List[Int](capacity=nd)
        for k in range(nd):  # small-loop(nd: tensor rank, at most 8): shape metadata, no data
            axes.append(k)
        axes[aa] = bb
        axes[bb] = aa
        return self.tape.permute(self.ex, x, axes)

    def _reshape_n(mut self, x: List[Tensor], ints: List[Int]) raises -> Tensor:
        """The free views (a reshape or a flatten that is no view of a view's
        words is a copy, as PyTorch's: `Tape.reshaped`): reshape (mode 0, dims with one -1), flatten
        (mode 1, start and end axes), squeeze (mode 2, axes or none for
        every length-1 axis), unsqueeze (mode 3, the new axis)."""
        if len(x) != 1 or len(ints) < 1:
            raise Error("ops: reshape takes one tensor and its new shape")
        var s = self.tape.shape_of(x[0])
        var mode = ints[0]
        var dims = List[Int]()
        if mode == 0:
            for k in range(1, len(ints)):  # small-loop(ints: at most 8 dims): argument parsing, no data
                dims.append(ints[k])
            return self.tape.reshaped(self.ex, x[0], rn_resolve(s, dims, "ops: reshape"))
        if mode == 1:
            if len(ints) != 3:
                raise Error("ops: flatten takes a start and an end axis")
            var nd = s.ndim if s.ndim > 0 else 1
            var start = rn_normalize_axis(ints[1], nd)
            var end = rn_normalize_axis(ints[2], nd)
            if end < start:
                raise Error("ops: flatten: end must not come before start")
            for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
                if k == start:
                    dims.append(-1)
                elif k < start or k > end:
                    dims.append(s.d[k])
            if s.ndim == 0:
                dims.append(1)
            return self.tape.reshaped(self.ex, x[0], rn_resolve(s, dims, "ops: flatten"))
        if mode == 2:
            var listed = List[Int]()
            for k in range(1, len(ints)):  # small-loop(ints: at most 8 axes): argument parsing, no data
                listed.append(ints[k])
            var mask = rn_axis_mask(s.ndim, listed, "ops: squeeze")
            for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
                if len(listed) == 0:
                    mask[k] = s.d[k] == 1
                elif mask[k] and s.d[k] != 1:
                    raise Error("ops: squeeze: axis " + String(k) + " has length " + String(s.d[k]) + ", not 1")
            return self.tape.view_nd(self.ex, x[0], rn_reduced(s, mask, False, "ops: squeeze"))
        if mode == 3:
            if len(ints) != 2:
                raise Error("ops: unsqueeze takes one axis")
            var at = rn_normalize_axis(ints[1], s.ndim + 1)
            for k in range(s.ndim + 1):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
                if k == at:
                    dims.append(1)
                if k < s.ndim:
                    dims.append(s.d[k])
            return self.tape.view_nd(self.ex, x[0], rn_shape(dims, "ops: unsqueeze"))
        raise Error("ops: unknown reshape mode " + String(mode))

    def _reduce_n(mut self, x: Tensor, ints: List[Int], mean: Bool, is_max: Bool) raises -> Tensor:
        """sum, mean or max over the listed axes (none: every element).
        ints[0] is keepdims: 1 keeps each reduced axis with length 1, 0
        removes it, -1 (the default) keeps them for a tensor of at most 2
        dimensions and removes them otherwise. Every element (no axes,
        default keepdims) gives a (1, 1) tensor. Matrices take the tape's
        sums (AXIS_ALL / AXIS_ROWS / AXIS_COLS: today's words); other
        ranks the fold lane's rankn_sum / rankn_max."""
        var s = self.tape.shape_of(x)
        var kd = ints[0]
        if kd < -1 or kd > 1:
            raise Error("ops: keepdims must be -1, 0 or 1")
        var listed = List[Int]()
        for k in range(1, len(ints)):  # small-loop(ints: at most 8 axes): argument parsing, no data
            listed.append(ints[k])
        var mask = rn_axis_mask(s.ndim, listed, "ops: reduce")
        if len(listed) == 0:
            for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
                mask[k] = True
        var axes = rn_mask_axes(mask)
        var every = len(axes) == s.ndim
        var t: Tensor
        if is_max:
            t = rankn_max(self.tape, self.ex, x, axes)
        elif every:
            t = self.tape.mean(self.ex, x, AXIS_ALL) if mean else self.tape.sum(self.ex, x, AXIS_ALL)
        elif s.ndim == 2:
            var axis = AXIS_ROWS if mask[0] else AXIS_COLS
            t = self.tape.mean(self.ex, x, axis) if mean else self.tape.sum(self.ex, x, axis)
        else:
            t = rankn_sum(self.tape, self.ex, x, axes, mean)
        if len(listed) == 0 and kd == -1:
            return rn_as_shape(self.tape, self.ex, t, ShapeN.matrix(1, 1))
        var keep = kd == 1 or (kd == -1 and s.ndim <= 2)
        return rn_as_shape(self.tape, self.ex, t, rn_reduced(s, mask, keep, "ops: reduce"))

    def _concat(mut self, x: List[Tensor], axis: Int) raises -> Tensor:
        """x[0], x[1], ... joined along axis: one layout-lane concat node
        per RN_CONCAT_MAX operands, chained (copies: the same words)."""
        var nd = self.tape.ndim(x[0])
        var a = rn_normalize_axis(axis, nd if nd > 0 else 1)
        if len(x) == 1:
            return self.tape.view_nd(self.ex, x[0], self.tape.shape_of(x[0]))
        var first = List[Tensor]()
        var i = 0
        while i < len(x) and i < RN_CONCAT_MAX:  # small-loop(x: the first concat node's operands, at most 10): handle lists, no data
            first.append(x[i])
            i += 1
        var acc = rankn_concat(self.tape, self.ex, first, a)
        while i < len(x):  # driver-loop: over concat operands (one node per RN_CONCAT_MAX - 1 more)
            var part = List[Tensor]()
            part.append(acc)
            while i < len(x) and len(part) < RN_CONCAT_MAX:  # driver-loop: over concat operands
                part.append(x[i])
                i += 1
            acc = rankn_concat(self.tape, self.ex, part, a)
        return acc

    def _piece(mut self, x: Tensor, ints: List[Int]) raises -> Tensor:
        """Piece ints[1] of split(x, axis=ints[0]): mode 0 lists the
        sizes (summing to the axis length), mode 1 the number of equal
        sections. A free strided view (the layout lane's narrow)."""
        var s = self.tape.shape_of(x)
        var nd = s.ndim if s.ndim > 0 else 1
        var a = rn_normalize_axis(ints[0], nd)
        var length_a = s.d[a] if s.ndim > 0 else 1
        var piece = ints[1]
        var mode = ints[2]
        var start = 0
        var length = 0
        if mode == 0:
            var pieces = len(ints) - 3
            if piece < 0 or piece >= pieces:
                raise Error("ops: split: piece out of range")
            var total = 0
            for k in range(pieces):  # small-loop(pieces: the split sizes, a handful): argument parsing, no data
                var sz = ints[3 + k]
                if sz < 1:
                    raise Error("ops: split: every size must be positive")
                if k < piece:
                    start += sz
                if k == piece:
                    length = sz
                total += sz
            if total != length_a:
                raise Error("ops: split: the sizes sum to " + String(total) + ", the axis has "
                            + String(length_a))
        elif mode == 1:
            var sections = ints[3]
            if sections < 1 or length_a % sections != 0:
                raise Error("ops: split: " + String(length_a) + " is not divisible into "
                            + String(sections) + " equal sections")
            if piece < 0 or piece >= sections:
                raise Error("ops: split: piece out of range")
            length = length_a // sections
            start = piece * length
        elif mode == 2:
            # lane w1009: a slice with a step, x[start::step] of `length` positions: [axis, 0, 2, start, length, step].
            # The same narrow with its strides along the axis times the step (one slab copy; it was a gather over a
            # position tensor the executor built), so it is a piece like every other: an in-place write of it is
            # x's, as PyTorch's stepped slice is a view (autograd/tape.mojo `written_in_place`)
            if len(ints) != 6:
                raise Error("ops: split: a stepped piece takes its start, its length and its step")
            return rankn_narrow(self.tape, self.ex, x, a, ints[3], ints[4], ints[5])
        else:
            raise Error("ops: unknown split mode " + String(mode))
        return rankn_narrow(self.tape, self.ex, x, a, start, length)

    # nn-blocks-scan begin: the scan over a captured cell (autograd/nn_scan.mojo, session code 118)
    def _scan_call(
        mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], mut x: List[Tensor],
    ) raises -> Int:
        """One existing operation inside a scan: `_op_run_tensors` without the scan branch (nested, so a scan
        never re-enters it), the operand list `x` the scan's own reused capacity."""
        x.clear()
        for i in range(len(hs)):  # small-loop(hs: one node's input handles): handle lookup, no data
            # (lane w1463: `tensor`'s statements; on the handle test's failing side `_op_run_wide`, as `_op_run`. Audit
            # w1463a: it refused every float64 tensor there, where lane w1456 admitted the operations that take one (a
            # wide operation, a call of the library, a copy), so a scan's cell or a checkpointed segment that computes
            # in float64 between two casts no longer ran)
            if not self._plain(hs[i]):
                return self._op_run_wide[nested=True](code, hs, ints, fs)
            x.append(self.tensors[(hs[i] & _SLOT_MASK) - 1])
        return self._op_run_tensors[nested=True](code, hs, ints, fs, x)

    def _scan(mut self, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        """OPS_SCAN: [xs (steps, ...), state_1 .. state_k, (lengths), param_1 .. param_m], ints and floats the
        cell's description (autograd/nn_scan.mojo). A driver loop over steps: step t's input is a free view of
        xs (operation 40, then 33 to the cell's step shape), the cell's nodes run on the step's handles through
        `_op_run_tensors` (the same kernels as the operations one by one, on this session's executor), and the
        next state replaces the state handles; nothing is read back and no buffer is copied between steps. With
        `lengths` (one float length per sequence, batch on axis 1 of xs) a step t >= length keeps the row's
        state (where) and gives a zero output row; the mask is built once on the executor (full, cumsum,
        compare). `reverse` walks t = steps - 1 down to 0; the outputs stay in time order. Returns one (n, 1)
        column: the outputs of every step in time order, then the final states, each flattened (one concat
        node: each step's output copied once). A dropout in the cell draws a new mask each step. Launches per step: two views, the
        cell's nodes, and with lengths one view, one view per state rank and one where per state and output.
        Every temporary handle is retired before the return; the tape keeps its nodes, so a recording session
        differentiates the whole loop (backward through time over the stored per-step values).

        The node's cell is decoded once per session (`_scan_cell`: one dictionary read by the fingerprint the node
        words carry; a parse, check and per-node split only for a node not seen before) and lent to `_scan_run`.
        activation-ckpt: a scan with checkpoint_every (format 3) in a recording session runs `_scan_ckpt_run`
        instead (one checkpointed node, autograd/nn_ckpt.mojo); in an inference session it runs the plain loop
        (there is no backward to recompute for, and the words are the same)."""
        var ci = self._scan_cell(ints, fs)
        var sc = ScanCell()
        swap(sc, self.scans.cells[ci])
        var packed = 0
        try:
            if len(sc.custom_ids) > 0:
                if sc.pulls:  # lane w1439: one Bool a scan whose cell holds a custom operation or a pull; no other pays
                    packed = self._scan_pulls(sc, hs, ints)
                else:
                    packed = self._scan_run[True](sc, hs, ints)
            else:
                packed = self._scan_run[False](sc, hs, ints)
        finally:
            swap(sc, self.scans.cells[ci])
        return packed

    def _scan_ckpt_op(mut self, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        """OPS_SCAN_CKPT: a scan with checkpoint_every (format 3; autograd/nn_scan.mojo), the same handles and
        words as OPS_SCAN. In a recording session one checkpointed node (`_scan_ckpt_run`); in an inference
        session the plain loop (there is no backward to recompute for, and the words are the same). Its own
        entry (lane fable-finalize), so `_scan` has no test for it."""
        var ci = self._scan_cell(ints, fs)
        var sc = ScanCell()
        swap(sc, self.scans.cells[ci])
        var packed = 0
        try:
            if sc.every > 0 and self.tape.is_recording():
                if len(sc.custom_ids) > 0:
                    if sc.pulls:
                        # (lane w1446, audit w1445's F3: a recording session refuses a cell that holds a pull in `_scan_pulls`'
                        # own words, which name the reason, not in the nested runner's; one Bool a scan with a custom cell)
                        packed = self._scan_pulls(sc, hs, ints)
                    else:
                        packed = self._scan_ckpt_run[True](ci, sc, hs, ints)
                else:
                    packed = self._scan_ckpt_run[False](ci, sc, hs, ints)
            elif len(sc.custom_ids) > 0:
                if sc.pulls:  # lane w1439: as `_scan`
                    packed = self._scan_pulls(sc, hs, ints)
                else:
                    packed = self._scan_run[True](sc, hs, ints)
            else:
                packed = self._scan_run[False](sc, hs, ints)
        finally:
            swap(sc, self.scans.cells[ci])
        return packed

    def _scan_cell(mut self, ints: List[Int], fs: List[Float32]) raises -> Int:
        """The index in `self.scans` of the decoded cell these node words name: one dictionary read, or (a node
        not seen before in this session) decoded, checked and kept."""
        var i = self.scans.find(ints, fs)
        if i >= 0:
            return i
        var got = scan_decode(ints, fs)
        for k in range(len(got.custom_ids)):  # driver-loop: bind rules once, only for a cell that has them
            if got.cell.code[k] == OPS_CUSTOM_VJP:
                var oi = self._cbw_op(got.node_ints[k], got.node_fs[k])
                scan_check_custom_program(self.cbw.ops[oi].forward, "forward")
                scan_check_custom_program(self.cbw.ops[oi].backward, "backward")
                got.custom_ids[k] = oi
        # lane w1439 (audit w1430, T3): a cell that holds the pull of a program (a derived program given as a cell) is
        # marked once, here, and takes the branch of a cell with a custom operation (`custom_ids` filled: no rule is
        # bound for it). One walk of the cell's codes a decoded cell a session
        for k in range(got.cell.n_nodes()):  # driver-loop: over the cell's nodes, once a decoded cell
            if got.cell.code[k] == OPS_PROGRAM_PULL:
                got.pulls = True
                if len(got.custom_ids) == 0:
                    got.custom_ids = List[Int](length=got.cell.n_nodes(), fill=-1)
                break
        return self.scans.add(got^)

    def _scan_pulls(mut self, mut sc: ScanCell, hs: List[Int], ints: List[Int]) raises -> Int:
        """A scan whose cell holds the pull of a program (lane w1439; audit w1430, T3): the plain loop with each pull
        node run as the session's own pull (`_scan_steps[.., True]`), in an INFERENCE session (a program that is run).
        In a recording session it is refused in words: the pull would record function nodes inside the cell, which the
        scan's backward does not replay (autograd/function_node.mojo `fn_cell_refusal`: a call in a cell carries no
        gradient). Once a scan whose cell holds a pull."""
        if self.tape.is_recording():
            raise Error("ValueError: scan: the cell holds the derivative of a program that calls the library "
                        + "(program_pull); such a scan runs in an inference session (Session(record=False), or a "
                        + "Program that is run): a recording session would have to differentiate the derivative's own "
                        + "calls step by step, which a scan's backward does not do")
        return self._scan_run[True, True](sc, hs, ints)

    def _scan_bind(mut self, sc: ScanCell, hs: List[Int], mut state: List[Int], mut params: List[Int]) raises -> Int:
        """The scan node's operands against its decoded cell, once per call: the state handles into `state` and
        the bound parameters into `params`, their shapes and kinds checked (scan_check_binding); returns the
        lengths handle, or 0."""
        var n_state = sc.n_state
        var xs = hs[0]
        var xs_slot = self._slot(xs)
        var xs_shape = self.shapes[xs_slot]
        state.clear()
        params.clear()
        var state_shapes = List[ShapeN](capacity=n_state)
        var state_ids = List[Bool](capacity=n_state)
        for k in range(n_state):  # driver-loop: over state tensors (handles and metadata)
            var slot = self._slot(hs[1 + k])
            state.append(hs[1 + k])
            state_shapes.append(self.shapes[slot])
            state_ids.append(self.int_words[slot])
        var at = 1 + n_state
        var lengths = 0
        var lengths_count = -1
        if sc.has_lengths:
            lengths = hs[at]
            var lslot = self._slot(lengths)
            if self.int_words[lslot]:
                raise Error("ValueError: scan: lengths must hold floating-point values")
            lengths_count = self.shapes[lslot].count()
            at += 1
        var param_shapes = List[ShapeN](capacity=sc.n_params)
        var param_ids = List[Bool](capacity=sc.n_params)
        for j in range(sc.n_params):  # driver-loop: over the cell's bound parameters (handles and metadata)
            var slot = self._slot(hs[at + j])
            params.append(hs[at + j])
            param_shapes.append(self.shapes[slot])
            param_ids.append(self.int_words[slot])
        scan_check_binding(sc.cell, xs_shape, self.int_words[xs_slot], state_shapes, state_ids, lengths_count,
                           param_shapes, param_ids)
        return lengths

    def _scan_mask(
        mut self, lengths: Int, steps: Int, batch: Int, mut x: List[Tensor], mut temps: List[Int],
    ) raises -> Tuple[Int, Int]:
        """The lengths mask on this tape, built once per call (full, cumsum, compare), and the zero the outputs
        past a length take: returns (mask, zero), both temporaries."""
        var no_ints = List[Int]()
        var no_fs = List[Float32]()
        var one_h: List[Int] = [lengths]
        var ones_i: List[Int] = [steps, 1]
        var one_f: List[Float32] = [Float32(1.0)]
        var ones = self._scan_call(OPS_FULL, no_ints, ones_i, one_f, x)
        temps.append(ones)
        one_h[0] = ones
        var cs_i: List[Int] = [0, 1, 0]
        var times = self._scan_call(OPS_CUMSUM, one_h, cs_i, no_fs, x)
        temps.append(times)
        one_h[0] = lengths
        var lr_i: List[Int] = [0, 1, batch]
        var lrow = self._scan_call(OPS_RESHAPE_N, one_h, lr_i, no_fs, x)
        temps.append(lrow)
        var cmp_h: List[Int] = [lrow, times]
        var cmp_i: List[Int] = [1]
        var mask = self._scan_call(OPS_COMPARE, cmp_h, cmp_i, no_fs, x)
        temps.append(mask)
        var z_i: List[Int] = [1, 1]
        var z_f: List[Float32] = [Float32(0.0)]
        var zero = self._scan_call(OPS_FULL, no_ints, z_i, z_f, x)
        temps.append(zero)
        return (mask, zero)

    def _scan_rank_views(self, batch: Int) -> List[List[Int]]:
        """The mask's view words per rank 0..8 ((batch, 1, .., 1) for rank >= 2), once per call."""
        var rank_view = List[List[Int]]()
        for r in range(9):  # small-loop(ranks 0..8): the mask's view words per rank, once per call
            var rv = List[Int]()
            if r >= 2:
                rv.append(0)
                rv.append(batch)
                for _q in range(r - 1):  # small-loop(rank - 1 unit axes)
                    rv.append(1)
            rank_view.append(rv^)
        return rank_view^

    def _scan_steps[custom: Bool, pulls: Bool = False](
        mut self, mut sc: ScanCell, key: Int, xs: Int, params: List[Int], mut state: List[Int], begin: Int,
        end: Int, mask: Int, zero: Int, rank_view: List[List[Int]], mut outs_by_time: List[Int],
        mut temps: List[Int], mut step_at: Int,
    ) raises:
        """Processing steps begin .. end - 1 of a scan (step i is time steps - 1 - i when reversed): each step's
        launch sequence (two views of xs, the cell's nodes, with lengths the mask's views and the where nodes),
        `state` replaced by each step's next state and each step's output handle put in outs_by_time[t]; every
        handle made is appended to `temps`. The plain scan runs it once over every step. A checkpointed scan
        (activation-ckpt, autograd/nn_ckpt.mojo) runs it once per segment in its forward and again in its
        backward, so the recomputed steps
        are the same launches with the same dropout seeds."""
        ref cell = sc.cell
        var n_state = sc.n_state
        var reverse = sc.reverse
        var has_lengths = sc.has_lengths
        var n_nodes = cell.n_nodes()
        var steps = self.shapes[self._slot(xs)].d[0]
        var x_dims = cell.in_shapes[n_state].dims()
        var view_x: List[Int] = [0]
        for d in range(len(x_dims)):  # small-loop(ndim: the step input's rank, at most 8)
            view_x.append(x_dims[d])
        var piece: List[Int] = [0, 0, 1, steps]
        var no_ints = List[Int]()
        var no_fs = List[Float32]()
        var x = List[Tensor]()
        var one_h: List[Int] = [xs]
        var xs_h: List[Int] = [xs]
        var where_h: List[Int] = [0, 0, 0]
        var mask_by_rank = List[Int](length=9, fill=0)
        var vals = List[Int]()
        var args = List[Int]()
        var nxt = List[Int](capacity=n_state + 1)
        for i in range(begin, end):  # driver-loop: over steps
            var t = steps - 1 - i if reverse else i
            step_at = t
            piece[1] = t
            var x3 = self._scan_call(OPS_NARROW, xs_h, piece, no_fs, x)
            temps.append(x3)
            one_h[0] = x3
            var x_t = self._scan_call(OPS_RESHAPE_N, one_h, view_x, no_fs, x)
            temps.append(x_t)
            vals.clear()
            for k in range(n_state):  # driver-loop: over state tensors (this step's handles)
                vals.append(state[k])
            vals.append(x_t)
            for q in range(len(sc.drop_nodes)):  # driver-loop: over the cell's random operations (this step's seeds)
                ref words = sc.node_ints[sc.drop_nodes[q]]  # [.., seed low, seed high, counter]
                var seed = scan_dropout_seed(sc.drop_seed[q], key, q, t)
                words[len(words) - 3] = Int(seed & UInt64(0xFFFFFFFF))
                words[len(words) - 2] = Int(seed >> 32)
            for k in range(n_nodes):  # driver-loop: over the cell's nodes (one step's launch sequence)
                args.clear()
                for j in range(cell.a_at[k], cell.a_at[k + 1]):  # small-loop(args: a node's input refs)
                    var rf = cell.args[j]
                    args.append(params[-rf - 1] if rf < 0 else vals[rf])
                var h: Int
                comptime if custom:
                    var oi = sc.custom_ids[k]
                    if oi >= 0:
                        x.clear()
                        for j in range(len(args)):  # driver-loop: over custom operands
                            x.append(self.tensor(args[j]))
                        h = self._cbw_forward_bound(oi, args, x)
                    else:
                        # lane w1439 (audit w1430, T3): in the instance of a cell that holds a pull (`pulls`: an
                        # instance of its own, so a cell with custom operations alone compiles to the statements it
                        # had), the pull of a program runs as the session's own (`_pull_node`: the held program
                        # replayed and pulled, which reaches no scan: AGENTS.md part 6)
                        comptime if pulls:
                            if cell.code[k] == OPS_PROGRAM_PULL:
                                h = self._pull_node[0](args, sc.node_ints[k], sc.node_fs[k])
                            else:
                                h = self._scan_call(cell.code[k], args, sc.node_ints[k], sc.node_fs[k], x)
                        else:
                            h = self._scan_call(cell.code[k], args, sc.node_ints[k], sc.node_fs[k], x)
                else:
                    h = self._scan_call(cell.code[k], args, sc.node_ints[k], sc.node_fs[k], x)
                temps.append(h)
                vals.append(h)
            if has_lengths:
                one_h[0] = mask
                var mrow = self._scan_call(OPS_NARROW, one_h, piece, no_fs, x)
                temps.append(mrow)
                for r in range(9):  # small-loop(ranks 0..8): this step's mask views, made on first use
                    mask_by_rank[r] = 0
                mask_by_rank[0] = mrow
            nxt.clear()
            for k in range(n_state + 1):  # driver-loop: over the cell's outputs (next state, then the output)
                var rf = cell.outs[k]
                var h = params[-rf - 1] if rf < 0 else vals[rf]
                var slot = self._slot(h)
                var want = cell.in_shapes[k] if k < n_state else cell.out_shapes[n_state]
                if self.int_words[slot]:
                    raise Error("ValueError: scan: the cell's output " + String(k)
                                + " holds integer ids; a scan carries floating-point values")
                if not self.shapes[slot].same(want):
                    raise Error("ValueError: scan: the cell's output " + String(k) + " is "
                                + shape_text(self.shapes[slot]) + " here but was captured as "
                                + shape_text(want) + ": the output shape must not vary per step")
                if has_lengths:
                    var r = want.ndim
                    if mask_by_rank[r] == 0:
                        one_h[0] = mask_by_rank[0]
                        mask_by_rank[r] = self._scan_call(OPS_RESHAPE_N, one_h, rank_view[r], no_fs, x)
                        temps.append(mask_by_rank[r])
                    where_h[0] = mask_by_rank[r]
                    where_h[1] = h
                    where_h[2] = vals[k] if k < n_state else zero
                    h = self._scan_call(OPS_WHERE, where_h, no_ints, no_fs, x)
                    temps.append(h)
                nxt.append(h)
            outs_by_time[t] = nxt[n_state]
            for k in range(n_state):  # driver-loop: over state tensors (the next step's handles)
                state[k] = nxt[k]

    def _pack_columns(mut self, cols: List[Int], mut temps: List[Int]) raises -> Int:
        """One (n, 1) column of the tensors `cols`, each flattened, in order: one free view per tensor (a
        temporary) and one concat node (autograd/rankn_layout.mojo rankn_concat: one slab copy per operand into
        the reserved output, one slab copy per operand back in the backward; any number of operands). The
        scan's stacked result, and the packed outputs of a checkpointed segment (activation-ckpt). The result is
        not a temporary."""
        var x = List[Tensor]()
        var no_fs = List[Float32]()
        var one_h: List[Int] = [0]
        var views = List[Int](capacity=len(cols))
        for q in range(len(cols)):  # driver-loop: over the columns (views)
            var col_i: List[Int] = [0, self.shapes[self._slot(cols[q])].count(), 1]
            one_h[0] = cols[q]
            var c = self._scan_call(OPS_RESHAPE_N, one_h, col_i, no_fs, x)
            temps.append(c)
            views.append(c)
        var parts = List[Tensor](capacity=len(views))
        for q in range(len(views)):  # driver-loop: over the columns (handle lookup, no data)
            parts.append(self.tensor(views[q]))
        var stacked = rankn_concat(self.tape, self.ex, parts, 0)
        return self._add(stacked, 0, self.tape.requires_grad(stacked), 0)

    def _scan_run[custom: Bool, pulls: Bool = False](
        mut self, mut sc: ScanCell, hs: List[Int], ints: List[Int]
    ) raises -> Int:
        """The body of `_scan` on a decoded cell `sc` (lent by `_scan`; its dropout nodes' seed words are
        rewritten before each step that runs them): the binding (`_scan_bind`), the mask, every step
        (`_scan_steps`), then the stack (`_pack_columns`: each step's output and each final state as a column,
        joined once)."""
        var key = scan_call_key(ints, sc, len(hs))
        var n_state = sc.n_state
        var state = List[Int](capacity=n_state)
        var params = List[Int](capacity=sc.n_params)
        var lengths = self._scan_bind(sc, hs, state, params)
        var xs = hs[0]
        var xs_shape = self.shapes[self._slot(xs)]
        var steps = xs_shape.d[0]
        var batch = xs_shape.d[1]
        var x = List[Tensor]()
        var temps = List[Int]()
        var mask = 0
        var zero = 0
        var packed = 0
        var step_at = -1
        try:
            if sc.has_lengths:
                var mz = self._scan_mask(lengths, steps, batch, x, temps)
                mask = mz[0]
                zero = mz[1]
            var rank_view = self._scan_rank_views(batch)
            var outs_by_time = List[Int](length=steps, fill=0)
            self._scan_steps[custom, pulls](sc, key, xs, params, state, 0, steps, mask, zero, rank_view, outs_by_time,
                                           temps, step_at)
            step_at = -1
            var cols = List[Int](capacity=steps + n_state)
            for t in range(steps):  # driver-loop: over steps (the stack's columns)
                cols.append(outs_by_time[t])
            for k in range(n_state):  # driver-loop: over state tensors (the final states' columns)
                cols.append(state[k])
            packed = self._pack_columns(cols, temps)
        except err:
            self._drop_temps(temps)
            raise _scan_step_error(err, step_at)
        self._drop_temps(temps)
        return packed

    # activation-ckpt begin: checkpointed segments and the checkpointed scan (autograd/nn_ckpt.mojo, session code
    # 119 and scan format 3). Forward and recompute run on the session's scratch tape `ckpt_tape` (swapped in for
    # the call and put back word for word, as `_cbw_apply` does with `cbw_tape`); the recorded graph keeps ONE
    # custom node (NN_CKPT_TAG) whose rule (CbwRules) is `_ckpt_apply`.
    def _ckpt_copy(mut self, src: FP, dst: FP, n: Int) raises:
        """n words from src to dst (OP_COPY, the bits)."""
        var a = Args()
        a.p0 = src
        a.p1 = dst
        self.ex.launch[OP_COPY](a, n)

    def _ckpt_zero(mut self, dst: FP, n: Int) raises:
        """n words of +0.0 at dst (OP_FILL)."""
        var a = Args()
        a.p0 = dst
        a.f0 = Float32(0)
        self.ex.launch[OP_FILL](a, n)

    def _ckpt_leaf(mut self, fp: Int, sh: ShapeN, ids: Bool, requires: Bool) raises -> Int:
        """A temporary handle of a leaf over the storage at `fp` on the current tape (`requires`: it needs a
        gradient; on the forward's leaves the nodes' flags and the reach walk read it)."""
        var t = self.tape.variable_nd(self.ex, FP(unsafe_from_address=fp), sh, requires)
        var h = self._add(t, 0, False, 0)
        self.int_words[self._slot(h)] = ids
        return h

    def _ckpt_carry_leaf(mut self, fp: Int, dst: Int, sh: ShapeN, carry: Bool) raises -> Int:
        """A temporary handle of a differentiable leaf over `fp` whose gradient continues in place at `dst`
        (Tape.variable_carry; `carry`: `dst` already holds earlier contributions)."""
        var t = self.tape.variable_carry(self.ex, FP(unsafe_from_address=fp), FP(unsafe_from_address=dst), sh, carry)
        var h = self._add(t, 0, False, 0)
        self.int_words[self._slot(h)] = False
        return h

    def _ckpt_operands(
        mut self, hs: List[Int], mut rec: CkptRecord, mut tensors: List[Tensor], mut req: List[Bool],
    ) raises:
        """The distinct tape tensors among the node's handles, read on this tape (values materialized: their
        addresses, shapes and kinds into `rec`), and each handle's operand (`rec.role`). A tensor passed twice is
        one operand: one leaf in the recompute, as it is one tensor of the plain graph."""
        for r in range(len(hs)):  # driver-loop: over the node's handles (metadata)
            var t = self.tensor(hs[r])
            var d = -1
            for q in range(len(tensors)):  # small-loop(the distinct operands so far)
                if tensors[q]._index == t._index:
                    d = q
                    break
            if d < 0:
                d = len(tensors)
                rec.op_fp.append(Int(self.tape.value_of(self.ex, t)))
                rec.op_shape.append(self.shape_nd(hs[r]))
                rec.op_ids.append(self.int_words[self._slot(hs[r])])
                rec.op_edge.append(-1)
                tensors.append(t)
                req.append(self.tape.requires_grad(t))
            rec.role.append(d)

    def _ckpt_admit(
        mut self, var rec: CkptRecord, operands: List[Tensor], edges: List[Tensor], value: FP, shape: ShapeN,
    ) raises -> Int:
        """Record the checkpointed node: its record (the graph's records restart after a tape reset) and ONE custom
        node over `edges` whose value is `value` (tape storage) of `shape`. Lane w1059: the `operands` that are no
        edge of it (the record's op_edge -1: ids, a mask, a value no output's gradient reaches) are kept too, since
        the recompute reads each again: a write of one before the backward is refused (`Tape.keep_operand`)."""
        var node = len(self.tape._nodes)
        var ri = self.ckpt.admit(node)
        rec.node = node
        var saved = Args()
        saved.i0 = ri
        saved.i1 = node
        self.ckpt.records.append(rec^)
        self.cbw.live = True
        self.cbw.ckpt_live = True
        var t = self.tape.custom_nd(self.ex, edges, value, shape, NN_CKPT_TAG, saved)
        if t._index != node:
            raise Error("checkpoint: the tape recorded the checkpointed node at an unexpected index")
        for d in range(len(operands)):  # driver-loop: over the distinct operands (two integers for one without an edge)
            if self.ckpt.records[ri].op_edge[d] < 0:
                self.tape.keep_operand(t, operands[d])
        return self._add(t, 0, False, 0)

    def _ckpt_tape_backward[custom: Bool = False](mut self, root: Tensor, seed: Tensor) raises:
        """A recompute's backward on the scratch tape from `root` seeded with `seed`, with the session's rules
        (the plain graph's; with LayerRules when a layer op recorded a node), adding into the carried leaves'
        destinations (accumulate=True)."""
        comptime if custom:
            var rules = CbwRules[Self.E](StepOpRules(self.steps_address()), Int(Pointer(to=self)))
            if self.layer_nodes:
                self.tape.backward_with_rules(self.ex, root, seed, LayerRules[CbwRules[Self.E]](rules), True)
            else:
                self.tape.backward_with_rules(self.ex, root, seed, rules, True)
            return
        if self.layer_nodes:
            self.tape.backward_with_rules(
                self.ex, root, seed, LayerRules[StepOpRules](StepOpRules(self.steps_address())), True)
            return
        self.tape.backward_with_rules(self.ex, root, seed, StepOpRules(self.steps_address()), True)

    def _ckpt(mut self, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        """OPS_CHECKPOINT: [the segment's inputs, then one tensor per parameter], ints and floats the segment's
        description (autograd/nn_ckpt.mojo). The segment is decoded once per session (`_ckpt_seg`) and lent to
        `_ckpt_run`."""
        var ci = self._ckpt_seg(ints, fs)
        var sg = CkptSeg()
        swap(sg, self.ckpt.segs[ci])
        var result = 0
        try:
            result = self._ckpt_run(ci, sg, hs, ints)
        finally:
            swap(sg, self.ckpt.segs[ci])
        return result

    def _ckpt_seg(mut self, ints: List[Int], fs: List[Float32]) raises -> Int:
        """The index in `self.ckpt.segs` of the decoded segment these node words name: one dictionary read, or
        (a node not seen before in this session) decoded, checked and kept."""
        var i = self.ckpt.find(ints, fs)
        if i >= 0:
            return i
        var got = ckpt_decode(ints, fs)
        return self.ckpt.add(got^)

    def _ckpt_run(mut self, ci: Int, mut sg: CkptSeg, hs: List[Int], ints: List[Int]) raises -> Int:
        """The binding checked, then: in a recording session the checkpointed form (`_ckpt_record`); in an
        inference session, or for the plain form (recompute=False), the segment's nodes on this tape
        (`_ckpt_inline`)."""
        var key = ckpt_call_key(ints)
        var shapes = List[ShapeN](capacity=len(hs))
        var ids = List[Bool](capacity=len(hs))
        for r in range(len(hs)):  # driver-loop: over the node's handles (metadata)
            var slot = self._slot(hs[r])
            shapes.append(self.shapes[slot])
            ids.append(self.int_words[slot])
        ckpt_check_binding(sg.program, shapes, ids, sg.planned)
        if not sg.recompute or not self.tape.is_recording():
            return self._ckpt_inline(sg, hs, key)
        return self._ckpt_record(ci, sg, hs, key)

    def _ckpt_replay(
        mut self, mut sg: CkptSeg, key: Int, ins: List[Int], params: List[Int], mut temps: List[Int],
    ) raises -> List[Int]:
        """The segment's nodes on this tape through the nested runner, on `ins` and `params`: returns every value
        (the inputs, then each node's result; the results are appended to `temps`). A random operation's seed is
        derived from (its captured seed, `key`, its order among the segment's random operations, step 0)
        (autograd/nn_scan.mojo scan_dropout_seed), so the forward, the recompute (the backward's replay, the
        same steps) and the plain form draw the same mask."""
        ref p = sg.program
        for q in range(len(sg.drop_nodes)):  # driver-loop: over the segment's random operations (their seeds)
            ref words = sg.node_ints[sg.drop_nodes[q]]  # [.., seed low, seed high, counter]
            var seed = scan_dropout_seed(sg.drop_seed[q], key, q, 0)
            words[len(words) - 3] = Int(seed & UInt64(0xFFFFFFFF))
            words[len(words) - 2] = Int(seed >> 32)
        var vals = ins.copy()
        var args = List[Int]()
        var x = List[Tensor]()
        for k in range(p.n_nodes()):  # driver-loop: over the segment's nodes
            args.clear()
            for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(args: a node's input refs)
                var rf = p.args[j]
                args.append(params[-rf - 1] if rf < 0 else vals[rf])
            var h = self._scan_call(p.code[k], args, sg.node_ints[k], sg.node_fs[k], x)
            temps.append(h)
            vals.append(h)
        return vals^

    def _ckpt_outs(self, sg: CkptSeg, vals: List[Int]) raises -> List[Int]:
        """The segment's output handles among `vals`, each checked: float values of the captured shape."""
        ref p = sg.program
        var outs = List[Int](capacity=len(p.outs))
        for k in range(len(p.outs)):  # driver-loop: over the segment's outputs
            var h = vals[p.outs[k]]
            var slot = self._slot(h)
            if self.int_words[slot]:
                raise Error("ValueError: checkpoint: the segment's output " + String(k)
                            + " holds integer ids; a checkpointed segment returns floating-point values")
            # (lane w1200b's hunk, applied by lane w1218: the planner's segment has one output whose shape is the run's)
            if not sg.planned and not self.shapes[slot].same(p.out_shapes[k]):
                raise Error("ValueError: checkpoint: the segment's output " + String(k) + " is "
                            + shape_text(self.shapes[slot]) + " here but was captured as "
                            + shape_text(p.out_shapes[k]))
            outs.append(h)
        return outs^

    def _ckpt_pack(mut self, outs: List[Int], mut temps: List[Int]) raises -> Int:
        """The node's value: one output itself; several, one (n, 1) column of them (`_pack_columns`). The
        result is in `temps`."""
        if len(outs) == 1:
            return outs[0]
        var packed = self._pack_columns(outs, temps)
        temps.append(packed)
        return packed

    def _ckpt_inline(mut self, mut sg: CkptSeg, hs: List[Int], key: Int) raises -> Int:
        """The plain form and the inference form: the segment's nodes on this tape, packed as the checkpointed
        node's value is. A recording session records every node (the graph the checkpointed form equals)."""
        var n_in = sg.program.n_in
        var ins = List[Int](capacity=n_in)
        for k in range(n_in):  # driver-loop: over the segment's inputs (handles)
            ins.append(hs[k])
        var params = List[Int](capacity=sg.n_params)
        for j in range(sg.n_params):  # driver-loop: over the bound parameters (handles)
            params.append(hs[n_in + j])
        var temps = List[Int]()
        var result = 0
        try:
            var vals = self._ckpt_replay(sg, key, ins, params, temps)
            var outs = self._ckpt_outs(sg, vals)
            result = self._ckpt_pack(outs, temps)
            # the result is kept, not retired with the temporaries
            for j in range(len(temps)):  # driver-loop: over this call's temporary handles
                if temps[j] == result:
                    temps[j] = temps[len(temps) - 1]
                    _ = temps.pop()
                    break
        except err:
            self._drop_temps(temps)
            raise err
        self._drop_temps(temps)
        return result

    def _ckpt_record(mut self, ci: Int, mut sg: CkptSeg, hs: List[Int], key: Int) raises -> Int:
        """The checkpointed form in a recording session: the segment's forward on the scratch tape (recorded
        there only to learn which operands its outputs reach), each output copied once into this tape's storage,
        then ONE custom node over the reached operands that need a gradient. Nothing of the segment stays on
        this tape but the outputs' copy."""
        var n_in = sg.program.n_in
        var n_out = len(sg.program.outs)
        var out_shapes = sg.program.out_shapes.copy()
        var rec = CkptRecord()
        rec.kind = CKPT_KIND_SEGMENT
        rec.cache = ci
        rec.key = key
        self._note_sparse(hs, sg.sparse)
        var op_t = List[Tensor]()
        var op_req = List[Bool]()
        self._ckpt_operands(hs, rec, op_t, op_req)
        var n_op = len(op_t)
        var total = 0
        for k in range(n_out):  # driver-loop: over the segment's outputs (sizes)
            total += out_shapes[k].count()
        rec.total = total
        # Lane w1200b's hunk (applied by lane w1218): THE PLANNER'S SEGMENT (`sg.planned`: one output, cut from a training
        # step's description) has placeholder shapes: the size of its output's copy is known only after the scratch
        # forward, so its storage is taken then, on the session's tape (the local `held` while the scratch tape stands
        # in). Every other segment reserves here, as before.
        var out_fp = dummy_ptr()
        if not sg.planned:
            out_fp = self.tape.reserve(self.ex, total)
        var reached = List[Bool](length=n_op, fill=False)
        var held = Tape()
        swap(held, self.ckpt_tape)
        swap(held, self.tape)
        var temps = List[Int]()
        try:
            self.tape.reset()
            self.tape.record()
            # lane w1200b (the kept word; applied by lane w1218): this graph is dropped before any backward runs on it
            # (it is recorded to learn which operands the outputs reach): its activations make no kept word
            self.tape.forward_only()
            var leaf = List[Int](capacity=n_op)
            var leaf_t = List[Tensor](capacity=n_op)
            for d in range(n_op):  # driver-loop: over the distinct operands (leaves)
                var h = self._ckpt_leaf(rec.op_fp[d], rec.op_shape[d], rec.op_ids[d], op_req[d])
                temps.append(h)
                leaf.append(h)
                leaf_t.append(self.tensor(h))
            var ins = List[Int](capacity=n_in)
            for k in range(n_in):  # driver-loop: over the segment's inputs
                ins.append(leaf[rec.role[k]])
            var params = List[Int](capacity=sg.n_params)
            for j in range(sg.n_params):  # driver-loop: over the bound parameters
                params.append(leaf[rec.role[n_in + j]])
            var vals = self._ckpt_replay(sg, key, ins, params, temps)
            var outs = self._ckpt_outs(sg, vals)
            if sg.planned:
                out_shapes[0] = self.shapes[self._slot(outs[0])]
                total = out_shapes[0].count()
                rec.total = total
                out_fp = held.reserve(self.ex, total)
            var roots = List[Tensor](capacity=n_out)
            var at = 0
            for k in range(n_out):  # driver-loop: over the segment's outputs (one copy each)
                var tk = self.tensor(outs[k])
                var n = out_shapes[k].count()
                self._ckpt_copy(self.tape.value_of(self.ex, tk), out_fp.unsafe_offset(at), n)
                at += n
                roots.append(tk)
            reached = self.tape.reaches(roots, leaf_t)
        finally:
            self._drop_temps(temps)
            swap(held, self.tape)
            swap(held, self.ckpt_tape)
        var shape: ShapeN
        if n_out == 1:
            shape = out_shapes[0]
        else:
            shape = ShapeN.matrix(total, 1)
        var edges = List[Tensor]()
        for d in range(n_op):  # driver-loop: over the distinct operands (the node's edges)
            if op_req[d] and reached[d] and not rec.op_ids[d]:
                rec.op_edge[d] = len(edges)
                edges.append(op_t[d])
        if len(edges) == 0:
            return self._leaf(out_fp, shape)
        return self._ckpt_admit(rec^, op_t, edges, out_fp, shape)

    def _ckpt_apply(mut self, ri: Int, node: Int, upstream: FP, gradients: List[FP]) raises:
        """The rule of checkpointed node `node` (record `ri`), called by CbwRules.apply while the session's tape
        runs its backward: each edge's carry is read on that tape (Tape.edges_hold_gradient, from the root the wrapped backward's entry noted), then the segment
        (or each scan segment, last first) is recomputed on the scratch tape and differentiated into the edges'
        destinations, continuing their folds."""
        if ri < 0 or ri >= len(self.ckpt.records) or self.ckpt.records[ri].node != node:
            raise Error("ValueError: checkpoint: the recorded graph no longer holds this checkpointed segment; run"
                        + " its forward again")
        var rec = CkptRecord()
        swap(rec, self.ckpt.records[ri])
        try:
            var n_op = len(rec.op_fp)
            var carry = List[Bool](length=n_op, fill=False)
            var dest = List[Int](length=n_op, fill=0)
            # each edge's carry, from the graph above the node (the tape's traversal keeps no flag for it)
            var held_edges = self.tape.edges_hold_gradient(node, self.ckpt.root)
            for d in range(n_op):  # driver-loop: over the distinct operands (edges)
                if rec.op_edge[d] >= 0:
                    carry[d] = held_edges[rec.op_edge[d]]
                    dest[d] = Int(gradients[rec.op_edge[d]])
            if rec.kind == CKPT_KIND_SCAN:
                var sc = ScanCell()
                swap(sc, self.scans.cells[rec.cache])
                try:
                    if len(sc.custom_ids) > 0:
                        self._ckpt_scan_backward[True](sc, rec, upstream, carry, dest)
                    else:
                        self._ckpt_scan_backward[False](sc, rec, upstream, carry, dest)
                finally:
                    swap(sc, self.scans.cells[rec.cache])
            else:
                var sg = CkptSeg()
                swap(sg, self.ckpt.segs[rec.cache])
                try:
                    self._ckpt_seg_backward(sg, rec, upstream, carry, dest)
                finally:
                    swap(sg, self.ckpt.segs[rec.cache])
            # An edge no recomputed output reached holds no value of this rule: give it the +0.0 the tape gives
            # an unreached leaf (the forward and the backward reach the same operands, so this is a guard)
            for d in range(n_op):  # driver-loop: over the distinct operands (edges)
                if rec.op_edge[d] >= 0 and not carry[d]:
                    self._ckpt_zero(FP(unsafe_from_address=dest[d]), rec.op_shape[d].count())
        finally:
            swap(rec, self.ckpt.records[ri])

    def _ckpt_seg_backward(
        mut self, mut sg: CkptSeg, rec: CkptRecord, upstream: FP, mut carry: List[Bool], dest: List[Int],
    ) raises:
        """One segment's recompute and backward on the scratch tape: carried leaves for the edges, the same nodes
        (`_ckpt_replay`), the same packing, seeded with the node's incoming gradient."""
        var n_in = sg.program.n_in
        var n_op = len(rec.op_fp)
        var held = Tape()
        swap(held, self.ckpt_tape)
        swap(held, self.tape)
        var temps = List[Int]()
        try:
            self.tape.reset()
            self.tape.record()
            var leaf = List[Int](capacity=n_op)
            var carry_t = List[Tensor]()
            var carry_d = List[Int]()
            for d in range(n_op):  # driver-loop: over the distinct operands (leaves)
                var h: Int
                if rec.op_edge[d] >= 0:
                    h = self._ckpt_carry_leaf(rec.op_fp[d], dest[d], rec.op_shape[d], carry[d])
                    carry_t.append(self.tensor(h))
                    carry_d.append(d)
                else:
                    h = self._ckpt_leaf(rec.op_fp[d], rec.op_shape[d], rec.op_ids[d], False)
                temps.append(h)
                leaf.append(h)
            var ins = List[Int](capacity=n_in)
            for k in range(n_in):  # driver-loop: over the segment's inputs
                ins.append(leaf[rec.role[k]])
            var params = List[Int](capacity=sg.n_params)
            for j in range(sg.n_params):  # driver-loop: over the bound parameters
                params.append(leaf[rec.role[n_in + j]])
            var vals = self._ckpt_replay(sg, rec.key, ins, params, temps)
            var outs = self._ckpt_outs(sg, vals)
            var root = self._ckpt_pack(outs, temps)
            var rt = self.tensor(root)
            if self.tape.requires_grad(rt):
                var roots: List[Tensor] = [rt]
                var got = self.tape.reaches(roots, carry_t)
                for q in range(len(carry_t)):  # driver-loop: over the carried leaves
                    if not got[q]:
                        self.tape.release_leaf_gradient(carry_t[q])
                var seed = self._ckpt_leaf(Int(upstream), self.shape_nd(root), False, False)
                temps.append(seed)
                self._ckpt_tape_backward(rt, self.tensor(seed))
                for q in range(len(carry_t)):  # driver-loop: over the carried leaves
                    if got[q]:
                        carry[carry_d[q]] = True
        finally:
            self._drop_temps(temps)
            swap(held, self.tape)
            swap(held, self.ckpt_tape)

    def _scan_ckpt_run[custom: Bool](mut self, ci: Int, mut sc: ScanCell, hs: List[Int], ints: List[Int]) raises -> Int:
        """A scan with checkpoint_every = k in a recording session (autograd/nn_ckpt.mojo): the steps run in
        segments of k on the scratch tape (each segment's forward recorded there and dropped), the state at
        every segment boundary copied into this tape's storage (one row of distinct state tensors per boundary),
        each step's output and the final states copied into the stacked result (the plain scan's words), and ONE
        custom node over the reached operands records the whole scan. Its rule (`_ckpt_scan_backward`)
        recomputes each segment from its boundary row, last first."""
        var key = scan_call_key(ints, sc, len(hs))
        var n_state = sc.n_state
        var state0 = List[Int](capacity=n_state)
        var params0 = List[Int](capacity=sc.n_params)
        var lengths = self._scan_bind(sc, hs, state0, params0)
        for k in range(n_state + 1):  # driver-loop: over the cell's outputs (metadata)
            if sc.cell.outs[k] < sc.cell.n_in:
                raise Error("ValueError: scan: checkpoint_every needs every cell output computed by the cell; output "
                            + String(k) + " returns " + (String("a parameter") if sc.cell.outs[k] < 0 else String("an input"))
                            + " unchanged (apply an operation such as copy to it)")
        if lengths != 0 and self.tape.requires_grad(self.tensor(lengths)):
            raise Error("ValueError: scan: checkpoint_every needs lengths that take no gradient (detach them)")
        var xs_shape = self.shapes[self._slot(hs[0])]
        var steps = xs_shape.d[0]
        var batch = xs_shape.d[1]
        var every = sc.every
        var n_seg = (steps + every - 1) // every
        var rec = CkptRecord()
        rec.kind = CKPT_KIND_SCAN
        rec.cache = ci
        rec.key = key
        self._note_sparse(hs, sc.sparse)
        rec.steps = steps
        rec.every = every
        rec.n_seg = n_seg
        var op_t = List[Tensor]()
        var op_req = List[Bool]()
        self._ckpt_operands(hs, rec, op_t, op_req)
        var n_op = len(op_t)
        # The distinct boundary tensors: a node the cell returns for several states is one tensor.
        for k in range(n_state):  # driver-loop: over state tensors (metadata)
            var b = -1
            # With lengths each state is where(mask, the cell's output, that state's own carry), and the step
            # output where(mask, ., 0): one cell node is no longer one tensor, so neither merges (w3-integrate-10:
            # checks/native_tests/nn_ckpt.mojo unit 2, a row past its length got the step output's gradient).
            for j in range(k):  # small-loop(the earlier states)
                if not sc.has_lengths and sc.cell.outs[j] == sc.cell.outs[k]:
                    b = rec.state_bd[j]
                    break
            if b < 0:
                b = len(rec.bd_k)
                rec.bd_k.append(k)
                rec.bd_off.append(rec.n_bd)
                rec.n_bd += sc.cell.in_shapes[k].count()
            rec.state_bd.append(b)
            if not sc.has_lengths and sc.cell.outs[k] == sc.cell.outs[n_state] and rec.y_alias < 0:
                rec.y_alias = b
        var nb = len(rec.bd_k)
        var y_n = sc.cell.out_shapes[n_state].count()
        var total = steps * y_n
        var fin_off = List[Int](capacity=n_state)
        for k in range(n_state):  # driver-loop: over state tensors (the stack's offsets)
            fin_off.append(total)
            total += sc.cell.in_shapes[k].count()
        rec.total = total
        var packed_fp = self.tape.reserve(self.ex, total)
        if n_seg > 1 and rec.n_bd > 0:
            rec.bstore = Int(self.tape.reserve(self.ex, (n_seg - 1) * rec.n_bd))
        rec.bd_req = List[Bool](length=(n_seg - 1) * nb, fill=False)
        var reached = List[Bool](length=n_op, fill=False)
        # the operands every segment reads (xs, lengths, the parameters); the states only the first
        var later = List[Bool](length=n_op, fill=False)
        later[rec.role[0]] = True
        for r in range(1 + n_state, len(hs)):  # driver-loop: over the node's handles after the states
            later[rec.role[r]] = True
        var lengths_role = 1 + n_state
        var params_role = 1 + n_state + (1 if sc.has_lengths else 0)
        var held = Tape()
        swap(held, self.ckpt_tape)
        swap(held, self.tape)
        # The scratch tape reuses node indices. Each segment owns its saved custom tensors
        # until its backward or reset; neither can discard a rule recorded on the parent tape.
        var outer_records = List[CbwRecord]()
        var outer_live = False
        comptime if custom:
            swap(outer_records, self.cbw.records)
            outer_live = self.cbw.live
        var temps = List[Int]()
        var step_at = -1
        try:
            for p in range(n_seg):  # driver-loop: over segments
                comptime if custom:
                    self.cbw.records.clear()
                self.tape.reset()
                self.tape.record()
                self.tape.forward_only()  # lane w1200b (applied by lane w1218): as `_ckpt_record`'s: this graph is dropped
                var begin = p * every
                var end = min(begin + every, steps)
                var leaf = List[Int](length=n_op, fill=0)
                var leaf_t = List[Tensor]()
                var leaf_d = List[Int]()
                for d in range(n_op):  # driver-loop: over the distinct operands (leaves)
                    if p == 0 or later[d]:
                        leaf[d] = self._ckpt_leaf(rec.op_fp[d], rec.op_shape[d], rec.op_ids[d], op_req[d])
                        temps.append(leaf[d])
                        leaf_t.append(self.tensor(leaf[d]))
                        leaf_d.append(d)
                var state = List[Int](capacity=n_state)
                if p == 0:
                    for k in range(n_state):  # driver-loop: over state tensors (the initial state)
                        state.append(leaf[rec.role[1 + k]])
                else:
                    var bl = List[Int](length=nb, fill=0)
                    for b in range(nb):  # driver-loop: over the distinct boundary tensors (row p - 1)
                        bl[b] = self._ckpt_leaf(_word_addr(rec.bstore, (p - 1) * rec.n_bd + rec.bd_off[b]),
                                                sc.cell.in_shapes[rec.bd_k[b]], False, rec.bd_req[(p - 1) * nb + b])
                        temps.append(bl[b])
                    for k in range(n_state):  # driver-loop: over state tensors
                        state.append(bl[rec.state_bd[k]])
                var params = List[Int](capacity=sc.n_params)
                for j in range(sc.n_params):  # driver-loop: over the bound parameters
                    params.append(leaf[rec.role[params_role + j]])
                var x = List[Tensor]()
                var mask = 0
                var zero = 0
                if sc.has_lengths:
                    var mz = self._scan_mask(leaf[rec.role[lengths_role]], steps, batch, x, temps)
                    mask = mz[0]
                    zero = mz[1]
                var rank_view = self._scan_rank_views(batch)
                var outs_by_time = List[Int](length=steps, fill=0)
                self._scan_steps[custom](sc, key, leaf[rec.role[0]], params, state, begin, end, mask, zero,
                                        rank_view, outs_by_time, temps, step_at)
                step_at = -1
                # Each step's output and the segment's end state leave the scratch tape (one copy each).
                var roots = List[Tensor]()
                for i in range(begin, end):  # driver-loop: over the segment's steps (one output copy each)
                    var t = steps - 1 - i if sc.reverse else i
                    var yt = self.tensor(outs_by_time[t])
                    self._ckpt_copy(self.tape.value_of(self.ex, yt), packed_fp.unsafe_offset(t * y_n), y_n)
                    roots.append(yt)
                for k in range(n_state):  # driver-loop: over state tensors (the end state)
                    roots.append(self.tensor(state[k]))
                if p < n_seg - 1:
                    for b in range(nb):  # driver-loop: over the distinct boundary tensors (row p)
                        var tb = self.tensor(state[rec.bd_k[b]])
                        self._ckpt_copy(self.tape.value_of(self.ex, tb),
                                        FP(unsafe_from_address=rec.bstore).unsafe_offset(p * rec.n_bd + rec.bd_off[b]),
                                        sc.cell.in_shapes[rec.bd_k[b]].count())
                        rec.bd_req[p * nb + b] = self.tape.requires_grad(tb)
                else:
                    for k in range(n_state):  # driver-loop: over state tensors (the final states)
                        self._ckpt_copy(self.tape.value_of(self.ex, self.tensor(state[k])), packed_fp.unsafe_offset(fin_off[k]),
                                        sc.cell.in_shapes[k].count())
                var got = self.tape.reaches(roots, leaf_t)
                for q in range(len(leaf_d)):  # driver-loop: over this segment's operand leaves
                    if got[q]:
                        reached[leaf_d[q]] = True
                self._drop_temps(temps)
                temps.clear()
        except err:
            self._drop_temps(temps)
            raise _scan_step_error(err, step_at)
        finally:
            swap(held, self.tape)
            swap(held, self.ckpt_tape)
            comptime if custom:
                swap(outer_records, self.cbw.records)
                self.cbw.live = outer_live
        var edges = List[Tensor]()
        for d in range(n_op):  # driver-loop: over the distinct operands (the node's edges)
            if op_req[d] and reached[d] and not rec.op_ids[d]:
                rec.op_edge[d] = len(edges)
                edges.append(op_t[d])
        if len(edges) == 0:
            return self._leaf(packed_fp, ShapeN.matrix(total, 1))
        return self._ckpt_admit(rec^, op_t, edges, packed_fp, ShapeN.matrix(total, 1))

    def _ckpt_scan_backward[custom: Bool](
        mut self, mut sc: ScanCell, rec: CkptRecord, upstream: FP, mut carry: List[Bool], dest: List[Int],
    ) raises:
        """The checkpointed scan's rule: the segments last first, each recomputed from its boundary row on the
        scratch tape (`_scan_steps`) and differentiated from the plain stack's columns that touch it, seeded
        with their slices of the incoming gradient. A boundary state's gradient continues from the later segment
        into the earlier one: the later segment's boundary leaf writes it into a row of `ckpt_gtape` (starting from
        the boundary step's output slice when the cell returns that output as the state, the plain stack's term
        that comes first), and the earlier segment seeds its end state's column with that row instead of the
        stack's slice."""
        var n_state = sc.n_state
        var steps = rec.steps
        var every = rec.every
        var n_seg = rec.n_seg
        var nb = len(rec.bd_k)
        var n_op = len(rec.op_fp)
        var y_n = sc.cell.out_shapes[n_state].count()
        var fin_off = List[Int](capacity=n_state)
        var off = steps * y_n
        for k in range(n_state):  # driver-loop: over state tensors (the stack's offsets)
            fin_off.append(off)
            off += sc.cell.in_shapes[k].count()
        var later = List[Bool](length=n_op, fill=False)
        later[rec.role[0]] = True
        for r in range(1 + n_state, len(rec.role)):  # driver-loop: over the node's handles after the states
            later[rec.role[r]] = True
        var lengths_role = 1 + n_state
        var params_role = 1 + n_state + (1 if sc.has_lengths else 0)
        var batch = rec.op_shape[rec.role[0]].d[1]
        # Two rows of boundary gradients, reserved once per call on the session's gradient tape: the segment
        # being recomputed writes its start state's gradient into g_cur and seeds its end state from g_next.
        var g_cur = 0
        var g_next = 0
        if n_seg > 1 and rec.n_bd > 0:
            self.ckpt_gtape.reset()
            g_cur = Int(self.ckpt_gtape.reserve(self.ex, rec.n_bd))
            g_next = Int(self.ckpt_gtape.reserve(self.ex, rec.n_bd))
        # fold[b]: the later segment reached (and wrote) boundary tensor b's gradient, which the segment being
        # recomputed takes as its end state's seed
        var fold = List[Bool](length=nb, fill=False)
        var held = Tape()
        swap(held, self.ckpt_tape)
        swap(held, self.tape)
        # The scratch tape reuses node indices. Each segment owns its saved custom tensors
        # until its backward or reset; neither can discard a rule recorded on the parent tape.
        var outer_records = List[CbwRecord]()
        var outer_live = False
        comptime if custom:
            swap(outer_records, self.cbw.records)
            outer_live = self.cbw.live
        var temps = List[Int]()
        var step_at = -1
        try:
            for q in range(n_seg):  # driver-loop: over segments, last first
                var p = n_seg - 1 - q
                var last = p == n_seg - 1
                comptime if custom:
                    self.cbw.records.clear()
                self.tape.reset()
                self.tape.record()
                var begin = p * every
                var end = min(begin + every, steps)
                var leaf = List[Int](length=n_op, fill=0)
                var carry_t = List[Tensor]()
                var carry_d = List[Int]()
                for d in range(n_op):  # driver-loop: over the distinct operands (leaves)
                    if p == 0 or later[d]:
                        if rec.op_edge[d] >= 0:
                            leaf[d] = self._ckpt_carry_leaf(rec.op_fp[d], dest[d], rec.op_shape[d], carry[d])
                            carry_t.append(self.tensor(leaf[d]))
                            carry_d.append(d)
                        else:
                            leaf[d] = self._ckpt_leaf(rec.op_fp[d], rec.op_shape[d], rec.op_ids[d], False)
                        temps.append(leaf[d])
                var state = List[Int](capacity=n_state)
                var b_t = List[Tensor]()
                var b_d = List[Int]()
                if p == 0:
                    for k in range(n_state):  # driver-loop: over state tensors (the initial state)
                        state.append(leaf[rec.role[1 + k]])
                else:
                    var bl = List[Int](length=nb, fill=0)
                    for b in range(nb):  # driver-loop: over the distinct boundary tensors (row p - 1)
                        var val = _word_addr(rec.bstore, (p - 1) * rec.n_bd + rec.bd_off[b])
                        var sh = sc.cell.in_shapes[rec.bd_k[b]]
                        if rec.bd_req[(p - 1) * nb + b]:
                            # The boundary step's output is this state too: its stack slice is the first term of
                            # the state's gradient (the plain stack node has the highest index).
                            var pre = rec.y_alias == b
                            if pre:
                                var tb = steps - begin if sc.reverse else begin - 1
                                self._ckpt_copy(upstream.unsafe_offset(tb * y_n), FP(unsafe_from_address=g_cur).unsafe_offset(rec.bd_off[b]), y_n)
                            bl[b] = self._ckpt_carry_leaf(val, _word_addr(g_cur, rec.bd_off[b]), sh, pre)
                            b_t.append(self.tensor(bl[b]))
                            b_d.append(b)
                        else:
                            bl[b] = self._ckpt_leaf(val, sh, False, False)
                        temps.append(bl[b])
                    for k in range(n_state):  # driver-loop: over state tensors
                        state.append(bl[rec.state_bd[k]])
                var params = List[Int](capacity=sc.n_params)
                for j in range(sc.n_params):  # driver-loop: over the bound parameters
                    params.append(leaf[rec.role[params_role + j]])
                var x = List[Tensor]()
                var mask = 0
                var zero = 0
                if sc.has_lengths:
                    var mz = self._scan_mask(leaf[rec.role[lengths_role]], steps, batch, x, temps)
                    mask = mz[0]
                    zero = mz[1]
                var rank_view = self._scan_rank_views(batch)
                var outs_by_time = List[Int](length=steps, fill=0)
                self._scan_steps[custom](sc, rec.key, leaf[rec.role[0]], params, state, begin, end, mask, zero,
                                       rank_view, outs_by_time, temps, step_at)
                step_at = -1
                # The plain stack's columns that touch this segment, in its order (outputs in time order, then the
                # final states), and their seed words; a folded end state's column takes the later segment's row.
                var cols = List[Int]()
                var src = List[FP]()
                var cnt = List[Int]()
                var skip_i = -1
                if not last and rec.y_alias >= 0 and fold[rec.y_alias]:
                    skip_i = end - 1  # the boundary step's output: folded into the boundary row already
                for jj in range(end - begin):  # driver-loop: over the segment's steps, in time order
                    var i = end - 1 - jj if sc.reverse else begin + jj
                    if i == skip_i:
                        continue
                    var t = steps - 1 - i if sc.reverse else i
                    cols.append(outs_by_time[t])
                    src.append(upstream.unsafe_offset(t * y_n))
                    cnt.append(y_n)
                if last:
                    for k in range(n_state):  # driver-loop: over state tensors (the final states)
                        cols.append(state[k])
                        src.append(upstream.unsafe_offset(fin_off[k]))
                        cnt.append(sc.cell.in_shapes[k].count())
                else:
                    for b in range(nb):  # driver-loop: over the distinct boundary tensors (the end state)
                        if fold[b]:
                            cols.append(state[rec.bd_k[b]])
                            src.append(FP(unsafe_from_address=g_next).unsafe_offset(rec.bd_off[b]))
                            cnt.append(sc.cell.in_shapes[rec.bd_k[b]].count())
                var next_fold = List[Bool](length=nb, fill=False)
                if len(cols) > 0:
                    var root = self._pack_columns(cols, temps)
                    temps.append(root)
                    var rt = self.tensor(root)
                    if self.tape.requires_grad(rt):
                        # the carried leaves this segment's columns do not reach are released (nothing written,
                        # nothing zeroed), as the plain graph does not touch them from these steps
                        var asked = List[Tensor](capacity=len(carry_t) + len(b_t))
                        for c in range(len(carry_t)):  # driver-loop: over the carried operand leaves
                            asked.append(carry_t[c])
                        for c in range(len(b_t)):  # driver-loop: over the carried boundary leaves
                            asked.append(b_t[c])
                        var roots: List[Tensor] = [rt]
                        var got = self.tape.reaches(roots, asked)
                        for c in range(len(asked)):  # driver-loop: over the carried leaves
                            if not got[c]:
                                self.tape.release_leaf_gradient(asked[c])
                        var n_words = 0
                        for c in range(len(cnt)):  # driver-loop: over the columns (seed size)
                            n_words += cnt[c]
                        var seed_fp = self.tape.reserve(self.ex, n_words)
                        var at = 0
                        for c in range(len(src)):  # driver-loop: over the columns (one seed copy each)
                            self._ckpt_copy(src[c], seed_fp.unsafe_offset(at), cnt[c])
                            at += cnt[c]
                        var seed = self._ckpt_leaf(Int(seed_fp), ShapeN.matrix(n_words, 1), False, False)
                        temps.append(seed)
                        self._ckpt_tape_backward[custom](rt, self.tensor(seed))
                        for c in range(len(carry_t)):  # driver-loop: over the carried operand leaves
                            if got[c]:
                                carry[carry_d[c]] = True
                        for c in range(len(b_t)):  # driver-loop: over the carried boundary leaves
                            next_fold[b_d[c]] = got[len(carry_t) + c]
                fold = next_fold^
                var swap_row = g_next
                g_next = g_cur
                g_cur = swap_row
                self._drop_temps(temps)
                temps.clear()
        except err:
            self._drop_temps(temps)
            raise _scan_step_error(err, step_at)
        finally:
            swap(held, self.tape)
            swap(held, self.ckpt_tape)
            comptime if custom:
                swap(outer_records, self.cbw.records)
                self.cbw.live = outer_live
    # activation-ckpt end
    # nn-blocks-scan end

    def op_packed(mut self, code: Int, block: Int) raises -> Int:
        """`op` with its arguments in a packed block at address `block`
        (OPS_PACK_* layout): the same checks and the same call."""
        if block == 0:
            raise Error("ops: null argument block")
        var w = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=block)
        var nh = Int(w[unsafe_offset=0])
        var ni = Int(w[unsafe_offset=1])
        var nf = Int(w[unsafe_offset=2])
        if nh < 0 or nh > OPS_PACK_HANDLES or ni < 0 or ni > OPS_PACK_INTS or nf < 0 or nf > OPS_PACK_FLOATS:
            raise Error("ops: the argument block's counts are out of range")
        var hs = List[Int](capacity=nh)
        for i in range(nh):  # small-loop(nh: an op's input handles, at most four): argument parsing, no data
            hs.append(Int(w[unsafe_offset=OPS_PACK_H_WORD + i]))
        var ints = List[Int](capacity=ni)
        for i in range(ni):  # small-loop(ni: an op's integer arguments, at most eight): argument parsing, no data
            ints.append(Int(w[unsafe_offset=OPS_PACK_I_WORD + i]))
        var f = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=block + 8 * OPS_PACK_F_WORD)
        var fs = List[Float32](capacity=nf)
        for i in range(nf):  # small-loop(nf: an op's float arguments, at most four): argument parsing, no data
            fs.append(f[unsafe_offset=i])
        return self.op(code, hs, ints, fs)

    # ------------------------------------------------------------ captured programs
    def _capture_param(self, h: Int, mut p: OpsProgram) raises -> Int:
        """The ref of session tensor h as a parameter of p: an uploaded
        tensor, read in place at each run."""
        var slot = (h & _SLOT_MASK) - 1
        if not self._plain(h):
            if h < _WIDE_TAG:
                raise Error("ops: capture: a tensor the outputs depend on was freed")
            # (audit w1463a: a float64 tensor the program reads that is no input of it: its handle fails the test above, and
            # it was said to be freed. A program's parameters are float32 words and ids, read in place)
            slot = self._slot(h)
            self._refuse_wide(h, "a captured program's parameter")
        if self.owned[slot] == 0:
            raise Error("ops: capture: the outputs depend on a tensor computed before the last reset; "
                        + "name it as an input or compute it again")
        for j in range(len(p.params)):  # driver-loop: over program parameters
            if p.params[j] == h:
                return -(j + 1)
        p.params.append(h)
        p.param_shapes.append(self.shapes[slot])
        # lane x1: carried state is a state parameter (record version 3)
        var kind = self._buffer_kind_of(self.owned[slot])
        while len(p.param_kinds) < len(p.params) - 1:  # driver-loop: over parameter kinds owed by earlier weights
            p.param_kinds.append(PROGRAM_PARAM_WEIGHT)
        p.param_kinds.append(PROGRAM_PARAM_STATE if kind == OPS_BUFFER_STATE else (
            PROGRAM_PARAM_STATE_WORDS if kind == OPS_BUFFER_STATE_WORDS else PROGRAM_PARAM_WEIGHT))
        return -len(p.params)

    def capture(mut self, inputs: List[Int], outputs: List[Int]) raises -> Int:
        """A program of the logged operations that compute `outputs` from
        `inputs` (autograd/program.mojo); returns its id (>= 1). Uploaded
        tensors the outputs read that are not inputs become parameters,
        read in place at each run."""
        if self.tape.is_recording():
            raise Error("ops: capture takes an inference session (Session(record=False))")
        if len(inputs) < 1 or len(outputs) < 1:
            raise Error("ops: capture takes at least one input and one output")
        if self.wide_live > 0:  # lane w1456: a program's inputs and outputs are float32 or ids (one Int compare a capture)
            for k in range(len(inputs)):  # driver-loop: over program inputs
                self._refuse_wide(inputs[k], "a captured program's input")
            for k in range(len(outputs)):  # driver-loop: over program outputs
                self._refuse_wide(outputs[k], "a captured program's output")
        var p = OpsProgram()
        p.n_in = len(inputs)
        var value_of = Dict[Int, Int]()
        for k in range(len(inputs)):  # driver-loop: over program inputs
            var s = self._slot(inputs[k])
            if inputs[k] in value_of:
                raise Error("ops: capture: an input is named twice")
            value_of[inputs[k]] = k
            p.in_shapes.append(self.shapes[s])
            p.in_kinds.append(PROGRAM_IN_IDS if self.int_words[s] else PROGRAM_IN_FLOAT)
        var need = Dict[Int, Int]()
        var any_ids = False
        for k in range(len(outputs)):  # driver-loop: over program outputs
            var s = self._slot(outputs[k])
            p.out_shapes.append(self.shapes[s])
            p.out_ids.append(1 if self.int_words[s] else 0)  # lane w878: an output of int32 words is read as int32
            any_ids = any_ids or self.int_words[s]
            if outputs[k] not in value_of:
                need[outputs[k]] = 1
        if not any_ids:
            p.out_ids.clear()
        # back from the outputs: keep the logged operations they depend on
        var node_count = self.oplog.count()
        var keep = List[Bool](length=node_count, fill=False)
        var back = node_count - 1
        while back >= 0:  # driver-loop: over logged operations, last to first
            var r = self.oplog.res[back]
            if r in need:
                _ = need.pop(r)
                keep[back] = True
                for j in range(self.oplog.h_at[back], self.oplog.h_at[back + 1]):  # driver-loop: over a logged operation input references
                    var h = self.oplog.hs[j]
                    if h not in value_of:
                        need[h] = 1
            back -= 1
        # forward: number the kept operations, in their order
        var literal = 0  # the next of the log's numbers that float32 does not hold
        var literals = len(self.oplog.literals.at)
        for i in range(node_count):  # driver-loop: over logged operations
            if not keep[i]:
                continue
            var code = self.oplog.code[i]
            if program_refuses_node(code, self.oplog.h_at[i + 1] - self.oplog.h_at[i]):
                raise Error("ops: capture: embedding and take read the caller's index array, "
                            + "which a program cannot hold; pass the ids as a tensor (ids) instead")
            p.code.append(code)
            for j in range(self.oplog.h_at[i], self.oplog.h_at[i + 1]):  # driver-loop: over logged operation input references
                var h = self.oplog.hs[j]
                if h in value_of:
                    p.args.append(value_of[h])
                else:
                    var pr = self._capture_param(h, p)
                    value_of[h] = pr
                    p.args.append(pr)
            for j in range(self.oplog.i_at[i], self.oplog.i_at[i + 1]):  # driver-loop: over logged operation integer arguments
                p.ints.append(self.oplog.ints[j])
            while literal < literals and self.oplog.literals.at[literal] < self.oplog.f_at[i]:  # driver-loop: over the numbers of operations left out
                literal += 1
            for j in range(self.oplog.f_at[i], self.oplog.f_at[i + 1]):  # driver-loop: over logged operation float arguments
                if literal < literals and self.oplog.literals.at[literal] == j:
                    p.literals.keep(len(p.fs), self.oplog.fs[j], self.oplog.literals.value[literal])
                    literal += 1
                p.fs.append(self.oplog.fs[j])
            p.end_node()
            value_of[self.oplog.res[i]] = p.n_in + p.n_nodes() - 1
        for o in range(len(outputs)):  # driver-loop: over program outputs
            var h = outputs[o]
            if h in value_of:
                p.outs.append(value_of[h])
            else:
                var pr = self._capture_param(h, p)
                value_of[h] = pr
                p.outs.append(pr)
        return self.add_program(p^)

    def add_program(mut self, var p: OpsProgram) raises -> Int:
        """Register a program (captured, or read from a file with its
        parameters uploaded); returns its id."""
        if self.tape.is_recording():
            raise Error("ops: programs run in an inference session (Session(record=False))")
        self.programs.append(p^)
        self.program_replays.append(List[PreparedInferenceReplay]())
        return len(self.programs)

    def _program_index(self, pid: Int) raises -> Int:
        if pid < 1 or pid > len(self.programs) or not self.programs[pid - 1].live:
            raise Error("ops: program " + String(pid) + " is not a program of this session")
        return pid - 1

    def program(self, pid: Int) raises -> OpsProgram:
        """A copy of program pid's description."""
        return self.programs[self._program_index(pid)].copy()

    def program_free(mut self, pid: Int) raises:
        var pi = self._program_index(pid)
        self.programs[pi] = OpsProgram()
        self.programs[pi].live = False
        self.program_replays[pi].clear()
        self.fnn.free_program(pid)  # lane w1098a: the states a loaded program came with; one length test for any other

    def _leaf(mut self, buf: FP, sh: ShapeN, integer_words: Bool = False) raises -> Int:
        """A temporary handle of a leaf over `buf` on the current tape."""
        var t: Tensor
        if sh.ndim == 2:
            t = self.tape.variable(self.ex, buf, sh.d[0], sh.d[1], False)
        else:
            t = self.tape.variable_nd(self.ex, buf, sh, False)
        var h = self._add(t, 0, False, 0)
        self.int_words[self._slot(h)] = integer_words
        return h

    def _drop_temps(mut self, temps: List[Int]):
        for i in range(len(temps)):  # driver-loop: over a replay's temporary handles
            var slot = (temps[i] & _SLOT_MASK) - 1
            if slot >= 0 and slot < len(self.live) and self.live[slot]:
                self._retire(slot)

    # ------------------------------------------------------------ executor surface
    # Thin public doors for autograd/program_executor.mojo (the per-device
    # ProgramExecutor used by distributed and partitioned programs). Each one
    # forwards to the private helper above unchanged: same launches, same order.
    def drop_temps(mut self, temps: List[Int]):
        """Retire the live handles in `temps` (a replay's temporaries)."""
        self._drop_temps(temps)

    def buffer(self, h: Int) raises -> FP:
        """The session-owned executor buffer of uploaded tensor h (null for
        a computed tensor)."""
        return FP(unsafe_from_address=self.owned[self._slot(h)])

    def is_integer(self, h: Int) raises -> Bool:
        """Whether tensor h's storage holds int32 words (ids)."""
        return self.int_words[self._slot(h)]

    def leaf_nd(mut self, buf: FP, shape: ShapeN, requires_grad: Bool, integer_words: Bool) raises -> Int:
        """A temporary handle of a leaf over the caller's `buf` on the
        current tape (always recorded with `variable_nd`)."""
        var t = self.tape.variable_nd(self.ex, buf, shape, requires_grad)
        var h = self._add(t, 0, requires_grad, 0)
        self.int_words[self._slot(h)] = integer_words
        return h

    def run_op(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        """`op` without the inference log, on whichever tape is in (a trainer's own too): it does not tell the graph of
        an optimizer's step made since (`_settle_steps`), which `op` does."""
        return self._op_run(code, hs, ints, fs)

    def has_gradient(self, h: Int) raises -> Bool:
        """Whether the last backward wrote a gradient for tensor h."""
        return self.tape._nodes[self.tensor(h)._index].grad_ready

    def optimizer_settings(self, o: Int) raises -> _OpsOptimizer:
        """A copy of optimizer o's configuration and schedule (one group:
        a partitioned or distributed program trains one configuration)."""
        return self.opts[self._opt_index_single(o, "a partitioned or distributed program")]

    def optimizer_state_index(self, o: Int, h: Int) raises -> Int:
        """The index of (optimizer o, parameter handle h)'s retained state, or
        -1 when it was never stepped. Allocates nothing."""
        var oi = self._opt_index(o)
        var si = -1
        for k in range(len(self.opt_states)):  # driver-loop: over retained optimizer states
            if self.opt_states[k].opt == oi and self.opt_states[k].param == h:
                si = k
        return si

    def optimizer_state_record(self, i: Int) -> _OpsOptState:
        """A copy of retained optimizer state i (its buffers stay owned by
        the session)."""
        return self.opt_states[i]

    def _program_op[nested: Bool = False](
        mut self, node: Int, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32]
    ) raises -> Int:
        var start = 0
        if self.program_trace.enabled:
            start = Int(perf_counter_ns())
            self.ex.sync()
            self.program_trace.sync_ns += Int(perf_counter_ns()) - start
            self.program_trace.sync_count += 1
            start = Int(perf_counter_ns())
        var h: Int
        try:
            h = self._op_run[nested](code, hs, ints, fs)
        except err:
            var context = String("program node ") + String(node) + " (" + program_op_name(code) + ") inputs=["
            for j in range(len(hs)):  # driver-loop: over failed node's input shapes
                if j > 0:
                    context += ", "
                context += shape_text(self.shapes[self._slot(hs[j])])
            var message = String(err)
            var kind = String("")
            var message_start = 0
            if message.startswith("ValueError: "):
                kind = "ValueError: "
                message_start = 12
            elif message.startswith("TypeError: "):
                kind = "TypeError: "
                message_start = 11
            elif message.startswith("OverflowError: "):
                kind = "OverflowError: "
                message_start = 15
            raise Error(kind + context + "]: " + String(message[byte=message_start:]))
        if self.program_trace.enabled:
            var issued = Int(perf_counter_ns())
            self.ex.sync()
            var waited = Int(perf_counter_ns()) - issued
            self.program_trace.sync_count += 1
            self.program_trace.sync_ns += waited
            self.program_trace.nodes.append(node)
            self.program_trace.codes.append(code)
            self.program_trace.enqueue_ns.append(issued - start)
            self.program_trace.wait_ns.append(waited)
            var shape = self.shapes[self._slot(h)]
            self.program_trace.shapes.append(shape_text(shape))
            self.program_trace.output_bytes.append(shape.count() * 4)
            var reserved = 0
            for j in range(len(self.tape._capacities)):  # driver-loop: over scratch allocation slots, profiling only
                reserved += self.tape._capacities[j] * 4
            self.program_trace.peak_tape_bytes = max(self.program_trace.peak_tape_bytes, reserved)
        return h

    def run_program(mut self, pid: Int, srcs: List[CastIn], dsts: List[FP]) raises:
        """Replay program pid on the caller's input arrays `srcs` and write
        its outputs into `dsts` (each float32, row-major, of the output's
        shape): the inputs are uploaded into the session's scratch tape,
        every node runs through `_op_run` with its recorded arguments (the
        eager call's kernels and words), the parameters are read in place,
        and the scratch tape's storage is kept for the next run."""
        if self.tape.is_recording():
            raise Error("ops: programs run in an inference session (Session(record=False))")
        var pi = self._program_index(pid)
        var n_in = self.programs[pi].n_in
        if len(srcs) != n_in:
            raise Error("ops: this program takes " + String(n_in) + " inputs")
        if len(dsts) != len(self.programs[pi].outs):
            raise Error("ops: this program has " + String(len(self.programs[pi].outs)) + " outputs")
        for k in range(n_in):  # driver-loop: over program inputs
            var sh = self.programs[pi].in_shapes[k]
            srcs[k].check("ops: program input")
            if srcs[k].rows != sh.rows() or srcs[k].cols != sh.cols():
                raise Error("ops: program input " + String(k) + " must have the shape " + shape_text(sh))
        if len(self.program_replays[pi]) == 0:
            self.program_replays[pi].append(PreparedInferenceReplay(
                self.programs[pi], _SLOT_BITS, _SLOT_MASK))
        # Loan private metadata/scratch to this invocation, never aliasing the
        # mutable session during dispatch. Return its capacity on every exit.
        var prepared = self.program_replays[pi].pop()
        try:
            prepared.clear_live()
            for j in range(len(self.programs[pi].params)):  # driver-loop: over program parameters; refresh and validate live ownership once per invocation
                var h = self.programs[pi].params[j]
                var slot = prepared.slots[j]
                var gen = prepared.generations[j]
                if (h <= 0 or slot < 0 or slot >= len(self.live) or not self.live[slot]
                        or self.generation[slot] != gen or self.owned[slot] == 0):
                    raise Error("ops: a parameter of program " + String(pid) + " was freed")
                if not same_shape(self.shapes[slot], self.programs[pi].param_shapes[j]):
                    raise Error("ops: a parameter of program " + String(pid) + " changed shape")
                prepared.buffers.append(self.owned[slot])
                prepared.integer_words.append(self.int_words[slot])
            self._code_check()  # lane w1130a: the losses of the session's own graph, on its own tape (one length test)
            # Scratch tape in; session tape held aside until all handles retire.
            var held = Tape()
            swap(held, self.prog_tape)
            swap(held, self.tape)
            try:
                self.tape.reset()
                self._replay(pi, srcs, dsts, prepared)
            finally:
                self._drop_temps(prepared.temporaries)
                prepared.placement.finish(self.tape)  # lane w1130: the slots back in their order (one test where none moved)
                swap(held, self.tape)
                swap(held, self.prog_tape)
        finally:
            prepared.clear_live()
            self.program_replays[pi].append(prepared^)

    def _replay_nodes[placed: Bool](mut self, pi: Int, mut prepared: PreparedInferenceReplay) raises:
        """Program pi's nodes, in their order, for `_replay`; with `placed` (lane w1130) each hands back the storage of the
        values that die at it (autograd/program_inference_metadata.mojo `SlotPlacement`)."""
        var nn = self.programs[pi].n_nodes()
        for k in range(nn):  # driver-loop: over program nodes
            var code = self.programs[pi].code[k]
            var a0 = self.programs[pi].a_at[k]
            var a1 = self.programs[pi].a_at[k + 1]
            prepared.replay.handles.clear()
            for j in range(a0, a1):  # small-loop(args: a node's input refs): handle lookup, no data
                var rf = self.programs[pi].args[j]
                if rf < 0:
                    prepared.replay.handles.append(prepared.leaves[-rf - 1])
                else:
                    prepared.replay.handles.append(prepared.replay.values[rf])
            var h = self._program_op(k, code, prepared.replay.handles,
                prepared.replay.nodes[k].ints, prepared.replay.nodes[k].fs)
            prepared.temporaries.append(h)
            prepared.replay.values.append(h)
            comptime if placed:
                prepared.placement.ran(self.tape, k, self.programs[pi].n_in + k)

    def _replay_rewritten[placed: Bool](
        mut self, pi: Int, srcs: List[CastIn], dsts: List[FP], mut prepared: PreparedInferenceReplay,
        mut run: RewrittenRun,
    ) raises:
        """`_replay` on the description the graph passes left (lane w1176; `PreparedInferenceReplay.fixed`, made once by
        autograd/program_kept.mojo `program_place_fixed`): `run.program`'s nodes and output references, with its own
        replay inventory. The inputs, the parameters and the outputs' shapes are the captured program's (the passes keep
        the header), so they are read where `_replay` reads them. `run` is held by the caller, outside `prepared` and
        outside this session, for the length of the call. Statement for statement `_replay` and `_replay_nodes`
        otherwise: a twin, because the captured description is the session's own field, which a call that changes the
        session cannot lend."""
        run.replay.values.clear()
        for k in range(len(srcs)):  # driver-loop: over program inputs
            var sh = self.programs[pi].in_shapes[k]
            var buf = self.tape.reserve(self.ex, sh.count())
            if self.programs[pi].in_kinds[k] == PROGRAM_IN_IDS:
                upload_cast_i32(self.ex, buf, srcs[k], "ops: program input")
            else:
                upload_cast(self.ex, buf, srcs[k])
            var h = self._leaf(buf, sh, self.programs[pi].in_kinds[k] == PROGRAM_IN_IDS)
            prepared.temporaries.append(h)
            run.replay.values.append(h)
        for j in range(len(prepared.buffers)):  # driver-loop: over program parameters
            var sh = self.programs[pi].param_shapes[j]
            var integer_words = prepared.integer_words[j]
            var h = self._leaf(FP(unsafe_from_address=prepared.buffers[j]), sh, integer_words)
            prepared.temporaries.append(h)
            prepared.leaves.append(h)
        comptime if placed:
            prepared.placement.begin_first(self.tape, len(srcs))
        var nn = run.program.n_nodes()
        for k in range(nn):  # driver-loop: over the rewritten program's nodes
            run.replay.handles.clear()
            for j in range(run.program.a_at[k], run.program.a_at[k + 1]):  # small-loop(args: a node's input refs)
                var rf = run.program.args[j]
                if rf < 0:
                    run.replay.handles.append(prepared.leaves[-rf - 1])
                else:
                    run.replay.handles.append(run.replay.values[rf])
            var h = self._program_op(run.replay.nodes[k].source, run.program.code[k], run.replay.handles,
                run.replay.nodes[k].ints, run.replay.nodes[k].fs)
            prepared.temporaries.append(h)
            run.replay.values.append(h)
            comptime if placed:
                prepared.placement.ran(self.tape, k, run.program.n_in + k)
        run.replay.handles.clear()
        for k in range(len(dsts)):  # driver-loop: over program outputs
            var rf = run.program.outs[k]
            var h: Int
            if rf < 0:
                h = prepared.leaves[-rf - 1]
            else:
                h = run.replay.values[rf]
            if not same_shape(self.shapes[self._slot(h)], self.programs[pi].out_shapes[k]):
                raise Error("ops: program output " + String(k) + " no longer has its recorded shape")
            run.replay.handles.append(h)
        self.download_all(run.replay.handles, dsts)
        run.replay.handles.clear()  # (no handle of a run stays in the kept inventory: `clear_live` does not see this one)
        run.replay.values.clear()

    def _replay(
        mut self, pi: Int, srcs: List[CastIn], dsts: List[FP], mut prepared: PreparedInferenceReplay,
    ) raises:
        if len(prepared.fixed) > 0:
            # lane w1176: the passes rewrote this program (once, at its first run): the run reads their description. One
            # length test a run for a program no pass fits. The description is lent out of `prepared` for the call
            var lent = List[RewrittenRun]()
            swap(lent, prepared.fixed)
            try:
                if prepared.placement.places():
                    self._replay_rewritten[True](pi, srcs, dsts, prepared, lent[0])
                else:
                    self._replay_rewritten[False](pi, srcs, dsts, prepared, lent[0])
            finally:
                swap(lent, prepared.fixed)
            return
        prepared.replay.values.clear()
        for k in range(len(srcs)):  # driver-loop: over program inputs
            var sh = self.programs[pi].in_shapes[k]
            var buf = self.tape.reserve(self.ex, sh.count())
            if self.programs[pi].in_kinds[k] == PROGRAM_IN_IDS:
                # ids: the int32 words upload_ids gives (embedding and take read them)
                upload_cast_i32(self.ex, buf, srcs[k], "ops: program input")
            else:
                upload_cast(self.ex, buf, srcs[k])
            var h = self._leaf(buf, sh, self.programs[pi].in_kinds[k] == PROGRAM_IN_IDS)
            prepared.temporaries.append(h)
            prepared.replay.values.append(h)
        for j in range(len(prepared.buffers)):  # driver-loop: over program parameters
            var sh = self.programs[pi].param_shapes[j]
            var integer_words = prepared.integer_words[j]
            var h = self._leaf(FP(unsafe_from_address=prepared.buffers[j]), sh, integer_words)
            prepared.temporaries.append(h)
            prepared.leaves.append(h)
        if prepared.placement.places():  # lane w1130: once a run (every parameter's leaf above took no slot of the tape)
            prepared.placement.begin_first(self.tape, len(srcs))
            self._replay_nodes[True](pi, prepared)
        else:
            self._replay_nodes[False](pi, prepared)
        # lane w1122: THE OUTPUTS COME HOME WITH ONE WAIT (`download_all`); before, one wait an output. Their handles go
        # into the replay's own handle list (free now: the last node has run; its capacity is kept from run to run), so
        # no list is made per run. Every output's shape is checked before any is read back
        prepared.replay.handles.clear()
        for k in range(len(dsts)):  # driver-loop: over program outputs
            var rf = self.programs[pi].outs[k]
            var h: Int
            if rf < 0:
                h = prepared.leaves[-rf - 1]
            else:
                h = prepared.replay.values[rf]
            if not same_shape(self.shapes[self._slot(h)], self.programs[pi].out_shapes[k]):
                raise Error("ops: program output " + String(k) + " no longer has its recorded shape")
            prepared.replay.handles.append(h)
        self.download_all(prepared.replay.handles, dsts)

    def metric(mut self, kind: Int, hs: List[Int]) raises -> Float32:
        """A forward-only metric of (y_true, prediction); one value read back."""
        if len(hs) != 2:
            raise Error("ops: a metric takes y_true and a prediction")
        var ys = self._slot(hs[0])
        var ps = self._slot(hs[1])
        var rows = self.rows[ys]
        if self.cols[ys] != 1 or self.rows[ps] != rows:
            raise Error("ops: y_true must be (n, 1) and the prediction must have n rows")
        self._settle_steps()
        var yt_t = self.tensors[ys]
        var yt = self.tape.value_of(self.ex, yt_t)
        var pv_t = self.tensors[ps]
        var pv = self.tape.value_of(self.ex, pv_t)
        var cols = self.cols[ps]
        if kind == OPS_METRIC_ACCURACY:
            if cols == 1:
                return accuracy(self.ex, yt, pv, rows)
            return accuracy_from_scores(self.ex, yt, pv, rows, cols)
        if kind == OPS_METRIC_LOG_LOSS:
            return log_loss(self.ex, yt, pv, rows, cols)
        if kind == OPS_METRIC_ROC_AUC:
            if cols != 1:
                raise Error("ops: roc_auc takes one score column")
            return roc_auc(self.ex, yt, pv, rows)
        raise Error("ops: unknown metric code " + String(kind))

    # nn-blocks-pg begin: optimizer parameter groups (autograd/nn_pg.mojo)
    def _opt_index_single(self, o: Int, what: String) raises -> Int:
        """`_opt_index` for a surface that trains ONE configuration: an
        optimizer with parameter groups is refused by name."""
        var oi = self._opt_index(o)
        if self.opts[oi].pg >= 0:
            raise Error("ValueError: ops: " + what + " takes an optimizer without parameter groups; optimizer "
                        + String(o) + " has parameter groups (update its parameters with Session.step)")
        return oi

    def param_group_optimizer(
        mut self, request: OpsOptimizerRequest, extras: OpsOptimizerExtras,
        group_requests: List[OpsOptimizerRequest], group_extras: List[OpsOptimizerExtras], groups: List[List[Int]],
    ) raises -> Int:
        """A new optimizer with parameter groups; returns its id (>= 1).

        `request` / `extras` are the optimizer-wide settings (its kind, its
        schedule, the gradient clips); group g's settings are
        `group_requests[g]` / `group_extras[g]` (the door fills them from the
        optimizer-wide ones and the group's own keys) and its parameters are
        `groups[g]`. Every setting and every membership is checked before any
        optimizer is added: a refusal leaves the session unchanged. Each group
        becomes a member optimizer of its own (an id after the returned one);
        the table is resolved here, once (autograd/nn_pg.mojo)."""
        var n = len(groups)
        if len(group_requests) != n or len(group_extras) != n:
            raise Error("ops: param_group_optimizer takes one setting per parameter group")
        var table = pg_check_membership(groups)
        for g in range(n):  # driver-loop: over parameter groups (construction, once)
            for i in range(len(groups[g])):  # driver-loop: over one group's parameters (construction, once)
                # a session-owned tensor (made with `tensor`): Program.fit
                # trains captured parameters of an inference session, so
                # requires_grad is checked where the step runs, not here
                if self.owned[self._slot(groups[g][i])] == 0:
                    raise Error("ValueError: ops: param_groups[" + String(g) + "] parameter " + String(i)
                                + " is not a tensor made with Session.tensor")
            var r = group_requests[g]
            var x = group_extras[g]
            if (r.kind != request.kind or r.schedule != request.schedule or r.step_size != request.step_size
                    or r.gamma != request.gamma or x.clip_grad_norm != extras.clip_grad_norm
                    or x.clip_grad_value != extras.clip_grad_value):
                raise Error("ops: param_groups[" + String(g) + "] differs from the optimizer in an optimizer-wide "
                            + "setting (kind, schedule or clip)")
        var head = self._optimizer_entry(request, extras)
        var entries = List[_OpsOptimizer](capacity=n)
        for g in range(n):  # driver-loop: over parameter groups (validation before any change)
            var entry = self._optimizer_entry(group_requests[g], group_extras[g])
            entries.append(entry)
        var first = len(self.opts)
        head.pg = len(self.pg_tables)
        self.opts.append(head)
        for g in range(n):  # driver-loop: over parameter groups (one member optimizer each)
            table.members.append(len(self.opts))
            self.opts.append(entries[g])
        while len(self.opt_state_indices) < len(self.opts):  # driver-loop: over new optimizers' index tables
            self.opt_state_indices.append(Dict[Int, Int]())
        self.pg_tables.append(table^)
        return first + 1

    def _pg_index(self, o: Int) raises -> Int:
        """The table index of grouped optimizer o."""
        var oi = self._opt_index(o)
        var g = self.opts[oi].pg
        if g < 0:
            raise Error("ValueError: ops: optimizer " + String(o) + " has no parameter groups")
        return g

    def _pg_group(self, oi: Int, h: Int, what: String) raises -> Int:
        """The group index of parameter h in grouped optimizer oi."""
        ref table = self.pg_tables[self.opts[oi].pg]
        if h not in table.group_of:
            raise Error("ValueError: ops: " + what + ": the parameter is in no parameter group of optimizer "
                        + String(oi + 1))
        return table.group_of[h]

    def _pg_member(self, oi: Int, h: Int, what: String) raises -> Int:
        """The member optimizer index (opts) of parameter h's group."""
        var gi = self._pg_group(oi, h, what)
        return self.pg_tables[self.opts[oi].pg].members[gi]

    def _pg_scheduler_step(mut self, oi: Int):
        """Every group member at the grouped optimizer's epoch: one schedule
        scales every group's rate (torch's schedulers scale every group)."""
        var g = self.opts[oi].pg
        var epoch = self.opts[oi].epoch
        for k in range(len(self.pg_tables[g].members)):  # driver-loop: over parameter groups
            var m = self.pg_tables[g].members[k]
            self.opts[m].epoch = epoch

    def _pg_rates(self, oi: Int) -> List[Float32]:
        """Each group's learning rate at the schedule's current epoch, once
        per step (a host scalar of each group, never data)."""
        var g = self.opts[oi].pg
        var ngroups = len(self.pg_tables[g].members)
        var rates = List[Float32](capacity=ngroups)
        for k in range(ngroups):  # driver-loop: over parameter groups (one rate each)
            var op = self.opts[self.pg_tables[g].members[k]]
            rates.append(epoch_lr(op.cfg.lr, op.sched, op.sched_step, op.gamma, op.epoch))
        return rates^

    def _pg_step(mut self, oi: Int, hs: List[Int]) raises:
        """`step` of a grouped optimizer: each listed parameter updated by its
        group's member (its settings, its rate, its own state), the
        member's ordinary launches (autograd/nn_pg.mojo). With
        clip_grad_norm, ONE norm over every listed gradient of every group,
        in the order `hs` lists them, and ONE coefficient for all.
        Every parameter is checked before any is updated."""
        var rates = self._pg_rates(oi)
        var slots = List[Int](capacity=len(hs))
        var grads = List[FP](capacity=len(hs))
        var groups_of = List[Int](capacity=len(hs))
        var members_of = List[Int](capacity=len(hs))
        var seen = Dict[Int, Int]()
        var g = self.opts[oi].pg
        for i in range(len(hs)):  # driver-loop: over the step's parameters
            var slot = self._param_slot(hs[i], "step")
            if slot in seen:
                raise Error("ops: step lists a parameter twice")
            seen[slot] = i
            var gi = self._pg_group(oi, hs[i], "step")
            slots.append(slot)
            groups_of.append(gi)
            members_of.append(self.pg_tables[g].members[gi])
        # the gradients after every parameter's group is checked: a parameter in no group is refused in its own
        # words even when an earlier one has no gradient yet (w3-integrate-10: checks/native_tests/nn_pg.mojo row 11
        # read "tensor has no gradient" for the first parameter instead)
        for i in range(len(slots)):  # driver-loop: over the step's parameters
            grads.append(self.tape.gradient(self.tensors[slots[i]]))
        var head_cfg = self.opts[oi].cfg
        if optimizer_clips(head_cfg):
            # The clip across the step's tensors of EVERY group: the fold of
            # autograd/optim.mojo `clip_norm_accumulate` (the norm in the first
            # tensor's cell), then each tensor's update reads that one
            # coefficient (`step_lr_clipped`, one launch a tensor).
            var sis = List[Int](capacity=len(slots))
            for i in range(len(slots)):  # driver-loop: over the step's parameters
                sis.append(self._state_of(members_of[i], hs[i], self.rows[slots[i]] * self.cols[slots[i]]))
            var cells = List[FP](capacity=len(slots))
            var cell = self.opt_states[sis[0]].cell
            for i in range(len(slots)):  # driver-loop: over the step's parameters
                cells.append(cell)
            if head_cfg.clip_global:
                for i in range(len(slots)):  # driver-loop: over the step's parameters (the norm's fold order)
                    var sv = self._state_view(sis[i])
                    clip_norm_accumulate(self.ex, head_cfg, sv, grads[i], self.rows[slots[i]] * self.cols[slots[i]],
                                         cells[i], i, len(slots))
            for i in range(len(slots)):  # driver-loop: over the step's parameters
                var cslot = slots[i]
                var cfg = self.opts[members_of[i]].cfg
                var ct = self.opt_states[sis[i]].t + 1
                var cst = self._state_view(sis[i])
                step_lr_clipped(self.ex, cfg, cst, FP(unsafe_from_address=self.owned[cslot]), grads[i],
                                self.rows[cslot] * self.cols[cslot], ct, rates[groups_of[i]], cells[i])
                self.steps_forget(self.owned[cslot])  # the weights moved: a step op re-checks them
                self.opt_states[sis[i]].t = ct
                self.opt_states[sis[i]].pw1 = cst.pw1
                self.opt_states[sis[i]].pw2 = cst.pw2
                self.opt_states[sis[i]].mu_prod = cst.mu_prod
            self._mark_step(slots^)
            return
        for i in range(len(slots)):  # driver-loop: over the step's parameters
            var slot = slots[i]
            var n = self.rows[slot] * self.cols[slot]
            var si = self._state_of(members_of[i], hs[i], n)
            var t = self.opt_states[si].t + 1
            var st = self._state_view(si)
            var cfg = self.opts[members_of[i]].cfg
            step_lr(self.ex, cfg, st, FP(unsafe_from_address=self.owned[slot]), grads[i], n, t, rates[groups_of[i]])
            self.steps_forget(self.owned[slot])  # the weights moved: a step op re-checks them
            self.opt_states[si].t = t
            self.opt_states[si].pw1 = st.pw1
            self.opt_states[si].pw2 = st.pw2
            self.opt_states[si].mu_prod = st.mu_prod
        self._mark_step(slots^)

    def pg_groups(self, o: Int) raises -> Int:
        """The number of parameter groups of grouped optimizer o."""
        return len(self.pg_tables[self._pg_index(o)].members)

    def pg_group_params(self, o: Int, gi: Int) raises -> List[Int]:
        """Group gi's parameter handles, in the order the group listed them."""
        var g = self._pg_index(o)
        if gi < 0 or gi >= len(self.pg_tables[g].members):
            raise Error("ValueError: ops: optimizer " + String(o) + " has no parameter group " + String(gi))
        var out = List[Int]()
        for k in range(self.pg_tables[g].starts[gi], self.pg_tables[g].starts[gi + 1]):  # driver-loop: over one group's parameters
            out.append(self.pg_tables[g].params[k])
        return out^

    def pg_group_config(self, o: Int, gi: Int) raises -> OptimizerConfig:
        """Group gi's configuration (its base learning rate and settings)."""
        var g = self._pg_index(o)
        if gi < 0 or gi >= len(self.pg_tables[g].members):
            raise Error("ValueError: ops: optimizer " + String(o) + " has no parameter group " + String(gi))
        return self.opts[self.pg_tables[g].members[gi]].cfg

    def pg_learning_rates(self, o: Int) raises -> List[Float32]:
        """Every group's learning rate at the schedule's current epoch."""
        _ = self._pg_index(o)
        return self._pg_rates(o - 1)

    def pg_epoch(self, o: Int) raises -> Int:
        """The schedule's epoch of grouped optimizer o (every group's)."""
        _ = self._pg_index(o)
        return self.opts[o - 1].epoch

    def pg_set_epoch(mut self, o: Int, epoch: Int) raises:
        """Set the schedule's epoch of grouped optimizer o and every group."""
        _ = self._pg_index(o)
        if epoch < 0:
            raise Error("ValueError: ops: the schedule's epoch must be >= 0")
        self.opts[o - 1].epoch = epoch
        self._pg_scheduler_step(o - 1)

    def pg_group_request(self, o: Int, gi: Int) raises -> Tuple[OpsOptimizerRequest, OpsOptimizerExtras]:
        """Group gi's settings as the request that builds them (the base a
        loaded group's keys are applied over)."""
        var g = self._pg_index(o)
        if gi < 0 or gi >= len(self.pg_tables[g].members):
            raise Error("ValueError: ops: optimizer " + String(o) + " has no parameter group " + String(gi))
        var m = self.opts[self.pg_tables[g].members[gi]]
        var c = m.cfg
        var request = OpsOptimizerRequest(c.kind, c.nesterov, m.sched, m.sched_step, c.lr, c.momentum, c.beta1,
                                          c.beta2, c.eps, c.weight_decay, m.gamma, c.dampening)
        var extras = OpsOptimizerExtras(c.alpha, c.centered, c.lr_decay, c.init_acc,
                                        c.clip if c.clip_global else Float32(0), c.clip_value)
        return (request, extras)

    def pg_load_group(
        mut self, o: Int, gi: Int, request: OpsOptimizerRequest, extras: OpsOptimizerExtras, commit: Bool,
    ) raises:
        """Replace group gi's settings (a loaded state dict's group): the
        same checks as construction; the kind, the schedule, the clips and the
        state buffers the group keeps (`optimizer_slots`) must not change, so
        its retained state stays valid. `commit` False checks only (the
        caller checks every group before it changes any)."""
        var g = self._pg_index(o)
        if gi < 0 or gi >= len(self.pg_tables[g].members):
            raise Error("ValueError: ops: optimizer " + String(o) + " has no parameter group " + String(gi))
        var m = self.pg_tables[g].members[gi]
        var entry = self._optimizer_entry(request, extras)
        var now = self.opts[m]
        var head = self.opts[o - 1]
        if (entry.cfg.kind != now.cfg.kind or entry.sched != now.sched or entry.sched_step != now.sched_step
                or entry.gamma != now.gamma or entry.cfg.clip != head.cfg.clip
                or entry.cfg.clip_global != head.cfg.clip_global or entry.cfg.clip_value != head.cfg.clip_value):
            raise Error("ValueError: ops: param_groups[" + String(gi) + "] of the loaded state changes an "
                        + "optimizer-wide setting (kind, schedule or clip)")
        var a = optimizer_slots(entry.cfg)
        var b = optimizer_slots(now.cfg)
        if a[0] != b[0] or a[1] != b[1] or a[2] != b[2]:
            raise Error("ValueError: ops: param_groups[" + String(gi) + "] of the loaded state changes which "
                        + "state buffers the group keeps (momentum or centered); build the optimizer with "
                        + "those settings")
        if entry.cfg.init_acc != now.cfg.init_acc and len(self.opt_state_indices[m]) > 0:
            raise Error("ValueError: ops: param_groups[" + String(gi) + "] of the loaded state changes "
                        + "initial_accumulator_value after its state was made")
        if commit:
            self.opts[m].cfg = entry.cfg
    # nn-blocks-pg end

    # nn-blocks-cbw begin: user-defined backward rules (autograd/nn_cbw.mojo).
    # A custom operation is two captured programs (forward, backward) bound
    # once (cbw_define, or the first replay of a loaded program holding one).
    # A call runs the forward without recording and, in a recording session,
    # records ONE tape node (tag NN_CBW_TAG) whose rule (CbwRules below) runs
    # the backward program on the node's incoming gradient and hands the tape
    # one gradient per input, which the tape accumulates like any other
    # contribution. No Python is called in either direction.
    def cbw_define(mut self, var forward: OpsProgram, var backward: OpsProgram, saved: List[Int], n_out: Int) raises -> Int:
        """Bind a custom operation (the checks of autograd/nn_cbw.mojo
        cbw_bind); returns its id (>= 1). Binding the same pair again returns
        the same id."""
        var op = cbw_bind(forward^, backward^, saved, n_out)
        return self.cbw.add(op^) + 1

    def cbw_call(mut self, op_id: Int, hs: List[Int]) raises -> List[Int]:
        """Call custom operation `op_id` on the tensors `hs`; one handle per
        returned output. It is one OPS_CUSTOM_VJP operation holding both
        programs (an inference session logs it, so a capture holds it and a
        saved program carries both graphs), then, for several outputs, one
        narrow and one reshape per output over its (1, total) result."""
        if op_id < 1 or op_id > len(self.cbw.ops):
            raise Error("ValueError: custom: " + String(op_id) + " is not a custom operation of this session")
        var words = self.cbw.ops[op_id - 1].words.copy()
        var floats = self.cbw.ops[op_id - 1].floats.copy()
        var n_out = self.cbw.ops[op_id - 1].n_out
        var res = self.op(OPS_CUSTOM_VJP, hs, words, floats)
        var outs = List[Int](capacity=n_out)
        if n_out == 1:
            outs.append(res)
            return outs^
        var shapes = self.cbw.last_out_shapes.copy()
        var spec = List[Int]()
        var dims = List[Int]()
        var one = List[Int]()
        for k in range(n_out):  # driver-loop: over the operation's outputs
            spec.clear()
            spec.append(1)
            spec.append(k)
            spec.append(0)
            for j in range(n_out):  # small-loop(n_out: the operation's outputs): narrow sizes
                spec.append(shapes[j].count())
            one.clear()
            one.append(res)
            var piece = self.op(OPS_NARROW, one, spec, List[Float32]())
            dims.clear()
            dims.append(0)
            for j in range(shapes[k].ndim):  # small-loop(ndim: tensor rank, at most 8): shape words
                dims.append(shapes[k].d[j])
            one.clear()
            one.append(piece)
            outs.append(self.op(OPS_RESHAPE_N, one, dims, List[Float32]()))
        return outs^

    def cbw_first_order(self, what: String) raises:
        """Refuse a recorded (create_graph) backward through a custom rule or a checkpointed segment."""
        if self.cbw.holds_rules():
            raise Error("ValueError: custom: " + what + " through a user-defined backward rule or a checkpointed"
                        + " segment is not supported: both are first order only (the engine does not"
                        + " differentiate the backward program or the recompute); call reset() before recording a"
                        + " graph without one")

    def cbw_backward_scalar(mut self, t: Tensor, rules: StepOpRules, accumulate: Bool) raises:
        """The scalar backward of a graph that may hold custom nodes: `rules`
        plus the custom tag (identical to `rules` on every other node)."""
        if len(self.fnn.refusals) > 0:
            self._function_refuse(t)  # lane w878 (one length test per backward of a graph with a custom node)
        var wrapped = CbwRules[Self.E](rules, Int(Pointer(to=self)))
        if self.cbw.ckpt_live:
            # activation-ckpt: the graph holds a checkpointed segment; its rule set wraps this one, and its rule
            # reads the backward's root (one Bool read per wrapped backward; a graph without a custom node or a
            # checkpoint never comes here)
            self.ckpt.root = t._index
            var with_ckpt = CkptRules[Self.E](wrapped, Int(Pointer(to=self)))
            if self.layer_nodes:
                self.tape.backward_scalar_with_rules(self.ex, t, LayerRules[CkptRules[Self.E]](with_ckpt), accumulate)
                return
            self.tape.backward_scalar_with_rules(self.ex, t, with_ckpt, accumulate)
            return
        if self.layer_nodes:
            # session-ops: custom nodes and Sequential layer nodes in one graph
            self.tape.backward_scalar_with_rules(self.ex, t, LayerRules[CbwRules[Self.E]](wrapped), accumulate)
            return
        self.tape.backward_scalar_with_rules(self.ex, t, wrapped, accumulate)

    def cbw_backward_seeded(mut self, t: Tensor, seed: Tensor, accumulate: Bool = False) raises:
        """The seeded first-order backward of a graph that may hold custom
        nodes (StepOpRules: ImportRules plus the step ops' tags)."""
        if len(self.fnn.refusals) > 0:
            self._function_refuse(t)  # lane w878: as in cbw_backward_scalar
        var wrapped = CbwRules[Self.E](StepOpRules(self.steps_address()), Int(Pointer(to=self)))
        if self.cbw.ckpt_live:
            # activation-ckpt: as in cbw_backward_scalar
            self.ckpt.root = t._index
            var with_ckpt = CkptRules[Self.E](wrapped, Int(Pointer(to=self)))
            if self.layer_nodes:
                self.tape.backward_with_rules(self.ex, t, seed, LayerRules[CkptRules[Self.E]](with_ckpt), accumulate)
                return
            self.tape.backward_with_rules(self.ex, t, seed, with_ckpt, accumulate)
            return
        if self.layer_nodes:
            # session-ops: custom nodes and Sequential layer nodes in one graph
            self.tape.backward_with_rules(self.ex, t, seed, LayerRules[CbwRules[Self.E]](wrapped), accumulate)
            return
        self.tape.backward_with_rules(self.ex, t, seed, wrapped, accumulate)

    def stale(mut self, t: Tensor) raises -> Bool:
        """Whether a backward of this session from `t` would be refused because a value it needs was written in place
        after the graph recorded it (`Tape.stale_with`), asked with the session's own rules, so the answer is the one
        `backward` gives (audit of lane w1009: the tape's own `stale` knows no custom node's rule and said stale for
        graphs whose backward runs). The rules: the layers' set over the step ops' set, which answers what a node's
        rule READS exactly as each set a backward of this session is run with does (the custom operation's and the
        checkpoint's wrappers read every value of their one tag, which is what the sets under them answer for it).
        A diagnostic: once per tensor asked about."""
        self._settle_steps()
        return self.tape.stale_with(t, LayerRules[StepOpRules](StepOpRules(self.steps_address())))

    def _cbw_op(mut self, ints: List[Int], fs: List[Float32]) raises -> Int:
        """The bound op a node's words name: one dictionary read, or (a loaded
        program's first replay) decoded, bound and kept."""
        var i = self.cbw.find(ints)
        if i >= 0:
            return i
        var op = cbw_from_words(ints, fs)
        return self.cbw.add(op^)

    def _cbw_forward(mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]) raises -> Int:
        """OPS_CUSTOM_VJP: the forward program on `hs` without recording; in a
        recording session one custom tape node over the inputs (its value the
        output, or the outputs packed in one (1, total) row)."""
        var oi = self._cbw_op(ints, fs)
        return self._cbw_forward_bound(oi, hs, x)

    def _cbw_forward_bound(mut self, oi: Int, hs: List[Int], x: List[Tensor]) raises -> Int:
        var recording = self.tape.is_recording()
        var op = CbwOp()
        swap(op, self.cbw.ops[oi])
        var temps = List[Int]()
        var result = 0
        try:
            result = self._cbw_run_forward(oi, op, hs, x, recording, temps)
        finally:
            if recording:
                self.tape.record()
            swap(op, self.cbw.ops[oi])
            self._drop_temps(temps)
        return result

    def _cbw_run_forward(
        mut self, oi: Int, op: CbwOp, hs: List[Int], x: List[Tensor], recording: Bool, mut temps: List[Int],
    ) raises -> Int:
        var n_in = op.forward.n_in
        if len(hs) != n_in:
            raise Error("ValueError: custom: this custom operation takes " + String(n_in) + " inputs, got "
                        + String(len(hs)))
        for k in range(n_in):  # driver-loop: over the operation's inputs
            var sh = self.shape_nd(hs[k])
            if sh.ndim != op.forward.in_shapes[k].ndim:
                raise Error("ValueError: custom: input " + String(k) + " has shape " + shape_text(sh)
                            + "; the forward program was captured with " + shape_text(op.forward.in_shapes[k])
                            + " (the rank must match)")
            var ids = op.forward.in_kinds[k] == PROGRAM_IN_IDS
            if self.int_words[self._slot(hs[k])] != ids:
                if ids:
                    raise Error("ValueError: custom: input " + String(k) + " must be an ids tensor (Session.ids)")
                raise Error("ValueError: custom: input " + String(k) + " must be a float tensor, not ids")
        if recording:
            self.tape.no_grad()
        var values = List[Int](capacity=n_in + op.forward.n_nodes())
        for k in range(n_in):  # driver-loop: over the operation's inputs
            values.append(hs[k])
        var args = List[Int]()
        for k in range(op.forward.n_nodes()):  # driver-loop: over the forward program's nodes
            args.clear()
            for j in range(op.forward.a_at[k], op.forward.a_at[k + 1]):  # small-loop(args: a node's input refs): handle lookup
                args.append(values[op.forward.args[j]])
            var h = self._program_op[nested=True](k, op.forward.code[k], args, op.f_ints[k], op.f_fs[k])
            temps.append(h)
            values.append(h)
        # every forward output; one the forward returns unchanged from its
        # inputs is copied (a node never shares an input's storage)
        var outs = List[Int](capacity=len(op.forward.outs))
        var no_ints = List[Int]()
        var no_fs = List[Float32]()
        for k in range(len(op.forward.outs)):  # driver-loop: over the forward program's outputs
            var rf = op.forward.outs[k]
            var h = values[rf]
            if rf < n_in:
                args.clear()
                args.append(h)
                h = self._op_run[nested=True](OPS_COPY, args, no_ints, no_fs)
                temps.append(h)
            outs.append(h)
        if recording:
            self.tape.record()
        var n_out = op.n_out
        self.cbw.last_out_shapes.clear()
        var total = 0
        for k in range(n_out):  # driver-loop: over the returned outputs
            var sh = self.shape_nd(outs[k])
            self.cbw.last_out_shapes.append(sh)
            total += sh.count()
        var out_fp: FP
        var out_shape: ShapeN
        var offsets = List[Int](capacity=n_out)
        if n_out == 1:
            var s0 = self._slot(outs[0])  # (audit w1463a: resolved once; `tensor` and `shape_nd` each resolved it)
            var t0 = self.tensors[s0]
            out_fp = self.tape.value_of(self.ex, t0)
            out_shape = self.shapes[s0]
            offsets.append(0)
        else:
            out_fp = self.tape.reserve(self.ex, total)
            var at = 0
            for k in range(n_out):  # driver-loop: over the returned outputs (one copy each into the packed row)
                var tk = self.tensor(outs[k])
                var a = Args()
                a.p0 = self.tape.value_of(self.ex, tk)
                a.p1 = out_fp.unsafe_offset(at)
                var n = self.cbw.last_out_shapes[k].count()
                self.ex.launch[OP_COPY](a, n)
                offsets.append(at)
                at += n
            out_shape = ShapeN.matrix(1, total)
        if not recording:
            if n_out == 1:
                # the forward's own result: kept, not dropped with the temporaries
                for j in range(len(temps)):  # driver-loop: over this call's temporary handles
                    if temps[j] == outs[0]:
                        temps[j] = temps[len(temps) - 1]
                        _ = temps.pop()
                        break
                return outs[0]
            return self._constant(out_fp, 1, total, 0)
        var rec = CbwRecord()
        rec.op = oi
        rec.out_shapes = self.cbw.last_out_shapes.copy()
        rec.out_offsets = offsets^
        for k in range(n_in):  # driver-loop: over the operation's inputs
            rec.in_shapes.append(self.shape_nd(hs[k]))
        for j in range(len(op.saved)):  # driver-loop: over the saved tensors
            var sj = self._slot(outs[op.saved[j]])  # (audit w1463a: resolved once a saved tensor, where it was three times)
            var ts = self.tensors[sj]
            var fp = self.tape.value_of(self.ex, ts)
            rec.saved.append(Int(fp))
            rec.saved_shapes.append(self.shapes[sj])
            rec.saved_words.append(self.int_words[sj])
        # lane w1456: which of them hold float64 numbers, and the outputs and the inputs (`CbwRecord.wide`), in a
        # session that holds a float64 tensor. (Audit w1463a: every other session's recorded custom node pays this Int
        # compare and the Bool below, and no longer the second resolving of its one output above, five compares)
        var wide_out = False
        if self.wide_live > 0:
            wide_out = self._cbw_wide_record(op, rec, hs, outs)
        # Records live with the graph: a reset tape (Program.fit resets it per
        # batch; Session.reset clears them) restarts its node indices, so a
        # node index at or below the last record's starts a new graph.
        var node = len(self.tape._nodes)
        var last = len(self.cbw.records) - 1
        if last >= 0 and node <= self.cbw.records[last].node:
            self.cbw.records.clear()
        rec.node = node
        var saved_args = Args()
        saved_args.i0 = len(self.cbw.records)
        saved_args.i1 = node
        self.cbw.records.append(rec^)
        self.cbw.live = True  # what `holds_rules` reads (one word, as the record count was)
        var t = self.tape.custom_nd(self.ex, x, out_fp, out_shape, NN_CBW_TAG, saved_args)
        if t._index != node:
            raise Error("custom: the tape recorded the custom node at an unexpected index")
        if wide_out:
            # lane w1456: the node's value is float64 numbers: marked for the session and for the tape, which then adds
            # its gradient's contributions as float64 numbers
            var wide_h = self._add(t, 0, False, 0)
            return self._mark_wide(wide_h)
        return self._add(t, 0, False, 0)

    def _cbw_wide_record(self, op: CbwOp, mut rec: CbwRecord, hs: List[Int], outs: List[Int]) raises -> Bool:
        """Lane w1456: `CbwRecord.wide` of one recorded custom node: a Bool a saved tensor, an output and an input,
        empty when none of them holds float64 numbers. True: the node's one output is wide. An operation of several
        outputs answers them packed in one row, whose gradient the tape adds in one width: refused in words where one
        of them is wide. Reached only in a session that holds a float64 tensor."""
        var marks = List[Bool](capacity=len(op.saved) + op.n_out + len(hs))
        var some = False
        for j in range(len(op.saved)):  # driver-loop: over the saved tensors
            marks.append(self._is_wide(self._slot(outs[op.saved[j]])))
            some = some or marks[len(marks) - 1]
        var wide_out = False
        for k in range(op.n_out):  # driver-loop: over the returned outputs
            marks.append(self._is_wide(self._slot(outs[k])))
            wide_out = wide_out or marks[len(marks) - 1]
        for k in range(len(hs)):  # driver-loop: over the operation's inputs
            marks.append(self._is_wide(self._slot(hs[k])))
            some = some or marks[len(marks) - 1]
        if wide_out and op.n_out != 1:
            raise Error("TypeError: custom: a custom operation with several results answers float32 tensors; one of "
                        + "them holds float64 numbers: cast it inside the forward program, or return it alone")
        if some or wide_out:
            rec.wide = marks^
        return wide_out

    def _cbw_apply(mut self, ri: Int, node: Int, upstream: FP, gradients: List[FP]) raises:
        """The rule of custom node `node` (record `ri`): the backward program on
        the saved tensors and the incoming gradient, on the rules' own scratch
        tape (`cbw_tape`), each gradient copied into its destination (the tape
        adds it to the input's other contributions). Called by CbwRules.apply
        while the session's tape runs its backward: the tape is moved aside for
        the call and put back word for word, as Session.run_program does with
        `prog_tape` (which this never touches, so a fit's or a replay's swap
        of it is not disturbed)."""
        if ri < 0 or ri >= len(self.cbw.records) or self.cbw.records[ri].node != node:
            raise Error("ValueError: custom: the recorded graph no longer holds this custom operation's saved "
                        + "tensors; run its forward again")
        var rec = CbwRecord()
        swap(rec, self.cbw.records[ri])
        var oi = rec.op
        var op = CbwOp()
        swap(op, self.cbw.ops[oi])
        var held = Tape()
        swap(held, self.cbw_tape)
        swap(held, self.tape)
        var temps = List[Int]()
        var failure = String("")  # audit w1100b: `CbwOp.failed` and the error itself
        try:
            self.tape.reset()
            self.tape.no_grad()
            self._cbw_run_backward(op, rec, upstream, gradients, temps)
        except error:
            if op.failed.byte_length() == 0:
                raise error^
            failure = op.failed + ". The error: " + String(error)
        finally:
            self._drop_temps(temps)
            swap(held, self.tape)
            swap(held, self.cbw_tape)
            swap(op, self.cbw.ops[oi])
            swap(rec, self.cbw.records[ri])
        if failure.byte_length() > 0:
            # (one length test a custom node's backward) this node wrote no gradient (`_cbw_run_backward` copies them out
            # last), and what other branches of the graph had already added to a leaf is half a sum: every leaf's is
            # forgotten, so that it reads as "no gradient" and never as a number
            for i in range(len(self.tape._nodes)):  # driver-loop: over graph nodes, on the way to the error
                if self.tape._nodes[i].requires_grad:
                    self.tape._nodes[i].grad_ready = False
            raise Error(failure)

    def _cbw_width(self, j: Int, i: Int, h: Int, wide_in: Bool) raises:
        """Lane w1456's refusal of gradient j (tensor h) of a custom node whose width is not its input i's (`wide_in`:
        the input holds float64 numbers). Reached for a node recorded with a float64 tensor, and on the failing side
        of a gradient's handle test (lane w1463)."""
        if self._is_wide(self._slot(h)) != wide_in:
            raise Error("TypeError: custom: the backward program's gradient " + String(j) + " holds "
                        + (String("float32") if wide_in else String("float64")) + " numbers; input " + String(i)
                        + " holds " + (String("float64") if wide_in else String("float32"))
                        + " ones: cast the gradient to its input's width")

    def _cbw_run_backward(
        mut self, op: CbwOp, rec: CbwRecord, upstream: FP, gradients: List[FP], mut temps: List[Int],
    ) raises:
        var values = List[Int](capacity=op.backward.n_in + op.backward.n_nodes())
        for j in range(len(rec.saved)):  # driver-loop: over the saved tensors
            var h = self._leaf(FP(unsafe_from_address=rec.saved[j]), rec.saved_shapes[j], rec.saved_words[j])
            temps.append(h)
            values.append(h)
        if rec.state_record >= 0:  # lane w914: the first saved tensor is a layer's state (one compare a custom node)
            var s0 = self._slot(values[0])
            self.fnn.attached[s0] = FnAttach(self.generation[s0], rec.state_record, rec.state_serial, rec.state_output)
        for k in range(op.n_out):  # driver-loop: over the incoming gradients, one per output
            var g = upstream.unsafe_offset(rec.out_offsets[k])
            var h = self._leaf(g, rec.out_shapes[k])
            temps.append(h)
            values.append(h)
        # lane w1456: the node was recorded with a float64 tensor among its saved tensors, outputs or inputs
        # (`CbwRecord.wide`: the saved ones' marks first, then the outputs', then the inputs'). Lane w1463: ONE length
        # test a custom node's backward, here, in the place of a Bool a saved tensor and an output and a count a
        # gradient: a node without one runs the statements it ran before lane w1456
        var marked = len(rec.wide) > 0
        if marked:
            for j in range(len(rec.saved) + op.n_out):  # driver-loop: over the saved tensors and the incoming gradients
                if rec.wide[j]:
                    # (the gradient of a float64 output is float64 numbers: the tape added it so)
                    values[j] = self._mark_wide(values[j])
        var args = List[Int]()
        for k in range(op.backward.n_nodes()):  # driver-loop: over the backward program's nodes
            args.clear()
            for j in range(op.backward.a_at[k], op.backward.a_at[k + 1]):  # small-loop(args: a node's input refs): handle lookup
                args.append(values[op.backward.args[j]])
            var h = self._program_op[nested=True](k, op.backward.code[k], args, op.b_ints[k], op.b_fs[k])
            temps.append(h)
            values.append(h)
        if marked:
            # lane w1456: a gradient has its input's width (float64 numbers for a float64 input, float32 for every
            # other): the tape adds it to that input's other contributions in that width. Lane w1463: of a node
            # recorded with a float64 tensor, asked here for every gradient before any is copied out (the branch is
            # chosen once a node, before the loop over its gradients)
            for j in range(len(op.grad_inputs)):  # driver-loop: over the differentiable inputs
                self._cbw_width(j, op.grad_inputs[j], values[op.backward.outs[j]],
                                rec.wide[len(rec.saved) + op.n_out + op.grad_inputs[j]])
        for j in range(len(op.grad_inputs)):  # driver-loop: over the differentiable inputs
            var i = op.grad_inputs[j]
            var h = values[op.backward.outs[j]]
            # (audit w1463a: the handle is resolved once a gradient, where its shape, its kind and its tensor each
            # resolved it: what that saves, ten compares a gradient, is more than the length test `marked` above costs a
            # node. On the one test's failing side, of a node recorded without a float64 tensor, a gradient of float64
            # numbers is refused in lane w1456's words, before its shape, which counts two words a number, is compared)
            var s: Int
            if self._plain(h):
                s = (h & _SLOT_MASK) - 1
            else:
                if not marked:
                    self._cbw_width(j, i, h, False)
                s = self._slot(h)
            var sh = self.shapes[s]
            if not same_shape(sh, rec.in_shapes[i]):
                raise Error("ValueError: custom: the backward program's gradient " + String(j) + " has shape "
                            + shape_text(sh) + " at run time; input " + String(i) + " has shape "
                            + shape_text(rec.in_shapes[i]))
            if self.int_words[s]:
                raise Error("ValueError: custom: the backward program's gradient " + String(j)
                            + " holds integer words, not float values")
            var tg = self.tensors[s]
            var a = Args()
            a.p0 = self.tape.value_of(self.ex, tg)
            a.p1 = gradients[i]
            self.ex.launch[OP_COPY](a, sh.count())
    # nn-blocks-cbw end

    # lane w1418 begin: THE RECORDED PULL OF A GRAPH THAT HOLDS CUSTOM NODES (lanes w1261 and w1401: the statements
    # stood in autograd/pull_recorded.mojo as functions of a session; that module's note says what is served and what
    # is refused, and its functions forward here), A RECORDED BACKWARD THROUGH SUCH A GRAPH (create_graph=True), and THE
    # PULL OF A PROGRAM AS ONE OPERATION (autograd/program_pull.mojo). They are methods because the operation runner
    # reaches the last one, and a module this file imports cannot name the session (the note of autograd/nn_cbw.mojo).
    # NO FUNCTION REACHES ITSELF (AGENTS.md part 6): the operation runner reaches `_pull_node[0]` on its no-match path,
    # in its own instance alone; a pull's replay runs its nodes through `_recorded_node` (a call of the library through
    # the doors a caller's call takes, every other operation through the NESTED instance of the runner, which has no
    # branch for a pull) and a pull inside a pull through the next LEVEL's instance. Reached by a call that asks a
    # product J v, a second derivative, a recorded backward of a graph with a custom node, or a derived program's run:
    # never by a first-order backward and never by a program that holds no pull.
    def _node_function(self, node: Int) -> String:
        """The public function whose answer the custom node `node` of the recorded graph carries, "a custom operation"
        where the node is none's (Session.custom_op). On the way to a refusal alone: one walk of the session's live
        tensors."""
        for slot in range(len(self.live)):  # small-loop(the session's tensors, on the way to an error)
            if (not self.live[slot] or self.tensors[slot]._index != node
                    or self.tensors[slot]._generation != self.tape._generation):
                continue
            var ri = self.fnn.record_of(slot, self.generation[slot])
            if ri >= 0:
                return String("the function '") + self.fnn.records[ri].name + "'"
        return String("a custom operation")

    def _saved_of_graph(
        mut self, node: Int, op: CbwOp, rec: CbwRecord, j: Int, mut temps: List[Int],
    ) raises -> Int:
        """SAVED TENSOR j OF A CUSTOM NODE AS THE TENSOR OF THE GRAPH IT IS (lane w1401; autograd/pull_recorded.mojo,
        BOUND): a temporary handle of
          the node's own tensor     where the rule kept the operation's answer (`RuleBuild.keep_answer`: saved entry 0,
                                    or the forward output that is the answer's own reference)
          the node's input i        where the rule kept that input unchanged (`RuleBuild.keep_input`: a forward output
                                    that is the forward's input i)
          a constant leaf           where the saved words are whole numbers (a place, a count, a mask: nothing moves
                                    with the inputs between their jumps)
          the value made again      lane w1418 (audit w1408's task T3): where the rule kept a value its FORWARD PROGRAM
                                    computed: another output of the same call (`RuleBuild.keep_output`, `keep_kept`), an
                                    attribute a fit holds (autograd/member_rule_kit.mojo `member_keep`), anything made
                                    of them: the forward's nodes that lead to it, run again RECORDED on the graph's own
                                    tensors (`_saved_replayed`), so that it is a tensor of the graph that moves with the
                                    inputs by the rules of what made it: a further output by that output's rule, a
                                    fitted attribute by the rule of the attribute's own node (the fit's rule: the
                                    implicit piece, autograd/function_rule_implicit.mojo, where the fit is a converged
                                    solve)
        so the recorded backward program moves with the node's inputs, and a backward of it is a second derivative.
        REFUSED, in words that name the function, by the backward that follows (`_function_refuse`): a value made again
        through a function that has no derivative rule in an argument that moves (an output or an attribute without a
        rule). Never taken for a constant: that would drop a term of the second derivative without a word. Once a saved
        tensor of a custom node of a call that asks a second derivative."""
        if rec.saved_words[j]:
            return self._leaf(FP(unsafe_from_address=rec.saved[j]), rec.saved_shapes[j], True)
        var which = op.saved[j]
        var origin = op.forward.outs[which]
        var here = self.tape._nodes[node]
        var bound_to = -1
        if which < op.n_out or origin == op.forward.outs[0]:
            bound_to = node
        elif origin >= 0 and origin < op.forward.n_in and origin < here.count:
            bound_to = self.tape._parents[here.start + origin]
        if bound_to < 0:
            var again = self._saved_replayed(node, op, origin, temps)
            if again != 0:
                var shaped = self.tensor(again)
                if self.tape.shape_of(shaped).same(rec.saved_shapes[j]):
                    return again
                temps.append(again)
                var viewed = self.tape.view_nd(self.ex, shaped, rec.saved_shapes[j])
                return self._add(viewed, 0, False, 0)
            var name = self._node_function(node)
            raise Error("ValueError: a second derivative through " + name
                        + " is not served: its derivative rule reads a value beside the call's inputs and its answer (saved "
                        + "tensor " + String(j) + "), which the recorded graph does not hold as a tensor, so the rule's "
                        + "derivative is not known. The first derivative and products J v are served; take the second "
                        + "derivative by differences of the gradient (differentiate.jacobian of the gradient's program)")
        var t = self.tape._handle(bound_to)
        if not self.tape.shape_of(t).same(rec.saved_shapes[j]):
            t = self.tape.view_nd(self.ex, t, rec.saved_shapes[j])
        return self._add(t, 0, False, 0)

    def _graph_handle(mut self, at: Int, ids: Bool, mut temps: List[Int]) raises -> Int:
        """A session handle of node `at` of the recorded graph: the live one a function node made, where there is one
        (what a function kept beside its answer, its further outputs and a state's attributes, is found by that
        handle's own slot: `FnNodes.attached`); else a temporary one, into `temps`. One walk of the session's live
        tensors, on the way to a second derivative alone."""
        for slot in range(len(self.live)):  # small-loop(the session's tensors, once a value a rule's forward reads)
            if (self.live[slot] and self.tensors[slot]._index == at
                    and self.tensors[slot]._generation == self.tape._generation
                    and self.fnn.record_of(slot, self.generation[slot]) >= 0):
                # (lane w1463: the handle its holders know it by: one length compare a found handle, on the way to a
                # second derivative alone, where this made the ordinary handle of any slot)
                return self._handle_of(slot)
        var t = self.tape._handle(at)
        var h = self._add(t, 0, False, 0)
        self.int_words[self._slot(h)] = ids
        temps.append(h)
        return h

    def _saved_replayed(mut self, node: Int, op: CbwOp, origin: Int, mut temps: List[Int]) raises -> Int:
        """Lane w1418 (audit w1408's task T3): the value `origin` of the FORWARD program of custom node `node`, MADE
        AGAIN AS A TENSOR OF THE GRAPH: the forward's nodes it depends on, in their order, each run recorded
        (`_recorded_node`) on the graph's own tensors: the forward's input i is the node's input i, and the input that
        is the operation's answer is the node itself, which carries the operation's own rule. So the value moves with
        the node's inputs by the rules of what made it: OPS_FUNCTION_OUTPUT [k] of the answer is the caller's own
        further output k (the RESULT the session kept, no second call: `_function_output`, bound by that output's rule);
        a read of a fitted attribute is the attribute's own node on the graph's state, with the attribute's rule; a
        session operation is recorded as it is. A call that has no rule in an argument that moves is listed as every
        such call is (`FnNodes.refusals`), and the backward that needs it refuses in words that name it. The
        handle of the value (the caller's to drop); its intermediate handles into `temps`. 0: `origin` is an input
        of the forward that the node has no edge for. What runs again: the forward's own nodes on the way to the
        value (a further output: none; an attribute: its one read). Once a saved tensor of a call that asks a second
        derivative."""
        var first = op.forward.n_in
        if origin < first:
            return 0
        var here = self.tape._nodes[node]
        var last = origin - first
        var needed = List[Bool](length=last + 1, fill=False)
        needed[last] = True
        var back = last
        while back >= 0:  # driver-loop: over the forward's nodes up to the value, the last first (which it depends on)
            if needed[back]:
                for j in range(op.forward.a_at[back], op.forward.a_at[back + 1]):  # small-loop(a node's input refs)
                    if op.forward.args[j] >= first:
                        needed[op.forward.args[j] - first] = True
            back -= 1
        var values = List[Int](length=first + last + 1, fill=0)
        var args = List[Int]()
        for k in range(last + 1):  # driver-loop: over the forward's nodes up to the value
            if not needed[k]:
                continue
            args.clear()
            for j in range(op.forward.a_at[k], op.forward.a_at[k + 1]):  # small-loop(a node's input refs)
                var rf = op.forward.args[j]
                if rf < 0:
                    return 0
                if rf < first and values[rf] == 0:
                    var at = node
                    if rf != op.forward.outs[0]:
                        if rf >= here.count:
                            return 0
                        at = self.tape._parents[here.start + rf]
                    values[rf] = self._graph_handle(at, op.forward.in_kinds[rf] == PROGRAM_IN_IDS, temps)
                args.append(values[rf])
            var h = self._recorded_node(k, op.forward.code[k], args, op.f_ints[k], op.f_fs[k])
            values[first + k] = h
            if k != last:
                temps.append(h)
        return values[origin]

    def _recorded_node(mut self, k: Int, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        """Node k of a program replayed RECORDED inside a pull (`_rule_recorded`: a rule's backward program; `_pull_run`:
        the program a pull holds): a call of the library, and one more output of one, through the doors a caller's own
        call takes, so that its derivative rule is recorded with it (`_function_node`, `_function_output`); every other
        operation through the nested instance of the program's operation runner, which records it as the caller's
        instance does and holds no branch that reaches a pull (the block's note). A rule's program and a program a pull
        holds have none of the operations the nested instance lacks (a scan, a checkpointed segment, a custom
        operation, a chain: refused where each is bound or decoded)."""
        if code == OPS_FUNCTION or code == OPS_FUNCTION_OUTPUT:
            var x = List[Tensor](capacity=len(hs))
            for i in range(len(hs)):  # small-loop(a call's input handles)
                # (lane w1463: `tensor`'s statements. Audit w1463a: on the handle test's failing side the call is made
                # by the function nodes' float64 instances, as `_op_run_wide` makes it; the float64 tensor was refused,
                # where lane w1456 served it: a rule whose program widens a value and calls the library in float64, run
                # recorded for a second derivative. Not through `_op_run_wide` itself, whose instance for a caller's
                # operation reaches a pull, and so this function: AGENTS.md part 6)
                if not self._plain(hs[i]):
                    x.clear()
                    for j in range(len(hs)):  # small-loop(the same handles, each resolved afresh)
                        x.append(self.tensor(hs[j]))
                    if code == OPS_FUNCTION:
                        return self._function_node[False, True](hs, ints, fs, x)
                    return self._function_output[False, True](hs, ints, fs, x)
                x.append(self.tensors[(hs[i] & _SLOT_MASK) - 1])
            if code == OPS_FUNCTION:
                return self._function_node(hs, ints, fs, x)
            return self._function_output(hs, ints, fs, x)
        return self._program_op[nested=True](k, code, hs, ints, fs)

    def _rule_recorded[BOUND: Bool](
        mut self, node: Int, ri: Int, upstream: Tensor, mut temps: List[Int], mut edges: List[Int],
        mut made: List[Tensor],
    ) raises:
        """The rule of custom node `node` (record `ri`) as RECORDED operations of the session's tape: its backward
        program over the saved tensors and the incoming gradient `upstream` (a tensor of the graph), each node through
        `_recorded_node` with recording on. Into `edges` and `made`: the node's input of each gradient and that gradient
        as a tensor of the graph. The statements of `_cbw_run_backward`, less its scratch tape and its copies out.
        The record and the bound operation are COPIED: a function node of the backward program may bind and run a custom
        operation of its own while this runs, which appends to both lists. Once a custom node of a call.
        BOUND (autograd/pull_recorded.mojo): False, the saved tensors are constants; True, each is the tensor of the
        graph it is (`_saved_of_graph`). The False form compiles to the statements it had."""
        if ri < 0 or ri >= len(self.cbw.records) or self.cbw.records[ri].node != node:
            raise Error("ValueError: custom: the recorded graph no longer holds this custom operation's saved "
                        + "tensors; run its forward again")
        var rec = self.cbw.records[ri].copy()
        var op = self.cbw.ops[rec.op].copy()
        if op.n_out != 1 or rec.state_record >= 0:
            # (the words on the way to the refusal alone; a node that is served pays the two compares it paid)
            var what = String("a layer whose rule reads its state is not served")
            if op.n_out != 1:
                what = ("a custom operation of " + String(op.n_out) + " outputs is not served: its rule is run again for a "
                        + "second derivative only where it answers one output")
            var asked = String("ValueError: a product with the Jacobian of a program (J v) through ")
            var instead = String("; ask the Jacobian by rows")
            comptime if BOUND:
                asked = String("ValueError: a second derivative through ")
                instead = String("")
            raise Error(asked + what + instead)
        comptime if BOUND:
            # lane w1439 (audit w1430, T8): a rule that is its function's derivative on a surface or at a choice of
            # its arguments alone (autograd/rule_door.mojo RULE_T_ONCE) is not differentiated: what that would answer
            # is not the function's second derivative off the surface. One length test a custom node of a walk that
            # binds the rules to the graph; the other walk (a product with the Jacobian: the saved tensors are
            # constants) compiles to the statements it had
            if op.once.byte_length() > 0:
                raise Error("ValueError: a second derivative through the function '" + op.once + "' is not served: its "
                            + "derivative rule is the function's derivative on a surface or at a choice of its "
                            + "arguments alone (a rotation matrix, a point of the sphere, the level points of an "
                            + "error, fitted coefficients held, a sum or an integral cut short), and the derivative "
                            + "of that rule is not the function's second derivative")
        var values = List[Int](capacity=op.backward.n_in + op.backward.n_nodes())
        for j in range(len(rec.saved)):  # driver-loop: over the saved tensors (a leaf each, no data; BOUND: a handle each)
            var h = 0
            comptime if BOUND:
                h = self._saved_of_graph(node, op, rec, j, temps)
            else:
                h = self._leaf(FP(unsafe_from_address=rec.saved[j]), rec.saved_shapes[j], rec.saved_words[j])
            temps.append(h)
            values.append(h)
        var g = upstream
        if not self.tape.shape_of(g).same(rec.out_shapes[0]):
            g = self.tape.view_nd(self.ex, g, rec.out_shapes[0])
        var hg = self._add(g, 0, False, 0)
        temps.append(hg)
        values.append(hg)
        var args = List[Int]()
        for k in range(op.backward.n_nodes()):  # driver-loop: over the backward program's nodes
            args.clear()
            for j in range(op.backward.a_at[k], op.backward.a_at[k + 1]):  # small-loop(args: a node's input refs)
                args.append(values[op.backward.args[j]])
            var h = self._recorded_node(k, op.backward.code[k], args, op.b_ints[k], op.b_fs[k])
            temps.append(h)
            values.append(h)
        for j in range(len(op.grad_inputs)):  # driver-loop: over the differentiable inputs
            var i = op.grad_inputs[j]
            var h = values[op.backward.outs[j]]
            var sh = self.shape_nd(h)
            if not same_shape(sh, rec.in_shapes[i]):
                raise Error("ValueError: custom: the backward program's gradient " + String(j) + " has shape "
                            + shape_text(sh) + " at run time; input " + String(i) + " has shape "
                            + shape_text(rec.in_shapes[i]))
            if self.int_words[self._slot(h)]:
                raise Error("ValueError: custom: the backward program's gradient " + String(j)
                            + " holds integer words, not float values")
            edges.append(i)
            made.append(self.tensor(h))

    def _pull_recorded[BOUND: Bool](
        mut self, output: Tensor, seed: Tensor, mut temps: List[Int], asked: List[Bool], constants: Bool,
    ) raises -> List[Int]:
        """The pull of `seed` (the output's shape) through the graph of `output`, RECORDED: by node of the graph as it
        stood at the call, the node that holds its gradient (-1: none reaches it). autograd/pull_recorded.mojo THE WALK.
        BOUND: `_rule_recorded`'s (a custom node's saved tensors are the graph's own: the recorded pull is a function of
        the inputs too).
        `asked` (lane w1418; empty: every value that requires a gradient): one Bool a node of the graph
        (autograd/asked_gradients.mojo `asked_flags`): no operation is recorded into a value it does not mark, as
        autograd/higher.mojo `backward_recorded_to` narrows; every value keeps its flag, so what is recorded still
        moves with every input.
        `constants` (lane w1418; a caller that asks the pull in its SEED alone, BOUND False): the values of the graph
        the pull walks require no gradient from here on, so that nothing recorded here depends on them and a backward
        of what is recorded computes the terms through the seed and no other (a second derivative nobody reads is
        not computed). One store a walked node, for a caller that says so."""
        self._wide_first_order("a recorded pull")  # lane w1456: one Int compare a recorded pull
        var root = self.tape._check(output)
        var s_at = self.tape._check(seed)
        var active = List[Bool]()
        var consumers = List[Int]()
        self.tape._mark_active(root, active, consumers)
        if len(asked) > 0:
            for i in range(root + 1):  # driver-loop: over graph nodes
                active[i] = active[i] and asked[i]
        # the refusals of a kind before any launch (a tape kind below CUSTOM without a recorded rule is `lower_vjp`'s)
        for i in range(root + 1):  # driver-loop: over graph nodes
            if not active[i]:
                continue
            var kind = self.tape._nodes[i].op
            if kind >= CUSTOM and kind != CUSTOM + NN_CBW_TAG and kind != CUSTOM + LAYER_NORM:
                # lane w1301: an import-family elementwise node with a recorded form goes to `lower_vjp` as a tape kind does
                # (lane w1301c: and so does a node of the rank-N family, autograd/higher_rankn.mojo)
                if not import_recorded(kind, self.tape._nodes[i].saved) and not rankn_recorded(kind):
                    # lane w1439: an asked tensor that is itself this node's answer ends the walk here (`goes_on`):
                    # its rule is not needed. Asked on the way to the refusal alone
                    if len(asked) > 0 and not goes_on(self.tape, active, i):
                        continue
                    raise Error(higher_refusal(kind))
        if constants:
            for i in range(root + 1):  # driver-loop: over graph nodes (one store a walked node)
                if active[i]:
                    self.tape._nodes[i].requires_grad = False
        var grad_node = List[Int](length=len(self.tape._nodes), fill=-1)
        grad_node[root] = s_at
        var edges = List[Int]()
        var made = List[Tensor]()
        for reverse in range(root + 1):  # driver-loop: over graph nodes, reverse creation order
            var i = root - reverse
            if not active[i]:
                continue
            var n = self.tape._nodes[i]
            if n.op == LEAF:
                continue
            if grad_node[i] < 0:
                raise Error("autograd: internal: an active node has no recorded gradient")
            var upstream = self.tape._handle(grad_node[i])
            edges.clear()
            made.clear()
            if n.op == CUSTOM + NN_CBW_TAG:
                # lane w1439: a custom node none of whose inputs is active (an asked tensor that is this node's own
                # answer) has its rule run for nothing, every contribution dropped below: passed over, as a leaf is.
                # One walk of the node's inputs a custom node; a tape kind's node pays nothing
                if not goes_on(self.tape, active, i):
                    continue
                self._rule_recorded[BOUND](i, n.saved.i0, upstream, temps, edges, made)
            else:
                for edge in range(n.count):  # driver-loop: over node inputs
                    if not active[self.tape._parents[n.start + edge]]:
                        continue
                    edges.append(edge)
                    made.append(lower_vjp(self.tape, self.ex, i, upstream, edge))
            for j in range(len(edges)):  # driver-loop: over the node's contributions
                if edges[j] >= n.count:
                    continue
                var parent = self.tape._parents[n.start + edges[j]]
                if not active[parent]:
                    continue
                var c = made[j]
                var parent_shape = self.tape._shapes[parent]
                if not self.tape.shape_of(c).same(parent_shape):
                    c = self.tape.view_nd(self.ex, c, parent_shape)
                # the canonical order: the first contribution is the gradient, later ones are added to it
                if grad_node[parent] < 0:
                    grad_node[parent] = c._index
                else:
                    grad_node[parent] = self.tape.add(self.ex, self.tape._handle(grad_node[parent]), c)._index
        return grad_node^

    def backward_recorded_rules(mut self, t: Tensor, seed: Tensor, asked: List[Bool]) raises:
        """A RECORDED BACKWARD (create_graph=True) OF A GRAPH THAT HOLDS A CUSTOM NODE (lane w1418; lane w1401's task T2):
        what autograd/higher.mojo `backward_recorded_to` does for a graph of tape kinds, with each custom node's rule run
        as recorded operations whose saved tensors are the graph's own (`_pull_recorded[True]`), so that every gradient
        is a tensor of the graph that moves with the inputs THROUGH a function of the library, and a second backward
        runs. The same admission before the walk and the same statements behind it (`recorded_admit`,
        `recorded_leaves`, `recorded_table`: that module's, shared). `asked`: as `backward_recorded_to`'s.
        REFUSED in words that name the function or the kind: what `_pull_recorded[True]` refuses. A refused walk leaves
        the operations it had recorded on the tape (nothing reads them; they end with the graph) and writes no
        gradient. Reached by a recorded backward of a graph that holds a custom node alone."""
        if len(self.fnn.refusals) > 0:
            # (a function without a rule the output depends on: named before a launch; lane w1439: unless the product is
            # asked at that function's own answer)
            self._function_refuse_on(t, asked)
        var root = self.tape._check(t)
        _ = recorded_admit(self.tape, self.ex, root, seed)
        var temps = List[Int]()
        var nodes0 = len(self.tape._nodes)
        try:
            var grad_node = self._pull_recorded[True](t, seed, temps, asked, False)
            recorded_leaves(self.tape, self.ex, grad_node, nodes0, asked)
            recorded_table(self.tape, grad_node, nodes0)
        finally:
            self._drop_temps(temps)

    def _pull_node[LEVEL: Int](mut self, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        """OPS_PROGRAM_PULL (autograd/program_pull.mojo): operands the held program's inputs and then a cotangent of its
        one output; the answer J_wrt^T u, in the shape of the operand the gradient is taken in. The held program is
        replayed RECORDED on the session's own tape and the cotangent pulled through that graph as recorded operations
        (`_pull_run`). In a recording session the answer is a tensor of the graph: it moves with the cotangent and,
        where an operand requires a gradient, with the operands (a second derivative). In an inference session (a
        derived program's run) the tape records for the length of the node and is put back. Zeros where the output
        does not depend on that operand. LEVEL: how deep this pull stands inside pulls (`_pull_run`). One dictionary
        read a node for its decoded program (decoded once a session)."""
        var oi = self.pulls.find(ints)
        if oi < 0:
            var decoded = pull_from_words(ints, fs)
            oi = self.pulls.add(decoded^)
        var n_in = self.pulls.ops[oi].program.n_in
        if len(hs) != n_in + 1:
            raise Error("ValueError: program_pull: the pull of a program of " + String(n_in) + " inputs takes them and "
                        + "one cotangent of its output, got " + String(len(hs)) + " tensors")
        var shape = self.shape_nd(hs[self.pulls.ops[oi].wrt])
        # lane w1439: B cotangents along a first axis (autograd/program_pull.mojo PULL_UNITS_BASE): the answer is
        # (B, the operand's dims). One compare a pull node; a pull of one cotangent runs the statements it ran
        var units = pull_units_of(ints[0])
        if units > 0:
            var dims: List[Int] = [units]
            for a in range(shape.ndim):  # small-loop(a shape's axes)
                dims.append(shape.d[a])
            shape = rn_shape(dims, "program_pull")
        var op = PullOp()
        swap(op, self.pulls.ops[oi])
        var was_recording = self.tape.is_recording()
        var temps = List[Int]()
        var at = -1
        var value_at = -1
        try:
            at = self._pull_run[LEVEL](op, hs, was_recording, temps, units, value_at)
        finally:
            if not was_recording:
                self.tape.no_grad()
            swap(op, self.pulls.ops[oi])
            self._drop_temps(temps)
        # lane w1439 (autograd/program_pull.mojo `pull_value_of`): the form that answers the replay's value before the
        # gradient, as one line. One compare a pull node
        var valued = pull_value_of(ints[0])
        if valued > 0:
            return self._pull_line(value_at, at, shape, valued)
        if at < 0:
            return self._zeros_nd(shape)
        var answer = self.tape._handle(at)
        return self._add(answer, 0, False, 0)

    def _pull_line(mut self, value_at: Int, at: Int, shape: ShapeN, m: Int) raises -> Int:
        """The answer of a pull that answers its value too (autograd/program_pull.mojo `pull_value_of`): ONE LINE, the m
        words of the replay's output (tape node `value_at`) and then the gradient's (tape node `at`; zeros of `shape`
        where the output does not depend on the operand): two views and one concatenation. In a recording session
        both parts are tensors of the graph (the value by the replay's own operations, the gradient by the recorded
        pull) and the line moves with both. Once a pull node of that form."""
        if value_at < 0:
            raise Error("RuntimeError: program_pull: internal: the replay left no output to answer")
        var made = List[Int]()
        var xl = List[Tensor]()
        var no_fs = List[Float32]()
        var line = 0
        try:
            var value_t = self.tape._handle(value_at)
            var v_h = self._add(value_t, 0, False, 0)
            made.append(v_h)
            if self.shape_nd(v_h).count() != m:
                raise Error("ValueError: program_pull: the program's output holds " + String(self.shape_nd(v_h).count())
                            + " numbers at this run; the node that answers it beside its gradient was written for "
                            + String(m))
            var g_h = 0
            if at < 0:
                g_h = self._zeros_nd(shape)
            else:
                var grad_t = self.tape._handle(at)
                g_h = self._add(grad_t, 0, False, 0)
            made.append(g_h)
            var one_h: List[Int] = [v_h]
            var flat_v: List[Int] = [0, m]
            var v_line = self._scan_call(OPS_RESHAPE_N, one_h, flat_v, no_fs, xl)
            made.append(v_line)
            one_h[0] = g_h
            var flat_g: List[Int] = [0, shape.count()]
            var g_line = self._scan_call(OPS_RESHAPE_N, one_h, flat_g, no_fs, xl)
            made.append(g_line)
            var both: List[Int] = [v_line, g_line]
            var axis: List[Int] = [0]
            line = self._scan_call(OPS_CONCAT, both, axis, no_fs, xl)
        finally:
            self._drop_temps(made)
        return line

    def _pull_run[LEVEL: Int](
        mut self, op: PullOp, hs: List[Int], was_recording: Bool, mut temps: List[Int], units: Int,
        mut value_at: Int,
    ) raises -> Int:
        """`_pull_node`'s body: the tape node that holds the answer, -1 where the output does not depend on the operand.
        Into `value_at` (lane w1439): the tape node of the replay's output, for the form that answers it too.
        `units` (lane w1439) B >= 1: the cotangent operand holds B cotangents along a first axis; the replay below is
        ONE and `_pull_many` pulls each cotangent through it. 0: one cotangent, the statements this had, behind two
        compares of that Int.
        WHICH TENSORS THE REPLAY READS. In a recording session the operands themselves, so that what is recorded is part
        of the caller's graph; the operand the gradient is taken in, where it requires none there, as a leaf of this
        pull's own over its words (the pull needs a value to pull into; nothing of the caller's graph depends on that
        leaf). In an inference session a leaf of this pull's own over each operand's words.
        WHICH PULL. In an inference session the session's own first-order backward of the replay (nothing reads the
        answer as a tensor of a graph): every first-order rule serves it. In a recording session a RECORDED pull: where
        an operand requires a gradient in the caller's graph, the rules' saved tensors are bound to the
        graph (`_pull_recorded[True]`): the answer moves with the operands. Where none does, the answer can move with
        the cotangent alone: the saved tensors are constants and the replay's own values are constants of what is
        recorded (`_pull_recorded[False]` with `constants`), so a backward through the answer computes the terms through
        the cotangent and no second derivative nobody reads.
        A PULL INSIDE THE HELD PROGRAM runs through the next LEVEL's instance of `_pull_node` (the block's note);
        deeper than PULL_LEVELS is refused in words."""
        var n_in = op.program.n_in
        var wrt = op.wrt
        if self.int_words[self._slot(hs[wrt])] or self.int_words[self._slot(hs[n_in])]:
            raise Error("TypeError: program_pull: the operand a gradient is taken in, and the cotangent, hold float "
                        + "values, not integer words")
        self.tape.record()
        var moves = False
        if was_recording:
            for k in range(n_in):  # small-loop(the held program's inputs)
                if not self.int_words[self._slot(hs[k])] and self.tape.requires_grad(self.tensor(hs[k])):
                    moves = True
        var own_leaf = -1
        var values = List[Int](capacity=n_in + op.program.n_nodes())
        for k in range(n_in):  # driver-loop: over the held program's inputs (a handle each; a leaf where the note says)
            var h = hs[k]
            var t = self.tensor(h)
            if not was_recording or (k == wrt and not self.tape.requires_grad(t)):
                var ids = self.int_words[self._slot(h)]
                var own_shape = self.shape_nd(h)
                var buf = self.tape.value_of(self.ex, t)
                var leaf = self.tape.variable_nd(self.ex, buf, own_shape, k == wrt)
                h = self._add(leaf, 0, False, 0)
                self.int_words[self._slot(h)] = ids
                temps.append(h)
                if k == wrt:
                    own_leaf = leaf._index
            values.append(h)
        var u_h = hs[n_in]
        if not was_recording:
            var u_t = self.tensor(u_h)
            var u_shape = self.shape_nd(u_h)
            var ubuf = self.tape.value_of(self.ex, u_t)
            u_h = self._leaf(ubuf, u_shape)
            temps.append(u_h)
        var args = List[Int]()
        for k in range(op.program.n_nodes()):  # driver-loop: over the held program's nodes
            args.clear()
            for j in range(op.program.a_at[k], op.program.a_at[k + 1]):  # small-loop(args: a node's input refs)
                args.append(values[op.program.args[j]])
            var code = op.program.code[k]
            var h = 0
            if code == OPS_PROGRAM_PULL:
                var deeper = False
                comptime if LEVEL == 0:
                    h = self._pull_node[1](args, op.p_ints[k], op.p_fs[k])
                    deeper = True
                comptime if LEVEL == 1:
                    h = self._pull_node[2](args, op.p_ints[k], op.p_fs[k])
                    deeper = True
                comptime if LEVEL == 2:
                    h = self._pull_node[3](args, op.p_ints[k], op.p_fs[k])
                    deeper = True
                if not deeper:
                    raise Error("ValueError: program_pull: a derivative of a derivative through a call of the library is "
                                + "taken " + String(PULL_LEVELS) + " deep at most (a pull inside a pull); this program asks "
                                + "a deeper one. Take the outermost derivative when the program runs (Program.vjp_if)")
            else:
                h = self._recorded_node(k, code, args, op.p_ints[k], op.p_fs[k])
            temps.append(h)
            values.append(h)
        var out_h = values[op.program.outs[0]]
        if self.int_words[self._slot(out_h)]:
            raise Error("TypeError: program_pull: the held program's output holds integer words, which have no derivative")
        var answered = self.tensor(out_h)
        value_at = answered._index
        var out_shape = self.shape_nd(out_h)
        var seed = self.tensor(u_h)
        var seed_shape = self.shape_nd(u_h)
        if units > 0:
            if seed_shape.count() != units * out_shape.count() or seed_shape.ndim < 1 or seed_shape.d[0] != units:
                raise Error("ValueError: program_pull: the cotangents have shape " + shape_text(seed_shape) + "; "
                            + String(units) + " cotangents of the program's output have shape (" + String(units)
                            + ", then " + shape_text(out_shape) + ")")
        else:
            if seed_shape.count() != out_shape.count():
                raise Error("ValueError: program_pull: the cotangent has shape " + shape_text(seed_shape)
                            + "; the program's output has shape " + shape_text(out_shape))
            if not self.tape.shape_of(seed).same(out_shape):
                seed = self.tape.view_nd(self.ex, seed, out_shape)
        var x_t = self.tensor(values[wrt])
        if not self.tape.requires_grad(answered):
            if own_leaf >= 0:
                self.tape._nodes[own_leaf].requires_grad = False
            return -1
        if len(self.fnn.refusals) > 0:
            self._function_refuse(answered)  # (a function without a rule the output depends on: named before a launch)
        if units > 0:
            return self._pull_many(out_h, u_h, values[wrt], own_leaf, was_recording, moves, temps, units)
        if not was_recording:
            # AN INFERENCE SESSION (a derived program's run): nothing reads the answer as a tensor of a graph, so the pull
            # is the session's own FIRST-ORDER backward of the replay, as a VJP on lent slots runs it
            # (autograd/program_slots.mojo): every operation with a first-order rule is served, a pull inside the held
            # program having recorded its answer with rules that are then differentiated once. The seed is a copy: a
            # backward may add into its seed's words, and the cotangent is an operand other nodes read
            var m = out_shape.count()
            var sbuf = self.tape.reserve(self.ex, m)
            var copied = Args()
            copied.p0 = self.tape.value_of(self.ex, seed)
            copied.p1 = sbuf
            self.ex.launch[OP_COPY](copied, m)
            var own_seed = self.tape.variable_nd(self.ex, sbuf, out_shape, False)
            if self.cbw.holds_rules():
                self.cbw_backward_seeded(answered, own_seed, False)
            elif self.layer_nodes:
                self.tape.backward_with_rules(self.ex, answered, own_seed, LayerRules[ImportRules](ImportRules()), False)
            else:
                self.tape.backward_with_rules(self.ex, answered, own_seed, ImportRules(), False)
            if not self.tape._nodes[x_t._index].grad_ready:
                return -1
            var into = self.shape_nd(values[wrt])
            var kept = self._copy_constant_nd(self.tape.gradient(x_t), into)
            temps.append(kept)
            return self.tensor(kept)._index
        var only: List[Tensor] = [x_t]
        var on_the_way = asked_flags(self.tape, only)
        var grad_node = List[Int]()
        if moves:
            grad_node = self._pull_recorded[True](answered, seed, temps, on_the_way, False)
        else:
            grad_node = self._pull_recorded[False](answered, seed, temps, on_the_way, True)
        if own_leaf >= 0:
            # (this pull's own leaf: a later backward of the caller's graph would write a gradient into it, as the
            # seed of `jvp` is put back)
            self.tape._nodes[own_leaf].requires_grad = False
        return grad_node[x_t._index]

    def _pull_many(
        mut self, out_h: Int, u_h: Int, x_h: Int, own_leaf: Int, was_recording: Bool, moves: Bool,
        mut temps: List[Int], units: Int,
    ) raises -> Int:
        """THE PULL OF MANY COTANGENTS THROUGH ONE REPLAY (lane w1439; lane w1418's task T11; autograd/program_pull.mojo
        PULL_UNITS_BASE): `_pull_run`'s replay stands on the tape, its output `out_h` and the tensor the gradient is
        taken in `x_h`; cotangent b is row b of `u_h` (a view: a narrow and a reshape, no copy), and each is pulled as
        `_pull_run` pulls its one: in an inference session the session's first-order backward of the replay (a seed of
        its own each, as there), in a recording session a recorded pull, bound where an operand moves. The answer:
        the pulls as (1, the operand's dims) each, joined along a first axis; -1 where the output does not depend on
        the operand. WHERE NO OPERAND MOVES the recorded pull makes the replay's values constants as it walks
        (`_pull_recorded`'s `constants`): their flags are put back before the next cotangent's walk, which has to find
        the same way, and stay cleared after the last, as one pull leaves them. A walk of the replay's nodes a
        cotangent for that, host words. Every handle made is appended to `temps`."""
        var answered = self.tensor(out_h)
        var x_t = self.tensor(x_h)
        var out_shape = self.shape_nd(out_h)
        var into = self.shape_nd(x_h)
        var m = out_shape.count()
        var piece: List[Int] = [0, 0, 1, units]
        var view_u: List[Int] = [0]
        for a in range(out_shape.ndim):  # small-loop(a shape's axes)
            view_u.append(out_shape.d[a])
        var view_g: List[Int] = [0, 1]
        var unit_dims: List[Int] = [1]
        for a in range(into.ndim):  # small-loop(a shape's axes)
            view_g.append(into.d[a])
            unit_dims.append(into.d[a])
        var unit_shape = rn_shape(unit_dims, "program_pull")
        var no_fs = List[Float32]()
        var xl = List[Tensor]()
        var one_h: List[Int] = [u_h]
        var parts = List[Int](capacity=units)
        var on_the_way = List[Bool]()
        var flags = List[Bool]()
        if was_recording:
            var only: List[Tensor] = [x_t]
            on_the_way = asked_flags(self.tape, only)
            if not moves:
                for i in range(answered._index + 1):  # driver-loop: over the replay's graph nodes, once a pull node
                    flags.append(self.tape._nodes[i].requires_grad)
        for b in range(units):  # driver-loop: over the cotangents (a backward each of the one replay)
            piece[1] = b
            one_h[0] = u_h
            var row = self._scan_call(OPS_NARROW, one_h, piece, no_fs, xl)
            temps.append(row)
            one_h[0] = row
            var seed_h = self._scan_call(OPS_RESHAPE_N, one_h, view_u, no_fs, xl)
            temps.append(seed_h)
            var seed = self.tensor(seed_h)
            if not was_recording:
                # (as `_pull_run`'s inference branch: a copy of the seed, which a backward may add into)
                var sbuf = self.tape.reserve(self.ex, m)
                var copied = Args()
                copied.p0 = self.tape.value_of(self.ex, seed)
                copied.p1 = sbuf
                self.ex.launch[OP_COPY](copied, m)
                var own_seed = self.tape.variable_nd(self.ex, sbuf, out_shape, False)
                if self.cbw.holds_rules():
                    self.cbw_backward_seeded(answered, own_seed, False)
                elif self.layer_nodes:
                    self.tape.backward_with_rules(self.ex, answered, own_seed, LayerRules[ImportRules](ImportRules()), False)
                else:
                    self.tape.backward_with_rules(self.ex, answered, own_seed, ImportRules(), False)
                if not self.tape._nodes[x_t._index].grad_ready:
                    return -1
                var kept = self._copy_constant_nd(self.tape.gradient(x_t), unit_shape)
                temps.append(kept)
                parts.append(kept)
            else:
                var grad_node = List[Int]()
                if moves:
                    grad_node = self._pull_recorded[True](answered, seed, temps, on_the_way, False)
                else:
                    if b > 0:
                        for i in range(len(flags)):  # driver-loop: over the replay's graph nodes (the flags put back)
                            self.tape._nodes[i].requires_grad = flags[i]
                    grad_node = self._pull_recorded[False](answered, seed, temps, on_the_way, True)
                var at = grad_node[x_t._index]
                if at < 0:
                    if own_leaf >= 0:
                        self.tape._nodes[own_leaf].requires_grad = False
                    return -1
                var g_t = self.tape._handle(at)
                var g_h = self._add(g_t, 0, False, 0)
                temps.append(g_h)
                one_h[0] = g_h
                var laid = self._scan_call(OPS_RESHAPE_N, one_h, view_g, no_fs, xl)
                temps.append(laid)
                parts.append(laid)
        if was_recording and own_leaf >= 0:
            # (this pull's own leaf, as `_pull_run` puts it back)
            self.tape._nodes[own_leaf].requires_grad = False
        var axis: List[Int] = [0]
        var joined = self._scan_call(OPS_CONCAT, parts, axis, no_fs, xl)
        temps.append(joined)
        return self.tensor(joined)._index
    # lane w1418 end

    # lane w877 begin: A PUBLIC FUNCTION AS A NODE (autograd/function_node.mojo; docs/plans/SCIENTIFIC_COMPOSITION.md).
    # OPS_FUNCTION runs the function through the library's own C function (the single call: its admission, its
    # kernels, its bits) on VIEWS of its inputs and answers its outputs as tensors of this session, each with the
    # RESULT field it was made from kept beside it for the next function node. OPS_FUNCTION_OUTPUT answers one more
    # visible output of the same call. Both sit on the operation dispatch's no-match path; nothing else in the session
    # reads `fnn` but a backward of a graph with a custom node (`_function_refuse`: one length test).
    def _function_node[nested: Bool = False, wide: Bool = False](
        mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]
    ) raises -> Int:
        """OPS_FUNCTION: the node's plan (one dictionary read; built at its first run in this session), the call, and
        the function's first array or number as a tensor. In a recording session, when an input requires a gradient
        and the output holds float values, the output goes through the custom operation that carries the function's
        derivative rule, or marks the tensor whose backward would need one (`_function_graph`). `nested` (a scan cell,
        a checkpointed segment, a custom operation's own program): the plain call only, as OPS_CUSTOM_VJP is absent
        there, so no function reaches itself (AGENTS.md part 6)."""
        if len(fs) != 0:
            raise Error("ValueError: ops: a function node takes no float arguments")
        var pi = self.fnn.find(ints)
        if pi < 0:
            var made = self._function_plan(ints)
            comptime if not nested:
                # lane w1026: a WIDE VALUE exists inside a rule's program alone (a `nested` node): a tensor of the
                # caller's has no such words. Once per node per session
                if (made.special & FN_SP_MARKED) != 0 and FN_ARG_WIDE in made.args.forms:
                    var name = made.name.copy()
                    fn_plan_release(made)
                    raise Error("TypeError: Session.function: " + name + ": \"@wide\" marks a value of a derivative rule's "
                                + "own program; give a tensor as {\"@input\": i}")
            pi = self.fnn.add(made^)
        var plan = FnPlan()
        swap(plan, self.fnn.plans[pi])
        var h = 0
        try:
            comptime if nested:
                if plan.changes_and_answers:  # (one Bool test for every other node; lane w906a)
                    self._member_cell_refuse(plan, hs, x)
            # (lane w1463: `wide`, a compile-time word: True for a call that came through `_op_run_wide`, one of whose
            # operands is no ordinary handle. That instance asks the operands' marks, answers float64 fields as float64
            # tensors and tells the rule the widths; the instance of every other call holds none of it)
            h = self._function_run[wide](plan, pi, hs, x)
            # (lane w998: a node that answers the tensor it wrote in place answers that tensor itself, as
            # torch.nn.init.eye_ returns its argument, and it keeps its own place in the graph; and nothing is recorded
            # for a write the reference makes under no_grad (clip_grad_norm_'s norm has no graph in PyTorch). An out=
            # that is not written under no_grad never comes here with an input that requires a gradient: PyTorch refuses
            # it, and so does `_function_lend_written`. One test of the plan's one word)
            if (self.tape.is_recording() and not self.int_words[self._slot(h)]
                    and (plan.special & (FN_SP_RETURNED | FN_SP_NO_GRAD)) == 0):
                comptime if nested:
                    # (a recording cell or segment runs its forward here before any backward, so this is raised then). The
                    # record holds the inputs when one requires a gradient, and the tensors an estimator was fitted on
                    # that do (lane w906a: those were not asked, and the backward's gradient of them was a silent 0)
                    var made = self._slot(h)
                    var ri = self.fnn.record_of(made, self.generation[made])
                    if len(self.fnn.records[ri].grad_input) > 0:
                        self._retire(made)
                        raise Error(fn_cell_refusal(plan.name))
                else:
                    try:
                        if plan.member.kind != MEMBER_NONE or len(plan.member.lent) > 0:  # lane w887 (w907a: a lent fit)
                            h = self._member_graph(plan, hs, x, h)
                        else:
                            var rule = plan.rule
                            h = self._function_graph[wide](plan, hs, x, h, rule, -1)
                    except error:
                        if plan.member.changes:
                            self._member_give_back(plan, hs, h)
                        self._drop_temps([h])  # (lane w906: a refused node's answer is no tensor of the caller's)
                        raise error^
        finally:
            swap(plan, self.fnn.plans[pi])
        if wide:  # (a compile-time word: the instance of every other call returns h as it did)
            return self._float64_answer(h)
        return h

    def _function_plan(mut self, ints: List[Int]) raises -> FnPlan:
        """The plan of the node these words describe with what this session adds to it: which arrays the function reads on
        the device and, where the call itself needs them, the words of its derivative rule. Once per node per session."""
        var made = fn_plan_build(ints)
        try:
            # lane w998a: the marked forms among the arguments, folded once into the plan's one word (a node without
            # one: a scan of its few forms, here and never again)
            fn_plan_marks(made)
            # audit w1106j: the node's rule is asked for at its first call that a gradient is asked of (`_function_rule`), so an
            # inference session, and the programs of a rule itself, ask none and open no library for one; before, every node
            # asked when its plan was built. Here only what the call reads whether a gradient is asked or not: what a method
            # does to a layer's kept values, and whether a function reads a tensor for a value as a setting (`_function_values`)
            if made.member.kind == MEMBER_METHOD or made.member.kind == MEMBER_SAVED:
                self._member_marks(made)
            elif made.member.kind == MEMBER_NONE and len(made.args.value_at) > 0:
                self._function_rule(made)
            comptime if Self.E.IS_DEVICE:
                if fn_lends(self.ex):
                    made.device_reads = fn_device_reads(made)  # lane w880: which arrays it reads on the device
                    if len(made.args.value_at) > 0:
                        # lane w1277: which tensors given for VALUES it reads there (empty: none, the host as before)
                        made.value_reads = fn_value_reads(made)
                    if fn_keeps_there(made):  # lane w998: whether it answers there for this caller
                        made.special |= FN_SP_KEEPS | FN_SP_MARKED  # (its lending ends with the mark: `_function_lend_marked`)
        except error:
            fn_plan_release(made)  # (lane w906: the objects made for its arguments)
            raise error^
        return made^

    def _member_marks(self, mut plan: FnPlan) raises:
        """What an estimator's method has to do with the values a layer keeps, and whether a saved layer's forward moves what it
        holds (`MemberTarget.net`, `moves`): ONE question of the class's family. Once per estimator node per session."""
        var of_class = fn_rule_member(-1, plan.name, plan.keys, plan.values, plan.array_keys, plan.member.kind == MEMBER_SAVED)
        if plan.member.kind == MEMBER_SAVED:  # lane w941: whether each run needs a copy of the saved layer
            plan.member.moves = (of_class.traits & RULE_T_MOVES) != 0
            return
        plan.member.net = of_class.number  # lane w914
        if plan.member.state != 0 and plan.name.startswith("Sequential."):
            plan.member.net = 0  # lane w1106i: a model of the caller's own runs forward only, as it did
        if plan.member.net != 0 and plan.member.state != 0:
            # lane w998: a layer's backward reads what its forward kept in the state a record of the graph holds;
            # a layer of the caller's own, held by the node's plan, has no such record
            raise Error("TypeError: Session.function: " + plan.name + ": a layer given as an object of the "
                + "caller's own takes no forward or backward in a session: make it in the session, or name its "
                + "saved state as a node (the class's path with \"@state\": Session.function_value of a state)")

    def _function_rule(mut self, mut plan: FnPlan) raises:
        """The derivative rule of `plan`'s node into it and what the rule says of the node (`FnPlan.rule`, `rule_traits`,
        `extent_kind`; of an estimator's method, the construction parameters it reads). Once per node per session (`rule_read`), at
        the first call that a gradient is asked of; the family that owns the rule is asked for it once per path per session
        (`FnNodes.rules`), whatever the number of its nodes."""
        # (lane w1110: THROUGH THE RULE DOOR, autograd/function_rules.mojo: the family that owns the rule answers its
        # handle, what its binding depends on beside its shapes and what it is beside its programs, once; the range
        # compares of the rule's number that stood here are that family's own)
        var found = FnRuleFound()
        if plan.name in self.fnn.rules:
            found = self.fnn.rules[plan.name]
        else:
            var its_traits = 0
            var its_extent = FN_EXTENT_NONE
            found.rule = fn_rule_find(plan.name, its_traits, its_extent)
            found.traits = its_traits
            found.extent_kind = its_extent
            self.fnn.rules[plan.name] = found
        # (a rule reads tensors: a sparse or a text argument has none, lane w884; lane w917a: czt's rule reads a complex
        # w or a given as a number in the node's arguments; lane w1026: one that serves complex arrays, RULE_T_PAIRS, reads a
        # tensor of pairs marked "@complex" too; lane w1106e: one whose rule reads a sparse argument by its parts has a rule
        # with such arguments too)
        if (plan.args.tensors_only(plan.name == "signal.czt", (found.traits & RULE_T_PAIRS) != 0)
                or ((found.traits & RULE_T_PARTS) != 0 and plan.args.parts_only())):
            plan.rule = found.rule
            plan.rule_traits = found.traits
            # a tensor that stands for a VALUE ({"@value": i}): only a rule that reads it as an input of its own
            # holds (the solvers', lane w883: args, by the node's arguments). Every other rule reads the node's
            # values as its binding found them, so it has none for such a node (lane w885)
            # (lane w1106g: RULE_T_VALUES: a rule that is given such a tensor as an array of its own; `_function_bound`)
            if len(plan.args.value_at) > 0 and (found.traits & (RULE_T_SOLVER | RULE_T_VALUES)) == 0:
                plan.rule = -1
            if len(plan.member.lent) > 0:  # lane w907a: no rule reads what an estimator given as a value was fitted on
                plan.rule = -1
            # lane w1026: what the binding of the rule depends on beside its shapes, once per node per session. A node
            # whose rule reads its function's kept output (welch's spectra) ends the block of its recording calls
            # with the mark (`_function_lend_marked`)
            plan.extent_kind = found.extent_kind if plan.rule >= 0 else FN_EXTENT_NONE
            if plan.extent_kind == FN_EXTENT_KEPT:
                plan.special |= FN_SP_KEPT | FN_SP_MARKED
            # (lane w998a: a node whose state is the plan's own has the form FN_ARG_STATE_HELD, which is no tensor: it
            # never comes here, and its rule stays none. Removed: the test of the plan's state lane w998 made here)
            if plan.rule >= 0 and plan.member.kind != MEMBER_NONE:
                # lane w887: the construction parameters the rule reads, asked of the rule's own family
                var of_class = fn_rule_member(plan.rule, plan.name, plan.keys, plan.values, plan.array_keys, False)
                if of_class.ruled:
                    plan.member.rule_keys = of_class.names.copy()
                else:  # lane w914: a block's lengths, its state
                    plan.rule = -1
            if plan.rule < 0:
                plan.rule_traits = 0
        plan.rule_read = True

    def _function_run[wide: Bool = False](mut self, mut plan: FnPlan, pi: Int, hs: List[Int], x: List[Tensor]) raises -> Int:
        """The call of one function node and its record; the handle of its primary output (`FnPlan.primary`: chosen
        at the node's first call in this session). `pi`: the plan's place. Lane w998 (autograd/function_node.mojo WHAT A
        NODE ANSWERS WHEN ITS FUNCTION ANSWERS NO ARRAY OF NUMBERS): a function that answers texts alone answers the
        tensor that stands for them, one that answers a state a state of the session, one that answers nothing its
        token; and a function that wrote ONE tensor in place answers that tensor itself (`_function_returned`)."""
        if len(hs) != plan.n_inputs:
            raise Error("ValueError: Session.function: " + plan.name + " was given " + String(len(hs))
                        + " inputs; its arguments name " + String(plan.n_inputs))
        var rec = FnRecord()
        rec.name = plan.name.copy()
        rec.plan = pi
        if self.tape.is_recording():
            for i in range(len(x)):  # small-loop(the node's inputs)
                if self.tape.requires_grad(x[i]):
                    # every input, once one requires a gradient: a further output's rule reads them (`_function_output`)
                    for j in range(len(x)):  # small-loop(as above)
                        rec.grad_input.append(x[j])
                        rec.grad_ids.append(self.int_words[self._slot(hs[j])])
                        if wide:  # (lane w1463, a compile-time word: a float64 call's inputs' widths, for a further output's rule)
                            rec.grad_wide.append(self._is_wide(self._slot(hs[j])))
                    if not plan.rule_read:  # audit w1106j: the node's first gradient request (one Bool a differentiable call)
                        self._function_rule(plan)
                    if plan.extent_kind == FN_EXTENT_PARTS:  # lane w1106e (one compare a differentiable function node)
                        self._function_shapes(plan, hs, rec)
                    break
        var block = CArrayBlock()
        var lent = FnLending(len(hs))
        if len(plan.args.value_at) > 0:
            if len(plan.value_reads) > 0:
                # lane w1277: a device session's node whose function reads a value of these where it lies: lent, no
                # download (`_function_values_there`). One length test a call of a node that has a tensor for a value;
                # every other such node (a host session's, an estimator's, a function without the schema's
                # "device_value") reads its values as it did
                self._function_values_there(plan, hs, x, rec, lent, block)
            else:
                self._function_values(plan, hs, x, rec, lent)
        if len(plan.member.lent) > 0:  # lane w907a: the estimators of the session among the values, each at its state now
            self._member_values(plan, hs, x, rec)
        # lanes w998, w998a: THE PLAN'S ONE WORD, read once (autograd/function_node.mojo FN_SP_*). 0 for the common node,
        # whose call then runs the statements it ran before lane w998 and tests this word alone, here and at the three
        # places below; every feature lane w998 added (a tensor written in place, pairs read as complex, a state the
        # plan holds, a state / texts / nothing answered, answers kept on a device) is behind it
        var special = plan.special
        if (special & FN_SP_MARKED) == 0:
            for k in range(len(plan.array_keys)):  # small-loop(the call's array arguments)
                if plan.args.forms[k] == FN_ARG_INPUT:
                    self._function_lend_input[wide](plan, k, hs, x, rec, lent, block)
                else:
                    self._function_lend_form(plan, k, hs, x, rec, lent, block)
        else:
            self._function_lend_marked[wide](plan, hs, x, rec, lent, block)
        var scalars = List[Float64](length=max(plan.n_scalars, 1), fill=0.0)
        if (plan.member.net & MEMBER_NET_AFTER) != 0 and not self.fnn.replaced.find(rec.member.state):
            # lane w914 (F1): a layer's backward reads what its forward kept, and the forward of an earlier graph kept
            # words that ended with that graph. One test of a word the plan holds for every other node
            raise Error("ValueError: Session.function: " + plan.name + ": the layer ran no forward in this graph; its "
                        + "backward reads what the forward kept")
        # lane w928 (need 2): the arrays the call itself brings home (core/device_lent.mojo `lent_home`, a member's own
        # fallback) are crossings of the one counter every build keeps; read around the call, they join this node's
        # downloads, so a test that states zero transfers sees them. Two loads a function node of a device session, at the
        # address the session looked up once (`FnNodes.crossings_at`; each read looked the slot up by its name before)
        var homes = 0
        var blocks = 0
        comptime if Self.E.IS_DEVICE:
            if lent.drain:
                # lane w1122: THE ONE WAIT of a call that lent an estimator device words (`FnLending.drain`), after every
                # array was lent, so every launch that makes a lent word is behind it. One Bool test a function node
                self.ex.sync()
            if self.fnn.crossings_at == 0:
                self.fnn.crossings_at = handoff_counts()
            homes = handoff_crossings_at(self.fnn.crossings_at)
            if plan.member.kind != MEMBER_NONE:
                rec.member.answers_there = fn_lends(self.ex)  # (lane w1132d: for a prediction that is lent no array)
                # audit w1302: the blocks a chain inside this estimator (a Pipeline's steps on a GPU route) hands on in HOST
                # memory are counted apart from the crossings (core/resident_upload_count.mojo RUC_HANDOFF_BLOCKS): read
                # around the call as they are, in the branch an estimator's node took already (no compare added here)
                blocks = handoff_host_blocks_at(self.fnn.crossings_at)
        var handle = 0
        if plan.member.kind != MEMBER_NONE:  # (the one compare `fn_call` made; lane w887: an estimator node's call)
            handle = member_call(plan.member, plan.name, plan.keys, plan.values, block, scalars, rec.member)
        else:
            # lane w1382: the node's packed values stand at its plan's place (`FnNodes.requests`) and are taken out for
            # the call as the plan is (`_function_node`), so nothing of the session's lists is referred to while the
            # function runs. A refused call drops them (the next call packs again): no `finally`
            var request = VerifyCPacked()
            swap(request, self.fnn.requests[pi])
            handle = fn_call(plan, request, block, scalars)
            swap(request, self.fnn.requests[pi])
        comptime if Self.E.IS_DEVICE:
            rec.downloads += handoff_crossings_at(self.fnn.crossings_at) - homes
            if plan.member.kind != MEMBER_NONE:
                # audit w1302: each such block came home from one estimator and went up for the next: one download and one
                # upload of this node, which the session's whole count has too (they were in neither: a chain whose middle
                # crossed stated 0 and 0). One compare of the plan's word a function node of a device session; the two loads
                # an estimator's node alone
                var handed = handoff_host_blocks_at(self.fnn.crossings_at) - blocks
                rec.downloads += handed
                rec.uploads += handed
                self.fnn.went_up += handed
        _ = len(block.keys)  # the block's words were read through their addresses up to here (AGENTS.md part 6)
        _ = len(lent.held)  # and the words a device session downloaded
        if handle != 0:
            rec.held.append(handle)
        var h = 0
        var made_at = 0  # the primary output's entry in the record
        try:
            # (audit w1374: THE CALL'S RESULT IS FOUND IN THE STORE HERE, ONCE: its readers below are handed it, where each
            # found it again by the store's name. Its block does not move while the handle lives, and the record that holds
            # the handle, or the refusal below, frees it after the last of them)
            var answer: Optional[FunctionResultPtr] = None
            if handle != 0:
                answer = Optional[FunctionResultPtr](result_at(handle))
            if special != 0:  # (the plan's one word: nothing for the common node)
                self._function_marked_answer(plan, hs, x, handle, answer, scalars, rec)
            self._function_read(plan, handle, answer, scalars, rec)
            if plan.primary < 0:
                # (the test that stood here before lane w998, where the call was refused: "answered no array of numbers
                # in this call". True at most once per node: at the first call of a node whose function answers none)
                self._function_no_number(plan, handle, answer, scalars, rec)
                special = plan.special
            var categories = List[Int]()
            rec.notices = fn_result_notices(plan, answer, categories)
            if plan.member.kind != MEMBER_NONE:  # lane w887: a fit's warnings
                member_notices_into(rec.member, rec.notices, categories)
            rec.notice_categories = categories^
            var why = String("")
            rec.ran_gpu = fn_ran_gpu(plan, rec.member, rec.notices, answer, why)
            rec.why = why^
            if special == 0:  # (the plan's one word: the common node's two statements, as they were)
                made_at = rec.entry_of(plan.primary)
                h = self._function_tensor[wide](rec, made_at, handle, answer)
            else:
                if (special & FN_SP_KEPT) != 0:
                    fn_kept_entry(rec, handle, answer)  # lane w1026: the output the function kept for this node's rule
                if (special & FN_SP_TOKEN) != 0:
                    _ = fn_token_entry(rec)  # lane w998: no number, no text, no state: the node answers its token
                made_at = rec.entry_of(plan.primary)
                if (special & FN_SP_RETURNED) != 0:
                    h = self._function_returned(plan, hs, x, rec)  # lane w998: the tensor written in place, itself
                else:
                    h = self._function_tensor[wide](rec, made_at, handle, answer)
            if plan.member.kind != MEMBER_NONE:
                # lane w887: the state this call changed is its own from here on. After the last refusal (lane w906): a call
                # whose answer is refused leaves the state with the tensor the caller holds, and frees nothing of it
                self._member_take(plan, rec)
        except error:
            if len(rec.adopted) > 0:
                self.ex.sync()
                fn_disown(self.ex, rec.adopted)
            for j in range(len(rec.held)):  # small-loop(the RESULTs of a call whose output is refused: one or two)
                verify_c_result_free(rec.held[j])
            member_release(rec.member)  # lane w887: a state this call made (none for a function)
            raise error^
        # the graph this node joins: the RESULTs of the graph this tape held before its last reset go now
        var slot0 = self._slot(h)
        var t0 = self.tensors[slot0]
        self.fnn.enter(self.ex, t0._owner, t0._generation)
        self.fnn.serial += 1
        rec.serial = self.fnn.serial
        rec.owner = t0._owner
        rec.generation = t0._generation
        rec.made = t0
        if (plan.member.net & MEMBER_NET_REPLACES) != 0:  # lane w914: a layer keeps its last forward only
            self.fnn.replaced[rec.member.state] = rec.serial
            comptime if Self.E.IS_DEVICE:
                # the layer reads its input again at its backward: the words this call downloaded go to the record that
                # ran the forward (MemberHeld.words, freed with the graph by member_release), no copy. Before, they
                # ended when this function returned and the layer kept their address
                swap(rec.member.words, lent.held)
        elif (plan.member.net & MEMBER_NET_MOVES) != 0:  # lane w1106i: a model's weights or mode, no words of a call
            self.fnn.replaced[rec.member.state] = rec.serial
        var serial = rec.serial
        self.fnn.came_home += rec.downloads  # lane w1284: the session's whole count (one addition a function node)
        var at = self.fnn.add_record(rec^)
        if (special & FN_SP_RETURNED) == 0:  # (the plan's one word)
            self.fnn.attached[slot0] = FnAttach(self.generation[slot0], at, serial, made_at)
        else:
            # lane w998: a tensor written in place and answered itself has no field beside it: a later function reads its
            # own words, whatever is written into them after this call. The call's warnings are found by these four words
            self.fnn.returned_slot = slot0
            self.fnn.returned_generation = self.generation[slot0]
            self.fnn.returned_record = at
            self.fnn.returned_serial = serial
        return h

    def _function_read(
        mut self, mut plan: FnPlan, handle: Int, answer: Optional[FunctionResultPtr], scalars: List[Float64],
        mut rec: FnRecord
    ) raises:
        """One reading of a call's answer into its record (`_function_run`'s, moved here whole by lane w998 so that the
        first call of a node whose function answers no number can read it a second time): where each output is
        (`fn_outputs`), its dtype, its text and where it lives, and, at the node's first call, which output the node
        itself answers. Once per call; the statements are the old ones in their order, and nothing else (lane w998a: the
        texts of a node whose function answers no number are marked before it, behind the plan's one word:
        `_function_marked_answer`)."""
        var extra = 0
        fn_outputs(plan, handle, answer, scalars, rec, extra)
        # (audit w1374: an output lies in the call's own RESULT, `answer`, or in the one of its scalars, `extra`, and each is
        # found once. Lane w1351 found one again at every change from the one to the other, so a function whose arrays and
        # numbers alternate read the store as often as it has outputs. No output's reading frees or mints a RESULT)
        var fields: Optional[FunctionResultPtr] = None
        if extra != 0:
            rec.held.append(extra)
            fields = Optional[FunctionResultPtr](result_at(extra))
        for k in range(len(rec.outs)):  # small-loop(the call's outputs)
            rec.out_kinds.append(FN_OUT_NONE)
            var o = rec.outs[k]
            if o.result == 0:
                rec.out_dtypes.append(-1)
                rec.out_texts.append(String(""))
                rec.resident.append(False)
                continue
            var kept_fields = answer.value() if o.result == handle else fields.value()
            ref f = kept_fields[].arrays[o.field]
            rec.out_dtypes.append(fn_field_dtype(f))
            rec.out_texts.append(fn_text_of(f))
            rec.resident.append(f.on_device())
            if f.on_device():
                rec.on_device = True
            if plan.primary < 0 and fn_tensor_form(rec.out_dtypes[k]) != FN_T_NONE:
                plan.primary = rec.numbers[k]

    def _function_marked_answer(
        mut self, mut plan: FnPlan, hs: List[Int], x: List[Tensor], handle: Int, answer: Optional[FunctionResultPtr],
        scalars: List[Float64], mut rec: FnRecord
    ) raises:
        """Lanes w998, w998a, after the call of a node whose plan's one word is not 0 and before its answer is read:
        the states the function answered become the record's (FIRST: from here on the record frees each, once, on
        every way out, a refusal below included); the tensors it wrote in place get their new version
        (`_function_written`); and the texts of a node whose function answers no number get their tensor
        (autograd/member_node.mojo AN ANSWER OF TEXTS). Reached by such a node only."""
        var special = plan.special
        if (special & FN_SP_STATES) != 0:
            # (lane w1009: the state bits alone; the word holds other bits above them, FN_SP_TEXT_VALUE)
            member_function_states(plan.out_names, plan.out_kinds,
                                   (special >> FN_SP_STATE_SHIFT) & ((1 << FN_SP_STATE_MAX) - 1), answer, scalars,
                                   rec.member)
        if (special & FN_SP_WRITES) != 0:
            self._function_written(plan, x)
        if (special & FN_SP_TEXTS) != 0 and handle != 0:
            member_texts_marked(handle)

    def _function_no_number(
        mut self, mut plan: FnPlan, handle: Int, answer: Optional[FunctionResultPtr], scalars: List[Float64],
        mut rec: FnRecord
    ) raises:
        """Lane w998 (w904's W1), at the FIRST call of a node whose function answered no array of numbers (before: the
        call was refused, "answered no array of numbers in this call"). Its texts are given a tensor that stands for
        them, as a member's are, and the answer is read again; every later call marks them before its one reading
        (FN_SP_TEXTS). With no text either the node answers its token (FN_SP_TOKEN). What the first reading minted
        goes. Once per such node per session."""
        if (plan.special & FN_SP_TEXTS) == 0 and handle != 0 and plan.member.kind == MEMBER_NONE:
            plan.special |= FN_SP_TEXTS
            member_texts_marked(handle)
            while len(rec.held) > 1:  # small-loop(the RESULT of the scalars the first reading minted: none or one)
                verify_c_result_free(rec.held.pop())
            fn_outputs_clear(rec)
            self._function_read(plan, handle, answer, scalars, rec)
        if plan.primary < 0:
            plan.primary = FN_TOKEN_NUMBER  # (no number, no text, no state: the node answers its token)
            plan.special |= FN_SP_TOKEN

    def _function_written(mut self, plan: FnPlan, x: List[Tensor]) raises:
        """Lanes w998, w998a, after a call that WROTE TENSORS IN PLACE (`_function_lend_written`): each written
        tensor's storage takes its new version (autograd/tape.mojo `written_in_place`: PyTorch's version counter; a
        view that keeps a copy of the words is filled again, and a transpose hands the words to its base). A backward
        that needs a value saved before the write is refused in PyTorch's words ("one of the variables needed for
        gradient computation has been modified by an inplace operation"); one that needs none runs. Nothing is
        recorded on the graph for the write. One walk of the graph's nodes per written tensor; reached by such a call
        only. (Removed, lane w998a: the upload that brought words a function wrote on the host back to a device
        tensor, and its unsafe address: a tensor of a device session is written on its device or not at all.)"""
        for k in range(len(plan.args.forms)):  # small-loop(the node's array arguments: the written ones among them)
            if plan.args.forms[k] == FN_ARG_WRITTEN or plan.args.forms[k] == FN_ARG_WRITTEN_ITEM:
                self.tape.written_in_place(self.ex, x[plan.array_inputs[k]], (plan.special & FN_SP_FILLS) != 0)

    def _function_returned(mut self, plan: FnPlan, hs: List[Int], x: List[Tensor], mut rec: FnRecord) raises -> Int:
        """Lane w998: the answer of a node whose function wrote ONE tensor in place (FN_SP_RETURNED): that tensor
        itself, under one more handle, as torch.nn.init.eye_(w) returns w and numpy's out= returns out: the same words,
        the same place in the graph (a parameter that requires a gradient still does), nothing copied and nothing
        recorded. The copy of its values the call answered is freed here when it lies on
        the host (the tensor holds them); one on the device goes with the record, after the queue that may still write
        it drained (`FnNodes._release`). The new handle owns no storage: the tensor's words stay the first handle's,
        as a reshape's do. Once per call of such a node."""
        if not rec.on_device:
            for j in range(len(rec.held)):  # small-loop(the RESULTs one call kept: one or two)
                verify_c_result_free(rec.held[j])
            rec.held.clear()
            for k in range(len(rec.outs)):  # small-loop(the call's outputs)
                rec.outs[k] = FnOut(0, 0)
        var i = plan.array_inputs[fn_written_alone(plan)]
        var slot = self._slot(hs[i])
        var ids = self.int_words[slot]
        var rows = self.index_rows[slot]
        var written: Tensor = x[i]
        # (wants_grad False: the one list `zero_grad` walks holds the tensor once, under its first handle; whether the
        # tensor requires a gradient is the tape's word, the same under every handle)
        var h = self._add(written, 0, False, rows)
        var made = self._slot(h)
        self.int_words[made] = ids
        return h

    def _function_forget(mut self, slot: Int) raises:
        """Lane w998: the field an earlier function node kept beside the tensor in `slot` in ANOTHER WIDTH than the
        tensor's words (a float64 answer beside its float32 cast) is no longer its value once the tensor is written in
        place: the handle names that field no more, so a later function node reads the tensor's own words. A field
        that IS the tensor's storage stays: the write is the field's too. Another handle of the same output is another
        tensor with words of its own (`_function_output` makes one a call), which nothing wrote: its field stays its
        value. (Lane w998a: was a walk of every field beside a tensor in the session, which also took the field from
        those other tensors.) Two dictionary reads a written tensor."""
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri < 0:
            return
        if self.fnn.records[ri].out_kinds[self.fnn.output_of(slot)] == FN_OUT_ALIAS:
            return
        # (a generation no live handle has: `record_of` answers no record for the slot from here on)
        self.fnn.attached[slot] = FnAttach(-1, 0, 0, 0)

    def _function_values(
        mut self, mut plan: FnPlan, hs: List[Int], x: List[Tensor], mut rec: FnRecord, mut lent: FnLending
    ) raises:
        """The tensors given where the function takes a value ({"@value": i}: find_peaks' height, lane w885; SciPy's args
        of optimize.root and least_squares, lane w883), each one's words lent as every input's are, become this call's
        values: THE one way a value is read from a tensor (lane w888 joined the two lanes' passes). Reached only by a
        node that has one; the one copy of the value's numbers is counted in the node's record.

        Lane w1009: whether a value may be a TEXT is the plan's (FN_SP_TEXT_VALUE, asked of the front once per node per
        session), so a node whose values are numbers alone (find_peaks' height, SciPy's args) runs the loop it ran
        before lane w998, statement for statement, behind ONE test of the plan's word a call: no compare a value (lane
        w998a made two a value). A node that has a value which may be a text keeps lane w998a's loop."""
        # (lane w1106g: a function whose rule takes a gradient in its settings reads a tensor of one element as a number, whatever its
        # axes, as an estimator's settings are read; one range compare a call of a node that has such a tensor. RULE_T_LINES: but a
        # tensor with an axis stays a line, the frequencies of a response, where one number would be a count: the same one test)
        var setting = (plan.rule_traits & (RULE_T_VALUES | RULE_T_LINES)) == RULE_T_VALUES  # (lane w1110: one word of the plan)
        if (plan.special & FN_SP_TEXT_VALUE) == 0:
            for k in range(len(plan.args.value_at)):  # small-loop(the tensors that stand for values: one or two)
                var at = plan.args.value_at[k]
                var name = plan.keys[at].copy()
                # (reads 0: a value's words are read on the host, so the one lending path never lends them in device
                # memory)
                var view = self._function_lend(plan.args.value_inputs[k], hs, x, name, 0, rec, lent)
                self._function_value_read(plan, at, name, view, setting, rec)
            return
        if plan.member.kind == MEMBER_NEW:
            # lane w1097: the settings of an estimator given as tensors (autograd/member_node.mojo A SETTING THAT IS A
            # TENSOR), by the same one lending path; one compare for a node that has a value which may be a text
            for k in range(len(plan.args.value_at)):  # small-loop(the settings that are tensors: one to three)
                var at = plan.args.value_at[k]
                var name = plan.member.new_keys[at].copy()
                var view = self._function_lend(plan.args.value_inputs[k], hs, x, name, 0, rec, lent)
                plan.member.new_values[at] = fn_view_setting(plan.name, name, view)
                rec.copies += 1
            return
        for k in range(len(plan.args.value_at)):  # small-loop(the tensors that stand for values: one or two)
            var at = plan.args.value_at[k]
            var name = plan.keys[at].copy()
            # (reads 0: a value's words are read on the host, so the one lending path never lends them in device memory)
            var view = self._function_lend(plan.args.value_inputs[k], hs, x, name, 0, rec, lent)
            # lane w998 (w904's W1): a tensor that stands for the TEXTS an earlier call answered
            # (signal.choose_conv_method's word, given as signal.convolve's method) is those texts, not its number. Lane
            # w998a: asked only of what the one lending path found to be an int64 field of an earlier function (the
            # word a texts' tensor holds), and no dictionary read for any other tensor
            if view.kind == FN_IN_FIELD and view.dtype == MEMBER_I64:
                if self._function_text_value(plan, at, hs[plan.args.value_inputs[k]]):
                    continue
            self._function_value_read(plan, at, name, view, setting, rec)

    @always_inline
    def _function_value_read(
        self, mut plan: FnPlan, at: Int, name: String, view: FnView, setting: Bool, mut rec: FnRecord
    ) raises:
        """Audit w1302: THE ONE READ of a value from a tensor's words on the host (`view`, lent by the one lending path): the
        value `at` of the call, as a setting or as a value (`setting`: the rule's word, read once a call by the caller), and
        its one copy counted in the node's record. The statements `_function_values` ran at two places and
        `_function_values_there` (lane w1277) wrote a third time, moved here whole and inlined at the three: each call runs
        what it ran. The form is `_function_lend_input`'s (its note, THE FORM)."""
        if setting:
            plan.values[at] = fn_view_setting(plan.name, name, view)
        else:
            plan.values[at] = fn_view_value(plan.name, name, view)
        rec.copies += 1

    def _function_values_there(
        mut self, mut plan: FnPlan, hs: List[Int], x: List[Tensor], mut rec: FnRecord, mut lent: FnLending,
        mut block: CArrayBlock
    ) raises:
        """Lane w1277, A VALUE GIVEN AS A TENSOR STAYS ON THE DEVICE (core/function_call.mojo A VALUE LENT ON THE DEVICE):
        `_function_values` for a device session's node whose function reads some of these values in device memory
        (`FnPlan.value_reads`, the front's answer once per node per session; the schema's "device_value"). Such a
        value's tensor is lent by THE one lending path as an array is, where its words lie, under the PARAM'S name: the
        first entries of the call's block, before its arrays, so a Session's marks stay its last keys. The call writes the
        address, the dtype word and the count into the request, and the entry's kernel reads the word there. Nothing is
        downloaded, nothing is copied and no copy is counted; the plan's named value stays None for that call (the call
        puts the schema's stand-in in its place for the host's checks).

        WHAT COMES HOME ALL THE SAME, read as `_function_values` reads it (one counted download a call): a value the
        function has no device reading for; a tensor of several elements where the entry takes one; a tensor of two or more
        axes; a tensor whose words do not lie on the device in a dtype the entry reads there (the one lending path
        decides, as for an array). And by the rule the schema states once (core/function_call.mojo, WHAT CANNOT STAY): a
        value that decides a shape or a count on the host (an order, a length, a size, a seed, a flag, a word) has no
        device reading, because the host sizes the answer and plans the launches from it before any kernel runs.

        A GRADIENT reaches the tensor as before: the rule that reads it as an array of its own (autograd/rule_door.mojo
        RULE_T_VALUES, RULE_T_SOLVER) is given the tensor, never the value this method leaves unread.

        Reached only by such a node (`_function_run`: one length test). Per value: the statements `_function_values`
        runs, and for a lent one a block entry in the place of the read."""
        var setting = (plan.rule_traits & (RULE_T_VALUES | RULE_T_LINES)) == RULE_T_VALUES
        var texts = (plan.special & FN_SP_TEXT_VALUE) != 0
        for k in range(len(plan.args.value_at)):  # small-loop(the tensors that stand for values: one or two)
            var at = plan.args.value_at[k]
            var i = plan.args.value_inputs[k]
            var name = plan.keys[at].copy()
            var reads = 0
            comptime if Self.E.IS_DEVICE:
                var word = plan.value_reads[k]
                if word != 0:
                    var shape = self.shapes[self._slot(hs[i])]
                    # one element whatever its axes, or, where the entry takes several, no axis or one
                    if shape.count() == 1 or ((word & FN_VALUE_SEVERAL) != 0 and shape.ndim <= 1 and shape.count() > 0):
                        reads = word & FN_VALUE_DTYPES
            var view = self._function_lend(i, hs, x, name, reads, rec, lent)
            if view.on_device:
                # lent where it lies: the dims the entry is told are the tensor's own, one element or a line of them
                block.add_described(name, device_lend_record(view.address, view.dtype, view.dims),
                                    device_lend_word(view.dtype), view.dims)
                plan.values[at] = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
                continue
            if texts and view.kind == FN_IN_FIELD and view.dtype == MEMBER_I64:
                if self._function_text_value(plan, at, hs[i]):
                    continue
            self._function_value_read(plan, at, name, view, setting, rec)

    def _function_text_value(mut self, mut plan: FnPlan, at: Int, h: Int) raises -> Bool:
        """Lane w998: whether the tensor of handle `h`, an int64 field an earlier function node answered, stands for
        that call's TEXTS (the output "<name>.@texts": autograd/member_node.mojo AN ANSWER OF TEXTS); then the texts
        "<name>.texts" are value `at` of this call. Reached by such a value only."""
        var said = self._slot(h)
        var ri = self.fnn.record_of(said, self.generation[said])
        if ri < 0:
            return False
        var called = self.fnn.records[ri].out_names[self.fnn.output_of(said)].copy()
        var mark = "." + String(MEMBER_TEXTS_OUTPUT)
        if not called.endswith(mark):
            return False
        # ("<name>.@texts" names the texts "<name>.texts")
        var wanted = String(called[byte=:called.byte_length() - mark.byte_length() + 1]) + "texts"
        for j in range(len(self.fnn.records[ri].out_names)):  # small-loop(one call's outputs)
            if self.fnn.records[ri].out_names[j] == wanted and self.fnn.records[ri].outs[j].result != 0:
                var o = self.fnn.records[ri].outs[j]
                plan.values[at] = member_text_value(result_at(o.result)[].arrays[o.field])
                return True
        return False

    def _function_lend(
        mut self, i: Int, hs: List[Int], x: List[Tensor], name: String, reads: Int, mut rec: FnRecord,
        mut lent: FnLending
    ) raises -> FnView:
        """Input `i` of a function node as the words the call reads, recorded in `rec` under `name` (the argument, or
        "A.indptr" for a part of one): THE one way an input reaches a function, whatever argument names it. `reads`: the
        dtypes in which the function reads this argument in device memory (`FnPlan.reads`, lane w880): in one of them a
        device session's words are lent where they lie."""
        var slot: Int
        if self._plain(hs[i]):  # (lane w1463: `_slot`'s own test, once; the width's questions are on its failing side)
            slot = (hs[i] & _SLOT_MASK) - 1
        else:
            slot = self._slot(hs[i])
            if (reads & _FN_READS_WIDE) == 0 and self._is_wide(slot):
                # lane w1456: a float64 tensor is lent by `_function_lend_wide` alone, as an array argument. Every other
                # form (a value, a table's column, a sparse matrix' part, pairs, a tensor written in place) would read
                # its halves as float32 numbers. (Lane w1463: asked of a handle that is no ordinary one alone; lane
                # w1456 asked a count once an input lent)
                raise Error("TypeError: Session.function: '" + name + "' is given a tensor of float64 numbers where the "
                            + "function takes a value, a column, a sparse part, complex pairs or a tensor it writes: give "
                            + "it as an array argument ({\"@input\": i}), or cast it (Session.to(x, 'float32'))")
        rec.in_names.append(name.copy())
        # (lane w1351: the record and which of its outputs the tensor is, in one read of the dictionary; two before)
        var which_output = -1
        var ri = self.fnn.record_and_output(slot, self.generation[slot], which_output)
        if ri >= 0:
            # THE FIELD BESIDE THE TENSOR: the earlier node's own words, in their own width, lent by address
            # (no copy, no cast, no transfer); the session holds the RESULT until the graph is reset
            var o = self.fnn.records[ri].outs[which_output]
            ref f = result_at(o.result)[].arrays[o.field]
            if f.dtype >= 0 and f.dtype < _FN_LAYOUT_BITS:
                rec.in_kinds.append(FN_IN_FIELD)
                return FnView(Int(f.data.unsafe_ptr()), f.dtype, fn_field_dims(f), FN_IN_FIELD)
            comptime if Self.E.IS_DEVICE:
                if f.on_device():
                    # lane w880: the earlier node answered on the device: lent there to a function that reads it there,
                    # else its own words, in their own width, downloaded once
                    var kept = fn_field_dtype(f)
                    if (reads & (1 << kept)) != 0:
                        rec.in_kinds.append(FN_IN_FIELD)
                        return FnView(f.device_word(0), kept, fn_field_dims(f), FN_IN_FIELD, True)
                    if lent.down[i] == 0:
                        var nbytes = f.count() * member_dtype_bytes(kept)
                        lent.held.append(List[Float32](length=(nbytes + 3) // 4, fill=Float32(0)))
                        lent.down[i] = Int(lent.held[len(lent.held) - 1].unsafe_ptr())
                        fn_fetch(self.ex, f.device_word(0), lent.down[i], nbytes)
                        rec.downloads += 1
                    rec.in_kinds.append(FN_IN_DOWNLOAD)
                    return FnView(lent.down[i], kept, fn_field_dims(f), FN_IN_DOWNLOAD)
        var dims = self.shapes[slot].dims()
        var dtype = MEMBER_I32 if self.int_words[slot] else MEMBER_F32
        comptime if Self.E.IS_DEVICE:
            if (reads & (1 << dtype)) != 0 and self.shapes[slot].count() > 0:
                # lane w880: the tensor's words lent where they lie. The function's kernels run on this executor's queue,
                # behind the work that writes them (autograd/function_lend.mojo ONE QUEUE): no wait
                var there = self.tape.value_of(self.ex, x[i])
                rec.in_kinds.append(FN_IN_TENSOR)
                return FnView(Int(there), dtype, dims^, FN_IN_TENSOR, True)
            # a device tensor read by a function on the host: ONE download into host words this call holds (counted
            # here). The words' buffer does not move with the list that holds them
            if lent.down[i] == 0:
                var n = self.shapes[slot].count()
                var device_words = self.tape.value_of(self.ex, x[i])
                lent.held.append(List[Float32](length=n, fill=Float32(0)))
                lent.down[i] = Int(lent.held[len(lent.held) - 1].unsafe_ptr())
                self.ex.download(FP(unsafe_from_address=lent.down[i]), device_words, n)
                rec.downloads += 1
            rec.in_kinds.append(FN_IN_DOWNLOAD)
            return FnView(lent.down[i], dtype, dims^, FN_IN_DOWNLOAD)
        else:
            # a host tensor's own float32 (or int32) words, lent by address: no copy
            var at = self.tape.value_of(self.ex, x[i])
            if not lent.synced:
                self.ex.sync()
                lent.synced = True
            rec.in_kinds.append(FN_IN_TENSOR)
            return FnView(Int(at), dtype, dims^, FN_IN_TENSOR)

    @always_inline
    def _function_lend_input[wide: Bool = False](
        mut self, plan: FnPlan, k: Int, hs: List[Int], x: List[Tensor], mut rec: FnRecord, mut lent: FnLending,
        mut block: CArrayBlock
    ) raises:
        """Array argument `k` of a node, a plain tensor ({"@input": i}): `_function_run`'s own statements for it, moved
        here whole and inlined there (lane w998a), so that the lending of a node with a marked argument
        (`_function_lend_marked`) runs the same ones.

        THE FORM (lane w1009; the audit's doubt was `@always_inline` on a raising method of a generic struct with a
        `comptime if` inside): the decorator, `mut self` and `raises` on a method of a generic struct are
        x_decomp/pca_randomized.mojo `RKit.normalized`'s, which every unit that holds the PCA compiles. This method
        now has that form exactly: its one compile-time choice is written as the constant it is in a plain condition
        (`Self.E.IS_DEVICE`, as `_function_tensor` writes `resident == Self.E.IS_DEVICE`), which a host session's
        instance folds away with the call behind it, so a host session still compiles and runs nothing of it.
        (decomposition/structured_run.mojo `_pass` is the same decorator on a raising method of a generic struct WITH a
        `comptime if`, on a `self` that is not `mut`: either form compiles there.)"""
        if wide and self._is_wide(self._slot(hs[plan.array_inputs[k]])):
            # lane w1456: a float64 tensor of the session is lent as the float64 array it is, and makes the call a float64
            # call (`FnRecord.wide`). Lane w1463: `wide` is this method's compile-time word, written as the constant it
            # is in a plain condition (THE FORM above): True in the instance of a call that came through `_op_run_wide`
            # (one of its operands is no ordinary handle), False in every other call's, which folds this away whole
            # (lane w1456: one Int compare an array of every call)
            rec.wide = True
            self._function_lend_wide(plan, k, hs, x, rec, lent, block)
            return
        var reads = plan.reads(k)
        if Self.E.IS_DEVICE and plan.member.kind != MEMBER_NONE:
            # lane w887: the state named before X says whether it reads X there (a device session only)
            reads = self._member_reads(plan, k, hs, rec, lent)
        var v = self._function_lend(plan.array_inputs[k], hs, x, plan.array_keys[k], reads, rec, lent)
        if v.on_device:
            if plan.member.kind != MEMBER_NONE:
                # lane w887: an estimator copies the words on its own queue (`MemberLent`), so this session's queue is
                # drained before the call. Lane w1122: ONCE a call, after the last array is lent (`_function_run`),
                # where each lent array waited (`FnLending.drain`)
                lent.drain = True
            # lane w880: lent where it lies on the device, by the core's own device record; lane w1132: an estimator is told
            # that this session keeps its answer there (a function says so itself: FN_KEEPS_THERE)
            block.add_described(plan.array_keys[k], device_lend_record(v.address, v.dtype, v.dims,
                                                                       plan.member.kind != MEMBER_NONE),
                                device_lend_word(v.dtype), v.dims)
        else:
            block.add(plan.array_keys[k], v.address, v.dtype, v.dims)

    def _function_lend_marked[wide: Bool = False](
        mut self, plan: FnPlan, hs: List[Int], x: List[Tensor], mut rec: FnRecord, mut lent: FnLending,
        mut block: CArrayBlock
    ) raises:
        """Lanes w998, w998a: the array arguments of a node that has one of a MARKED form (autograd/function_args.mojo
        FN_ARG_MARKED and up: a tensor written in place, pairs read as complex64, a state the plan holds) or that keeps
        its answers on a device (FN_SP_KEEPS): each in its place, the marked ones by their own lending, every other by
        the lending every node takes. Reached by such a node only (the plan's one word, FN_SP_MARKED)."""
        for k in range(len(plan.array_keys)):  # small-loop(the call's array arguments)
            var form = plan.args.forms[k]
            if form == FN_ARG_INPUT:
                self._function_lend_input[wide](plan, k, hs, x, rec, lent, block)
            elif form < FN_ARG_MARKED:
                self._function_lend_form(plan, k, hs, x, rec, lent, block)
            elif form == FN_ARG_PAIRS:
                self._function_lend_pairs[wide](plan, k, hs, x, rec, lent, block)
            elif form == FN_ARG_STATE_HELD:
                # the state is the plan's own, an object of the caller's given as the estimator
                # (autograd/member_node.mojo `member_plan_read`): no input of the node names it
                member_held_plan(plan.member, rec.member)
                rec.in_names.append(String("@state"))
                rec.in_kinds.append(FN_IN_FIELD)
            elif form == FN_ARG_WIDE:  # lane w1026: after every older form but the one below
                self._function_lend_wide(plan, k, hs, x, rec, lent, block)
            else:
                self._function_lend_written(plan, k, hs, x, rec, lent, block)
        # lane w1026 (lane w917a's need 5): a recording call with an input that requires a gradient asks the function for
        # its kept output, which its derivative rule reads (core/function_call.mojo FUNCTION_KEEPS_OUTPUT): one array of no
        # element under that key, before the device mark below, which stays last. A call that records nothing does not
        # ask, and the function then makes and answers nothing more than it did
        if (plan.special & FN_SP_KEPT) != 0 and len(rec.grad_input) > 0:
            var nothing: List[Int] = [0]
            block.add(String(FN_KEEPS_OUTPUT), 0, MEMBER_U8, nothing)
        # lane w998 (lane w930's need 14): a device session keeps the answers of a function that answers its arrays on
        # the device for such a caller (datasets.make_*): the block's last key says so, an array of no element (the
        # block gives it its own extents' address: nothing reads through it; core/function_call.mojo
        # FUNCTION_KEEPS_THERE). The next node then reads the answers where they lie: no upload. A host session
        # compiles none of it
        comptime if Self.E.IS_DEVICE:
            if (plan.special & FN_SP_KEEPS) != 0:
                var no_element: List[Int] = [0]
                block.add(String(FN_KEEPS_THERE), 0, MEMBER_U8, no_element)

    def _function_lend_form(
        mut self, plan: FnPlan, k: Int, hs: List[Int], x: List[Tensor], mut rec: FnRecord, mut lent: FnLending,
        mut block: CArrayBlock
    ) raises:
        """Array argument `k` of a node when it is no tensor (autograd/function_args.mojo, lane w884): texts or numbers of
        the mapping, a TEXT output of an earlier call, or a sparse matrix, each of its parts lent as every input is."""
        var form = plan.args.forms[k]
        var part = plan.args.parts[k]
        if form == FN_ARG_STATE:
            self._member_lend(plan, hs[plan.array_inputs[k]], hs, x, rec)  # lane w887
            return
        if form == FN_ARG_TEXT or form == FN_ARG_CONST:
            fn_lend_held(plan.args, part, plan.array_keys[k], block)
            return
        if form == FN_ARG_TEXT_FIELD:
            var slot = self._slot(hs[plan.array_inputs[k]])
            var ri = self.fnn.record_of(slot, self.generation[slot])
            if ri < 0:
                raise Error("ValueError: Session.function: " + plan.name + ": argument '" + plan.array_keys[k]
                            + "' names a text of input " + String(plan.array_inputs[k]) + ", which is not the output "
                            + "of a function node of the current graph")
            fn_lend_text_field(self.fnn.records[ri], plan.name, plan.array_keys[k], plan.args.fields[part], block)
            rec.in_names.append(plan.array_keys[k].copy())
            rec.in_kinds.append(FN_IN_FIELD)
            return
        if form == FN_ARG_TABLE:  # lane w887: each column lent as every input is, read on the host
            ref t = plan.args.tables[part]
            var columns = List[FnView](capacity=len(t.inputs))
            for c in range(len(t.inputs)):  # small-loop(the table's columns)
                if t.inputs[c] < 0:  # (lane w897: an array of the call's own)
                    columns.append(fn_held_view(plan.args, t.inputs[c]))
                    continue
                columns.append(self._function_lend(t.inputs[c], hs, x, t.lent_as[c], 0, rec, lent))
            fn_lend_table(plan.name, plan.array_keys[k], t, columns, block)
            return
        ref s = plan.args.sparse[part]
        # (one with a part of the call's own is read on the host, every part, unless the function reads index arrays there always: w1381)
        var whole = min(s.inputs[0], min(s.inputs[1], s.inputs[2])) >= 0
        var reads = plan.reads(k) if whole or (plan.reads(k) & (1 << MEMBER_I32)) == 0 else 0
        if (Self.E.IS_DEVICE and whole and plan.member.op == MEMBER_OP_FIT and plan.member.kind != MEMBER_NONE
                and plan.array_keys[k] != "X" and plan.array_keys[k] != "y" and fn_lends(self.ex)
                and (self._member_asked(plan, rec, lent) & 4) != 0):
            # lane w1090: the state's own answer, for an estimator's fit given a sparse keyword array (a merge tree's
            # connectivity; the fit's schema declares it, "device_read" of the array: audit w1090b). The estimator reads
            # the words on its own queue: a wait, as `_function_lend_input`'s. Lane w1122: the call's ONE wait, made after
            # the parts below are lent (`FnLending.drain`); it stood here, before them, so a part whose words a launch
            # had still to make (a view read densely, an integer answer's cast) could be read before that launch ran
            reads = (1 << MEMBER_F32) | (1 << MEMBER_I32)
            lent.drain = True
        var views = List[FnView](capacity=4)
        for p in range(3):  # small-loop(the matrix's three parts)
            if s.inputs[p] < 0:  # (lane w897: an array of the call's own)
                views.append(fn_held_view(plan.args, s.inputs[p]))
                continue
            views.append(self._function_lend(s.inputs[p], hs, x, s.lent_as[p], reads, rec, lent))
        if s.shape_input >= 0:  # (two numbers the descriptor holds, read here: never lent on the device)
            views.append(self._function_lend(s.shape_input, hs, x, s.lent_as[3], 0, rec, lent))
        fn_lend_sparse(plan.name, plan.array_keys[k], s, views, block)

    def _function_lend_written(
        mut self, plan: FnPlan, k: Int, hs: List[Int], x: List[Tensor], mut rec: FnRecord, mut lent: FnLending,
        mut block: CArrayBlock
    ) raises:
        """Lane w998 (w904's W1): array argument `k`, a tensor the function WRITES IN PLACE (autograd/function_args.mojo
        FN_ARG_WRITTEN: torch.nn.init's tensor, clip_grad_norm_'s gradients, an out=), lent as the tensor's own words, so
        that the tensor itself changes, as the reference changes its argument (PyTorch 2.11.0 torch/nn/init.py `eye_`:
        `with torch.no_grad(): torch.eye(*tensor.shape, out=tensor, ...)` then `return tensor`). A host session lends
        its float32 or int32 words by address; a device session lends them where they lie to a function that writes
        there (its schema's "device_write"). A wider field an earlier function kept beside the tensor is forgotten
        (`_function_forget`). Nothing is recorded on the tape for the write, and the tensor's storage takes a new
        version after the call (`_function_written`). Once per in-place array per call.

        WHAT MAY BE WRITTEN IS PYTORCH'S RULE (lane w998a; torch 2.11.0, torch/csrc/autograd/VariableTypeUtils.h
        `check_inplace` and `throw_error_out_requires_grad`, read for behaviour):
          - a write the reference makes under no_grad (FN_SP_NO_GRAD: torch.nn.init's functions, clip_grad_norm_) is
            always made, a leaf that requires a gradient included;
          - any other write is an out=: while the session records, and an argument of the call requires a gradient
            (the written tensor is one of them), it is refused in the words PyTorch gives a function with an out=
            (`throw_error_out_requires_grad`: "<name>(): functions with out=... arguments don't support automatic
            differentiation, but one of the arguments requires grad."), whichever argument it is. Lane w1009: this is
            the message for a written tensor that is a LEAF requiring a gradient too; PyTorch's "a leaf Variable that
            requires grad is being used in an in-place operation." is `check_inplace`'s, which its in-place METHODS
            call (x.add_(y)) and its out= functions do not, and no function here is one: lane w998a raised it for
            such a leaf. A session that does not record (PyTorch's no_grad) writes it;
          - a tensor that is a view is written THROUGH (lane w1009: every view, as PyTorch writes through them): a
            reshape, a flatten and a detach share their base's words; a transpose, a permutation and a rank-N
            (sliced) view hand the written words to their base after the call (`Tape.written_in_place`: a strided
            scatter), and the version that moves is the base's. Refused before anything runs, in PyTorch's words:
            a tensor several of whose elements are one word of its base (`Tape.refuse_view_write`), but for a write of
            one value to every element (FN_SP_FILLS), which PyTorch makes there too.
        A TENSOR OF A DEVICE SESSION IS WRITTEN ON ITS DEVICE (lane w998a): a function that writes its array in host
        memory alone is refused in words. (Before: the tensor's words came home, were written there and were sent
        back, one download and one upload behind the call, the upload through an address made from an integer.)"""
        var i = plan.array_inputs[k]
        var slot = self._slot(hs[i])
        if (plan.special & FN_SP_NO_GRAD) == 0 and len(rec.grad_input) > 0:
            # (`rec.grad_input` holds the inputs exactly when the session records and one requires a gradient; the
            # written tensor is an input of the node, so a leaf that requires a gradient given as out= comes here)
            raise Error("RuntimeError: " + plan.name + "(): functions with out=... arguments don't support automatic "
                        + "differentiation, but one of the arguments requires grad.")
        self.tape.refuse_view_write(x[i], (plan.special & FN_SP_FILLS) != 0)
        self._function_forget(slot)
        # THE one lending path (`_function_lend`): the tensor's own words (a field that IS its storage is the same
        # words); `reads` of a written argument is where the function writes it (`FnPlan.reads`)
        var v = self._function_lend(i, hs, x, plan.array_keys[k], plan.reads(k), rec, lent)
        if v.on_device:
            block.add_described(plan.array_keys[k], device_lend_record(v.address, v.dtype, v.dims),
                                device_lend_word(v.dtype), v.dims)
            return
        comptime if Self.E.IS_DEVICE:
            if self.shapes[slot].count() > 0:
                raise Error("TypeError: Session.function: " + plan.name + ": argument '" + plan.array_keys[k]
                            + "' is written in place, and " + plan.name + " writes it in host memory only: a tensor of "
                            + "a session on a device is written on its device, never through a copy brought to the "
                            + "host and sent back. Leave '" + plan.array_keys[k] + "' out (the node then answers a "
                            + "tensor of the session), or use a session on the CPU")
        block.add(plan.array_keys[k], v.address, v.dtype, v.dims)

    def _function_lend_pairs[wide: Bool = False](
        mut self, plan: FnPlan, k: Int, hs: List[Int], x: List[Tensor], mut rec: FnRecord, mut lent: FnLending,
        mut block: CArrayBlock
    ) raises:
        """Lane w998 (lane w930's need 15, lane w916a's need 7): array argument `k`, a tensor of float32 PAIRS whose last
        axis is 2, read by the function as complex64 without that axis ({"@input": i, "@complex": true}): the same
        words, their real and imaginary parts as they lie, no copy and no cast, on every column the same statements. A
        tensor that an earlier function answered as complex is lent as every input is: its field says what it is. A
        device session lends the words where they lie to a function that reads complex64 there, else one download.
        A field of float64 pairs an earlier function kept beside the tensor is read as complex128, which the function's
        own admission takes or casts. Refused in words: ids, and a last axis that is not 2. Once per such array per
        call."""
        var i = plan.array_inputs[k]
        # THE one lending path (`_function_lend`). Its test of a tensor's float32 words on the device is the function's
        # complex64 here: the float32 bit is set from the complex64 one, and float64 pairs come home (no function reads
        # complex128 on a device)
        var reads = plan.reads(k) & ~((1 << MEMBER_F32) | (1 << MEMBER_F64))
        if (reads & (1 << MEMBER_C64)) != 0:
            reads |= 1 << MEMBER_F32
        # audit w1478a: A FLOAT64 TENSOR OF PAIRS (since lane w1478 a complex128 answer of a float64 call is one) is read as
        # complex128: the field beside it as the field it is, the tensor's own words (two a part) where it has none. They
        # come home unless the function reads complex128 in device memory. `wide` is `_function_lend_input`'s compile-time
        # word: a call of float32 tensors alone holds none of this
        var held_wide = wide and self._is_wide(self._slot(hs[i]))
        if held_wide:
            rec.wide = True
            reads = _FN_READS_WIDE
            if (plan.reads(k) & (1 << MEMBER_C128)) != 0:
                reads |= (1 << MEMBER_C128) | (1 << MEMBER_F64) | (1 << MEMBER_F32)
        var v = self._function_lend(i, hs, x, plan.array_keys[k], reads, rec, lent)
        var dtype = v.dtype
        var dims = v.dims.copy()
        if held_wide and dtype == MEMBER_F32 and len(dims) > 0:
            dtype = MEMBER_F64
            dims[len(dims) - 1] = dims[len(dims) - 1] // 2
        if dtype != MEMBER_C64 and dtype != MEMBER_C128:  # (a complex field says what it is: lent as it is)
            var rank = len(dims)
            if (dtype != MEMBER_F32 and dtype != MEMBER_F64) or rank < 1 or dims[rank - 1] != 2:
                raise Error("TypeError: Session.function: " + plan.name + ": argument '" + plan.array_keys[k]
                            + "' is marked \"@complex\": it must be a tensor of float pairs whose last axis is 2 (the "
                            + "real and the imaginary parts), got shape " + shape_text(self.shapes[self._slot(hs[i])])
                            + (String("") if dtype == MEMBER_F32 or dtype == MEMBER_F64 else String(" of integers")))
            _ = dims.pop()
            dtype = MEMBER_C64 if dtype == MEMBER_F32 else MEMBER_C128
        if v.on_device:
            block.add_described(plan.array_keys[k], device_lend_record(v.address, dtype, dims), device_lend_word(dtype),
                                dims)
        else:
            block.add(plan.array_keys[k], v.address, dtype, dims)

    def _function_lend_wide(
        mut self, plan: FnPlan, k: Int, hs: List[Int], x: List[Tensor], mut rec: FnRecord, mut lent: FnLending,
        mut block: CArrayBlock
    ) raises:
        """Lane w1026: array argument `k`, a WIDE VALUE of a rule's program (autograd/wide.mojo: a float64 a number in two
        float32 words, a last axis of twice as many; {"@input": i, "@wide": true}), read by the function as the float64
        array it is: the same words, as they lie, no copy, no cast and no rounding, on every column the same
        statements (`_function_lend_pairs`' way, of one float64 for a pair of float32). A device session lends the
        words where they lie to a function that reads float64 there, else one download of them as they are. Once per
        such array per call. (Each value is a buffer of its own, `Tape._alloc`, or a function's own float64 field: a
        float64 load finds it aligned.)"""
        var i = plan.array_inputs[k]
        # THE one lending path (`_function_lend`). Its test of a tensor's float32 words on the device is the function's
        # float64 here: the float32 bit is set from the float64 one
        # (lane w1456: the float64 bit itself is kept for the field an earlier function answered, which the one lending
        # path lends in its own width where it lies; a tensor's own words are tested by the float32 bit, as before)
        var reads = plan.reads(k) & ~(1 << MEMBER_F32)
        if (plan.reads(k) & (1 << MEMBER_F64)) != 0:
            reads |= 1 << MEMBER_F32
        reads |= _FN_READS_WIDE  # (lane w1456: this is the lending of a float64 tensor: `_function_lend` refuses every other)
        var v = self._function_lend(i, hs, x, plan.array_keys[k], reads, rec, lent)
        if v.dtype == MEMBER_F64 or v.dtype == MEMBER_C128:
            # lane w1456: the float64 field a float64 call kept beside this tensor (the tensor is a view of those very
            # words, `_function_tensor`): lent as the field it is, its own shape. Audit w1478a: a complex128 field too (its
            # tensor is float64 pairs since lane w1478, the field's shape without their axis of 2): fft.ifft of what fft.fft
            # answered in float64 was refused here as no wide value
            if v.on_device:
                block.add_described(plan.array_keys[k], device_lend_record(v.address, v.dtype, v.dims),
                                    device_lend_word(v.dtype), v.dims)
            else:
                block.add(plan.array_keys[k], v.address, v.dtype, v.dims)
            return
        var dims = v.dims.copy()
        var rank = len(dims)
        if v.dtype != MEMBER_F32 or rank < 1 or dims[rank - 1] % 2 != 0:
            raise Error("TypeError: Session.function: " + plan.name + ": argument '" + plan.array_keys[k]
                        + "' is marked \"@wide\": it must be a wide value of a rule's program (two float32 words a "
                        + "number), got shape " + shape_text(self.shapes[self._slot(hs[i])]))
        dims[rank - 1] = dims[rank - 1] // 2
        if v.on_device:
            block.add_described(plan.array_keys[k], device_lend_record(v.address, MEMBER_F64, dims),
                                device_lend_word(MEMBER_F64), dims)
        else:
            block.add(plan.array_keys[k], v.address, MEMBER_F64, dims)

    # lane w887 begin: AN ESTIMATOR AS A NODE (autograd/member_node.mojo, module note): the state a call is given, the
    # state it takes over, and what its answer depends on. Reached by an estimator node only.
    def _member_lend(mut self, plan: FnPlan, h: Int, hs: List[Int], x: List[Tensor], mut rec: FnRecord) raises:
        """The state the tensor `h` holds, given to the call `rec` records. The state's record is found from the handle
        (one dictionary read), and its class is compared as one word. A state fitted on tensors that require a gradient
        makes this call depend on them: they become inputs of its record."""
        var slot = self._slot(h)
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri < 0:
            raise Error(member_state_refusal(plan.name, False))
        ref given = self.fnn.records[ri].member
        var part = given.place(self.fnn.output_of(slot))
        if part < -1:
            raise Error(member_state_refusal(plan.name, False))
        rec.member.family = given.family
        rec.member.state = given.state
        rec.member.class_word = given.class_word
        rec.member.on_gpu = given.on_gpu
        rec.member.shared = given.shared
        # (lane w1009: an object of the caller's own stays the caller's through every method that changes it; a Bool
        # copied where four words are)
        rec.member.borrowed = given.borrowed
        var moved = given.moved
        if part >= 0:  # a state another state answered (best_estimator_)
            rec.member.family = given.answered[part].family
            rec.member.state = given.answered[part].state
            rec.member.class_word = given.answered[part].class_word
            rec.member.on_gpu = given.answered[part].on_gpu
            # (lane w998: a state a function was given and answered back has another owner: a method that changes it
            # works on a copy of its own, as on a saved state, and takes nothing over)
            rec.member.shared = given.answered[part].borrowed
            # (audit of lane w1009: a state ANOTHER state answered is never the caller's own object itself, whoever
            # owns the record that answered it: a method that changes it in place takes it over and frees it, as
            # before. With the answering record's mark inherited, a state taken over from an object of the caller's
            # own would have been owned by no one and never freed)
            rec.member.borrowed = False
            moved = given.answered[part].moved
        if rec.member.state == 0:
            raise Error(member_state_refusal(plan.name, moved))
        if rec.member.class_word != plan.member.class_word:
            raise Error(member_class_refusal(plan.name, self.fnn.records[ri].name))
        rec.member.source = ri
        rec.member.part = part
        rec.member.fitted_as = given.fitted_as if part < 0 else MEMBER_FIT_OTHER
        rec.member.keeps_fits = part < 0 and given.keeps_fits  # lane w907a
        rec.in_names.append(String("@state"))
        rec.in_kinds.append(FN_IN_FIELD)
        if len(given.fitted_on) == 0:
            return
        if rec.member.fitted_as == MEMBER_FIT_NAMED:  # (one compare for every other state that depends on tensors)
            rec.member.fitted_inputs = given.fitted_inputs.copy()
            rec.member.fitted_keys = given.fitted_keys.copy()
            rec.member.fitted_values = given.fitted_values.copy()
        if len(given.fitted_names) > 0:
            # lane w1097: the settings the state was made with, by name (a state clone_with_theta answered depends on its
            # theta as one made with it does). Only for a state that depends on tensors. Audit w1097a: of a state that was
            # fitted since too (MEMBER_FIT_OTHER then), so that a refusal names them
            rec.member.fitted_names = given.fitted_names.copy()
            if given.fitted_as == MEMBER_FIT_SETTINGS:
                rec.member.fitted_as = MEMBER_FIT_SETTINGS
        if len(rec.grad_input) == 0:
            for j in range(len(x)):  # small-loop(the node's inputs)
                rec.grad_input.append(x[j])
                rec.grad_ids.append(self.int_words[self._slot(hs[j])])
        for j in range(len(given.fitted_on)):  # small-loop(the tensors the state was fitted on that need a gradient)
            rec.grad_input.append(given.fitted_on[j])
            # (lane w1100: a classifier's labels hold integer words; one shift of the state's word)
            rec.grad_ids.append(member_fitted_label(given.fitted_labels, j))

    def _member_values(mut self, mut plan: FnPlan, hs: List[Int], x: List[Tensor], mut rec: FnRecord) raises:
        """The estimators of the session among this call's values ({"@state": {"@input": i}}, autograd/member_node.mojo AN
        ESTIMATOR GIVEN AS A VALUE), each one's state in its place: one dictionary read each, no copy of a state. One fitted
        on tensors that require a gradient makes the call depend on them, and the state a construction makes too. Reached
        only by a node that has one (lane w907a)."""
        for k in range(len(plan.member.lent)):  # small-loop(the estimators one call is given: one or a few)
            var at = plan.member.lent[k]
            var slot = self._slot(hs[at.input])
            var ri = self.fnn.record_of(slot, self.generation[slot])
            var part = self.fnn.records[ri].member.place(self.fnn.output_of(slot)) if ri >= 0 else -2
            if part < -1:
                raise Error(member_state_refusal(plan.name, False))
            ref given = self.fnn.records[ri].member
            var state = given.state if part < 0 else given.answered[part].state
            if state == 0:
                raise Error(member_state_refusal(plan.name, given.moved if part < 0 else given.answered[part].moved))
            var makes = plan.member.kind == MEMBER_NEW
            if makes:
                member_lent_put(plan.member.new_values, at, state)
            else:
                member_lent_put(plan.values, at, state)
            rec.in_names.append(String("@state"))
            rec.in_kinds.append(FN_IN_FIELD)
            if len(given.fitted_on) > 0 and len(rec.grad_input) == 0:
                for j in range(len(x)):  # small-loop(the node's inputs)
                    rec.grad_input.append(x[j])
                    rec.grad_ids.append(self.int_words[self._slot(hs[j])])
            for j in range(len(given.fitted_on)):  # small-loop(the tensors that one was fitted on that need a gradient)
                rec.grad_input.append(given.fitted_on[j])
                var labels = member_fitted_label(given.fitted_labels, j)  # (lane w1100)
                rec.grad_ids.append(labels)
                if makes:
                    if labels and len(rec.member.fitted_on) < 62:
                        rec.member.fitted_labels |= 1 << len(rec.member.fitted_on)
                    rec.member.fitted_on.append(given.fitted_on[j])
                    rec.member.keeps_fits = True
            if makes:
                rec.member.fitted_as = MEMBER_FIT_OTHER

    def _member_asked(self, plan: FnPlan, rec: FnRecord, mut lent: FnLending) raises -> Int:
        """What the state of an estimator node reads on the device for this call (autograd/member_node.mojo
        `member_reads_device`: 1 its X, 2 a fit's y, 4 a fit's sparse keyword array). ONE QUESTION OF THE LIBRARY A CALL
        (audit w1090b): the first array that needs the answer asks, and the call's lending keeps it for the others. Lane
        w1090 asked once for X and again for y, and a third time for a sparse array: the same question, the same answer.
        One compare for every array after the first."""
        if lent.member_reads < 0:
            lent.member_reads = member_reads_device(plan.member, rec.member)
        return lent.member_reads

    def _member_reads(self, plan: FnPlan, k: Int, hs: List[Int], rec: FnRecord, mut lent: FnLending) raises -> Int:
        """The dtypes in which an estimator node's array argument `k` is read on the device (`FnPlan.reads`' form):
        float32 for a matrix X that the state's own operation reads there (`_member_asked`), float32 or int32 for a fit's
        y beside a lent X that the fit reads there too (lane w1090), none for every other array. The library is asked
        once a call, whichever array comes first."""
        if ((rec.member.family == MEMBER_FAMILY_CONFORMAL or rec.member.family == MEMBER_FAMILY_EXPLAIN) and fn_lends(self.ex)
                and (self._member_asked(plan, rec, lent) & 64) != 0):
            # (lane w1143: a conformal wrapper's rows and targets; lane w1184: an explainer's rows and labels)
            return self._member_reads_block(plan, k, hs)
        if plan.array_keys[k] == "sample_weight":
            return self._member_reads_w(plan, k, hs, rec, lent)  # (lane w1090c)
        if (rec.member.family == MEMBER_FAMILY_CHOLESKY and (plan.array_keys[k] == "A" or plan.array_keys[k] == "B")
                and fn_lends(self.ex)):
            return self._member_reads_x(plan, k, hs, rec, lent)  # (lane w1132b: its matrix, its right-hand sides)
        if (plan.array_keys[k] != "X" and plan.array_keys[k] != "y") or not fn_lends(self.ex):
            # (lane w1183) a recurrent network's lengths, h_0 and c_0, where its state reads X there (bit 1)
            if (member_keyword_lent(rec.member.family, plan.array_keys[k]) and fn_lends(self.ex)
                    and (self._member_asked(plan, rec, lent) & 1) != 0):
                return member_keyword_dtypes(plan.array_keys[k])
            return 0
        if plan.array_keys[k] == "y":
            return self._member_reads_y(plan, k, hs, rec, lent)
        return self._member_reads_x(plan, k, hs, rec, lent)

    def _member_reads_block(self, plan: FnPlan, k: Int, hs: List[Int]) raises -> Int:
        """`_member_reads` of the rows and the targets a method takes in its array block (the state's answer, bit 64): a
        float32 matrix, a vector of float32 or int32 targets. An array of its fit_params or predict_params is read on the
        host."""
        var slot = self._slot(hs[plan.array_inputs[k]])
        if self.shapes[slot].count() < 1:
            return 0
        var dtypes = member_lend_block_dtypes(plan.array_keys[k], self.shapes[slot].ndim)
        # (a tensor of whole numbers is lent only to a reader of int32)
        return 0 if self.int_words[slot] and (dtypes & (1 << MEMBER_I32)) == 0 else dtypes

    def _member_reads_x(self, plan: FnPlan, k: Int, hs: List[Int], rec: FnRecord, mut lent: FnLending) raises -> Int:
        """`_member_reads` of X, the call's array argument `k` (its statements, in a function of their own since lane
        w1090c, so that the weights' question asks them of X too without asking `_member_reads` again)."""
        var slot = self._slot(hs[plan.array_inputs[k]])
        # (lane w1183) OF ANY RANK: the call lays it out in its method's form, or refuses it in the words a host X is refused
        # in (capi `_strided_in`); a key of another name is a matrix
        var axes = self.shapes[slot].ndim
        if self.shapes[slot].count() < 1 or axes < 1 or (axes != 2 and plan.array_keys[k] != "X"):
            return 0
        var asked = self._member_asked(plan, rec, lent)
        # (lane w1180) bits 512 and 16: a Prophet model's times, at its fit and its predict, in float32, int32 or float64
        var times = axes == 1 and (asked & (512 | 16)) == (512 | 16)
        if (asked & 1) == 0 or (self.int_words[slot] and (asked & 128) == 0 and not times):
            return 0
        # (lane w1452: the rule is core/member_lend_dtypes.mojo's, which the C entry asks for a caller's own tensor too)
        return member_lend_x_dtypes(rec.member.family, asked, axes, plan.array_keys[k] == "X")

    def _member_reads_y(self, plan: FnPlan, k: Int, hs: List[Int], rec: FnRecord, mut lent: FnLending) raises -> Int:
        """`_member_reads` of a fit's y (lane w1090): float32 or int32, a vector or a matrix, when its X is a float32 tensor
        of this session that the same fit is lent, and the fit reads y in device memory. A y of another call, or beside an
        X read on the host, comes to the host as before. A few tests a fit given a y, in a device session only."""
        # (lane w1143: a score's y as a fit's)
        # (lane w1145) bit 256: a call that is neither whose state reads its second operand there
        var fitting = (plan.member.op == MEMBER_OP_FIT or plan.member.op == MEMBER_OP_PARTIAL_FIT
                       or plan.member.op == MEMBER_OP_SCORE)
        if not fitting and (self._member_asked(plan, rec, lent) & 256) == 0:
            return 0
        var x_at = -1
        for j in range(len(plan.array_keys)):  # small-loop(the call's array arguments: a few)
            if plan.array_keys[j] == "X" and plan.args.forms[j] == FN_ARG_INPUT:
                x_at = j
        var slot = self._slot(hs[plan.array_inputs[k]])
        if self.shapes[slot].count() < 1 or self.shapes[slot].ndim < 1 or self.shapes[slot].ndim > 2:
            return 0
        if x_at < 0:
            # (lane w1132c) a fit that has no X, a series or durations: its y alone, where the state reads it (bit 32). An X
            # given in another form (numbers of the call, a table) is a fit's with one: y comes home as before
            if "X" in plan.array_keys or (self._member_asked(plan, rec, lent) & 32) == 0:
                return 0
            return self._member_y_dtypes(slot, self._member_asked(plan, rec, lent))
        var xs = self._slot(hs[plan.array_inputs[x_at]])
        var asked = self._member_asked(plan, rec, lent)
        # (lane w1183: beside an X of any rank, exactly when `_member_reads_x` lends it: the same question, asked of the same
        # call's lending)
        var times = self.shapes[xs].ndim == 1 and (asked & (512 | 16)) == (512 | 16)  # (lane w1180: as there)
        var ri = self.fnn.record_of(xs, self.generation[xs])
        if ri >= 0:
            # (an earlier node's answer: `_function_lend` lends it on the device only where it lies there in float32)
            var o = self.fnn.records[ri].outs[self.fnn.output_of(xs)]
            ref f = result_at(o.result)[].arrays[o.field]
            if (f.dtype >= 0 and f.dtype < _FN_LAYOUT_BITS) or (f.on_device() and not self._member_x_lent(
                    fn_field_dtype(f), asked | 128 if times else asked)):  # (lane w1132c)
                return 0
        if self._member_reads_x(plan, x_at, hs, rec, lent) == 0 or (asked & (2 if fitting else 256)) == 0:
            return 0
        return self._member_y_dtypes(slot, asked)

    def _member_x_lent(self, dtype: Int, asked: Int) -> Bool:
        """Whether an X that lies on the device in `dtype` is lent there to a state of the answer `asked`
        (`_member_reads_x`'s dtypes)."""
        return (dtype == MEMBER_F32 or (dtype == MEMBER_F64 and (asked & (16 | 128)) != 0)
                or (dtype == MEMBER_I32 and (asked & 128) != 0))

    def _member_y_dtypes(self, slot: Int, asked: Int) -> Int:
        """The dtypes of a y the state reads in device memory (`_member_reads_y`): float32 and int32, and (bit 16, lane
        w1132c) one column of float64, an earlier call's answer in its own width."""
        return member_lend_y_dtypes(asked, (asked & 16) != 0 and self.shapes[slot].count() == self.shapes[slot].dims()[0])

    def _member_reads_w(self, plan: FnPlan, k: Int, hs: List[Int], rec: FnRecord, mut lent: FnLending) raises -> Int:
        """`_member_reads` of a fit's sample weights (lane w1090c): float32, a vector of X's rows, when X is a float32
        tensor of this session that the same fit is lent and the fit reads its weights in device memory (the state's
        answer, bit 8). Weights of another call, of another form, or beside an X read on the host come to the host as
        before. A few tests a fit given weights, in a device session only."""
        if (plan.member.op != MEMBER_OP_FIT and plan.member.op != MEMBER_OP_PARTIAL_FIT
                and plan.member.op != MEMBER_OP_SCORE) or not fn_lends(self.ex):  # (lane w1143: a score's too)
            return 0
        var x_at = -1
        for j in range(len(plan.array_keys)):  # small-loop(the call's array arguments: a few)
            if plan.array_keys[j] == "X" and plan.args.forms[j] == FN_ARG_INPUT:
                x_at = j
        var slot = self._slot(hs[plan.array_inputs[k]])
        if x_at < 0 or self.int_words[slot] or self.shapes[slot].ndim != 1 or self.shapes[slot].count() < 1:
            return 0
        # (X is lent exactly when `_member_reads` says so of it: the same question, asked of the same call's lending)
        if self._member_reads_x(plan, x_at, hs, rec, lent) == 0 or (self._member_asked(plan, rec, lent) & 8) == 0:
            return 0
        var xs = self._slot(hs[plan.array_inputs[x_at]])
        var ri = self.fnn.record_of(xs, self.generation[xs])
        if ri >= 0:
            # (an earlier node's answer: `_function_lend` lends it on the device only where it lies there in float32)
            var o = self.fnn.records[ri].outs[self.fnn.output_of(xs)]
            ref f = result_at(o.result)[].arrays[o.field]
            if (f.dtype >= 0 and f.dtype < _FN_LAYOUT_BITS) or (f.on_device() and not self._member_x_lent(
                    fn_field_dtype(f), self._member_asked(plan, rec, lent) & 128)):
                return 0
        return 1 << MEMBER_F32

    def _member_take(mut self, plan: FnPlan, mut rec: FnRecord) raises:
        """After a call that changed its state: this record owns the state from here on, the older one no longer names it,
        and the state remembers the tensors it was fitted on that require a gradient; so do the states a call answered."""
        if plan.moves_kernel and rec.member.source >= 0:  # (lane w906: a rule reads the moved numbers, not the kept ones)
            self.fnn.records[rec.member.source].member.param_keys.clear()
            self.fnn.records[rec.member.source].member.param_values.clear()
        if not plan.member.changes and len(rec.member.answered) == 0:
            if plan.member.kind == MEMBER_NEW and len(plan.args.value_at) > 0 and len(rec.grad_input) > 0:
                self._member_settings(plan, rec)
            return
        var from_record = rec.member.source
        if from_record >= 0 and plan.member.changes:
            if rec.member.part >= 0:
                self.fnn.records[from_record].member.answered[rec.member.part].state = 0
                self.fnn.records[from_record].member.answered[rec.member.part].moved = True
            else:
                self.fnn.records[from_record].member.state = 0
                self.fnn.records[from_record].member.owned = False
                self.fnn.records[from_record].member.moved = True
            # (lane w1009: the caller's own object is taken over as the state to name from here on, and is owned by no
            # record: the caller frees it; autograd/member_node.mojo THE CALLER'S OWN OBJECT)
            rec.member.owned = not rec.member.borrowed
            rec.member.source = -1
            rec.member.part = -1
        rec.member.fitted_as = MEMBER_FIT_OTHER
        if not rec.member.keeps_fits:  # lane w1097 (an empty list for every state without settings that are tensors)
            rec.member.fitted_names.clear()
        # audit w1100a: A STATE MADE WITH SETTINGS THAT ARE TENSORS, AND NOTHING ELSE, THEN FITTED (a penalty's C or alpha:
        # glm/rules_implicit_fit.mojo THE REGULARISATION). The tensors behind this call's own inputs are then exactly
        # those settings (`_member_lend` put them there), and the fit's data is kept behind them, so that a rule through
        # the fit reads both. Three compares for a fit of a state that keeps its dependence; no other call comes here
        var set_fit = (plan.member.fits and rec.member.keeps_fits and len(rec.member.fitted_names) > 0
                       and len(rec.grad_input) == plan.n_inputs + len(rec.member.fitted_names)
                       and rec.member.fitted_names[0] != MEMBER_FIT_THETA)
        if plan.member.fits and (set_fit or not rec.member.keeps_fits) and len(rec.grad_input) > 0:
            # a fit forgets what the state was fitted on before: X, or X and y, in that order, where the rules of a fit
            # may read them (glm/rules_closed_fits.mojo); with anything else given, the tensors alone
            var at_x = -1
            var at_y = -1
            var at_w = -1  # lane w1100: sample_weight, which the implicit rules of a fit read (rules_implicit_fit.mojo)
            for k in range(len(plan.array_keys)):  # small-loop(the call's array arguments)
                # (lane w1249: "A", the name a graph's fit gives its X: PageRank.fit(A))
                if (plan.array_keys[k] == "X" or plan.array_keys[k] == "A") and plan.args.forms[k] == FN_ARG_INPUT:
                    at_x = plan.array_inputs[k]
                elif (plan.array_keys[k] == "y" or plan.array_keys[k] == "batch") and plan.args.forms[k] == FN_ARG_INPUT:
                    at_y = plan.array_inputs[k]  # (audit w1249a: "batch", the name Harmony's fit gives its y)
                elif plan.array_keys[k] == "sample_weight" and plan.args.forms[k] == FN_ARG_INPUT:
                    at_w = plan.array_inputs[k]
            var arrays = 1 + (1 if at_x >= 0 else 0) + (1 if at_y >= 0 else 0) + (1 if at_w >= 0 else 0)
            var wanted = set_fit  # (a setting among the kept tensors requires a gradient: it was kept for that)
            for i in range(plan.n_inputs):  # small-loop(the call's inputs)
                if not rec.grad_ids[i] and self.tape.requires_grad(rec.grad_input[i]):
                    wanted = True
            if not wanted:
                return
            if (at_x >= 0 and arrays == len(plan.array_keys) and (at_w < 0 or (at_y >= 0 and not rec.grad_ids[at_w]))
                    and len(plan.keys) == (1 if len(plan.args.column_names) > 0 else 0)
                    and (at_y >= 0 or not set_fit)):
                if set_fit:
                    for j in range(plan.n_inputs, len(rec.grad_input)):  # small-loop(the settings: one to three)
                        rec.member.fitted_on.append(rec.grad_input[j])
                rec.member.fitted_on.append(rec.grad_input[at_x])
                rec.member.fitted_as = MEMBER_FIT_X
                if at_y >= 0:
                    # (lane w1100: a y of integer words, a classifier's labels, stays beside X as what it is: a rule
                    # through the fit reads it and gives it no gradient. Before, the fit was then "anything else" and
                    # every rule through it was refused. Its bit of `fitted_labels`: its own place among the tensors,
                    # the second one unless settings stand first)
                    if rec.grad_ids[at_y] and len(rec.member.fitted_on) < 62:
                        rec.member.fitted_labels |= 1 << len(rec.member.fitted_on)
                    rec.member.fitted_on.append(rec.grad_input[at_y])
                    rec.member.fitted_as = MEMBER_FIT_XL if rec.grad_ids[at_y] else MEMBER_FIT_XY
                    if at_w >= 0:
                        rec.member.fitted_on.append(rec.grad_input[at_w])
                        rec.member.fitted_as = MEMBER_FIT_XLW if rec.grad_ids[at_y] else MEMBER_FIT_XYW
                if set_fit:
                    rec.member.fitted_as += MEMBER_FIT_SETTINGS  # (16 + the kind of the fit's data: MEMBER_FIT_SET)
                return
            # lane w1106d: A FORECASTER'S fit(y), the series alone, a kind of its own (before, "anything else", and every
            # rule through such a fit was refused): the rule of a forecast through the fit's optimum reads the series
            # (tsa/rules_series.mojo). Reached only by a recorded fit whose input requires a gradient and that
            # was given no X: a few compares of words this call already holds
            if (at_x < 0 and at_y >= 0 and at_w < 0 and arrays == len(plan.array_keys) and len(plan.keys) == 0
                    and not set_fit and not rec.grad_ids[at_y]):
                rec.member.fitted_on.append(rec.grad_input[at_y])
                rec.member.fitted_as = MEMBER_FIT_Y
                return
            # lane w1106h: A FORECASTER MADE WITH ITS SERIES (endog, a setting that is a tensor: AutoARIMA,
            # ExponentialSmoothing, UnobservedComponents) and fitted by fit() with nothing else: the same kind, the
            # series being the one tensor behind the call's own inputs. Before, "anything else". Reached only by such a
            # recorded fit: the compares above, and one of a name
            if (set_fit and at_x < 0 and at_y < 0 and at_w < 0 and arrays == len(plan.array_keys) and len(plan.keys) == 0
                    and len(rec.member.fitted_names) == 1 and rec.member.fitted_names[0] == "endog"
                    and not rec.grad_ids[plan.n_inputs]):
                rec.member.fitted_on.append(rec.grad_input[plan.n_inputs])
                rec.member.fitted_as = MEMBER_FIT_Y
                return
            # lane w1249: ROWS AND A TARGET, AND VALUES OF THE FIT BESIDE THEM (OrderedRMSE.fit(X, y, permutation=..):
            # gbdt/rules_stages.mojo), a kind of its own, for the rule reads the rows too. Before, the target alone or "anything
            # else". Reached only by a recorded fit whose input requires a gradient and that is none of the kinds above
            if (at_x >= 0 and at_y >= 0 and arrays == len(plan.array_keys) and len(plan.keys) > 0 and not set_fit
                    and not rec.grad_ids[at_y] and (at_w < 0 or not rec.grad_ids[at_w])):
                rec.member.fitted_on.append(rec.grad_input[at_x])
                rec.member.fitted_on.append(rec.grad_input[at_y])
                rec.member.fitted_as = MEMBER_FIT_XY_KEYED
                if at_w >= 0:
                    rec.member.fitted_on.append(rec.grad_input[at_w])
                    rec.member.fitted_as = MEMBER_FIT_XYW_KEYED
                return
            # audit w1120d: A TARGET ALONE, WITH OTHER ARGUMENTS BESIDE IT (fit(X, y, AMT=.., EVID=..): nlme/
            # rule_rows_nlme.mojo): y is the one tensor of the call that requires a gradient, and the kind says so, for a rule is
            # handed the tensors without their names. Before, "anything else". Reached only by a recorded fit whose input
            # requires a gradient and that is none of the kinds above
            if at_y >= 0 and not set_fit and not rec.grad_ids[at_y] and self.tape.requires_grad(rec.grad_input[at_y]):
                var alone = True
                for i in range(plan.n_inputs):  # small-loop(the call's inputs)
                    if i != at_y and not rec.grad_ids[i] and self.tape.requires_grad(rec.grad_input[i]):
                        alone = False
                if alone:
                    rec.member.fitted_on.append(rec.grad_input[at_y])
                    rec.member.fitted_as = MEMBER_FIT_Y_KEYED
                    return
            # EVERY OTHER FIT WHOSE ARRAYS ARE PLAIN TENSORS (fit(durations, event_observed, weights=w)): all of them are kept,
            # in the call's order, with their names and the call's other values, for a rule that needs the whole fit
            # (autograd/rule_door.mojo RULE_FIT_NAMED). Before, the tensors that require a gradient alone, without names.
            # Reached only by a recorded fit whose input requires a gradient and that is none of the kinds above
            if not set_fit and self._member_take_named(plan, rec):
                return
        # lane w1250: the rows a conformal classifier is conformalized on, whole and by name, of a state that depended on nothing
        # before (its scores through the held classifier: autograd/member_compose.mojo `_conformity`). Two compares of a
        # recorded call that changes its state and is no fit
        if (plan.member.changes and not plan.member.fits and len(rec.grad_input) == plan.n_inputs and plan.n_inputs > 0
                and plan.member.member == "conformalize" and self._member_take_named(plan, rec)):
            return
        # lane w1250: an optimizer's bind_params keeps the extents of the arrays and none of their values: its state depends on
        # what it depended on before, the settings that were tensors (training/rules_optimizer_steps.mojo). One compare of a
        # recorded call that changes its state and is no fit
        if plan.member.changes and not plan.member.fits and plan.member.member == "bind_params":
            for j in range(plan.n_inputs, len(rec.grad_input)):  # small-loop(those settings: none for most)
                rec.member.fitted_on.append(rec.grad_input[j])
            if len(rec.member.fitted_names) > 0:
                rec.member.fitted_as = MEMBER_FIT_SETTINGS
            return
        for j in range(len(rec.grad_input)):  # small-loop(the call's inputs, when one of them requires a gradient)
            if not rec.grad_ids[j] and self.tape.requires_grad(rec.grad_input[j]):
                rec.member.fitted_on.append(rec.grad_input[j])
        if (len(rec.member.fitted_on) == 1 and not plan.member.changes and len(rec.grad_input) == plan.n_inputs
                and plan.member.member == "clone_with_theta"):
            # lane w1097: the kernel clone_with_theta answered depends on theta alone, its free numbers' logarithms (the
            # one input beside the state it was called on, which depends on no tensor itself)
            rec.member.fitted_as = MEMBER_FIT_SETTINGS
            rec.member.fitted_names.append(String(MEMBER_FIT_THETA))

    def _member_take_named(self, plan: FnPlan, mut rec: FnRecord) raises -> Bool:
        """The tensors a fit was given, each with its argument's name, and the fit's other values, into the record
        (autograd/rule_door.mojo RULE_FIT_NAMED). False, and nothing is written: an array in another form (sparse parts, a
        table, texts), a setting that is a tensor, or a value that lies with the caller."""
        if len(plan.args.value_at) > 0:
            return False
        var count = 0
        for k in range(len(plan.array_keys)):  # small-loop(the call's array arguments)
            var form = plan.args.forms[k]
            if form == FN_ARG_INPUT:
                count += 1
            elif form != FN_ARG_STATE and form != FN_ARG_STATE_HELD:
                return False
        for k in range(len(plan.keys)):  # small-loop(the call's other values)
            if plan.values[k].lent_count != 0 or len(plan.values[k].handles) > 0:
                return False
        if count == 0 or count > 62:
            return False
        rec.member.fitted_inputs.clear()
        for k in range(len(plan.array_keys)):  # small-loop(as above)
            if plan.args.forms[k] != FN_ARG_INPUT:
                continue
            var i = plan.array_inputs[k]
            if rec.grad_ids[i]:
                rec.member.fitted_labels |= 1 << len(rec.member.fitted_on)
            rec.member.fitted_on.append(rec.grad_input[i])
            rec.member.fitted_inputs.append(plan.array_keys[k].copy())
        rec.member.fitted_keys = plan.keys.copy()
        rec.member.fitted_values = plan.values.copy()
        rec.member.fitted_as = MEMBER_FIT_NAMED
        return True

    def _member_settings(self, plan: FnPlan, mut rec: FnRecord) raises:
        """Lane w1097: the state a construction made remembers the settings that were tensors which require a gradient
        (autograd/member_node.mojo A SETTING THAT IS A TENSOR), each by its name, and a fit of it does too (`keeps_fits`:
        a penalty given as a tensor moves what every fit answers). Beside another estimator's own dependence
        (`_member_values`) they are what no rule reads, and what the refusal names. Reached only by a recorded construction
        that has one."""
        var alone = len(rec.member.fitted_on) == 0
        for k in range(len(plan.args.value_at)):  # small-loop(the settings that are tensors: one to three)
            var i = plan.args.value_inputs[k]
            if rec.grad_ids[i] or not self.tape.requires_grad(rec.grad_input[i]):
                continue
            rec.member.fitted_on.append(rec.grad_input[i])
            rec.member.fitted_names.append(plan.member.new_keys[plan.args.value_at[k]].copy())
        if len(rec.member.fitted_names) == 0:
            return
        rec.member.keeps_fits = True
        rec.member.fitted_as = MEMBER_FIT_SETTINGS if alone else MEMBER_FIT_OTHER

    def _member_cell_refuse(self, plan: FnPlan, hs: List[Int], x: List[Tensor]) raises:
        """Refuse a method that changes its estimator and answers floats, in a recording scan cell or checkpointed segment,
        when its answer would need a gradient: asked before the call, so the estimator is as it was (lane w906a: it was
        refused after its fit). The same question `_function_node` asks of the record after every other call."""
        if not self.tape.is_recording():
            return
        for i in range(len(x)):  # small-loop(the node's inputs)
            if self.tape.requires_grad(x[i]):
                raise Error(fn_cell_refusal(plan.name))
        for k in range(len(plan.array_inputs)):  # small-loop(the call's array arguments: the state's is one)
            if plan.args.forms[k] != FN_ARG_STATE:  # (a state the plan holds is FN_ARG_STATE_HELD: no input names it)
                continue
            var slot = self._slot(hs[plan.array_inputs[k]])
            var ri = self.fnn.record_of(slot, self.generation[slot])
            if ri >= 0 and len(self.fnn.records[ri].member.fitted_on) > 0:
                raise Error(fn_cell_refusal(plan.name))

    def _member_give_back(mut self, plan: FnPlan, hs: List[Int], h: Int) raises:
        """The estimator that the call of tensor `h` took over (`_member_take`), given back to the tensor the caller holds:
        the answer was refused while its derivative was bound, so the caller has no other (lane w906a). It is fitted as
        the call left it, and depends on what that call was given. A saved state's call ran on a copy: that tensor
        still names its own. On the way to a refusal only."""
        var made = self._slot(h)
        var at = self.fnn.record_of(made, self.generation[made])
        for k in range(len(plan.array_inputs)):  # small-loop(the call's array arguments: the state's is one)
            if at < 0 or plan.args.forms[k] != FN_ARG_STATE:  # (a state the plan holds is FN_ARG_STATE_HELD)
                continue
            var slot = self._slot(hs[plan.array_inputs[k]])
            var ri = self.fnn.record_of(slot, self.generation[slot])
            if ri < 0:
                continue
            var part = self.fnn.records[ri].member.place(self.fnn.output_of(slot))
            var state = self.fnn.records[at].member.state
            if part >= 0:
                if not self.fnn.records[ri].member.answered[part].moved:
                    continue
                self.fnn.records[ri].member.answered[part].state = state
                self.fnn.records[ri].member.answered[part].moved = False
                for j in range(len(self.fnn.records[at].member.fitted_on)):  # small-loop(what that call was given)
                    var t = self.fnn.records[at].member.fitted_on[j]
                    var placed = len(self.fnn.records[ri].member.fitted_on)
                    if member_fitted_label(self.fnn.records[at].member.fitted_labels, j) and placed < 62:  # lane w1100
                        self.fnn.records[ri].member.fitted_labels |= 1 << placed
                    self.fnn.records[ri].member.fitted_on.append(t)
            elif self.fnn.records[ri].member.moved:
                self.fnn.records[ri].member.state = state
                self.fnn.records[ri].member.owned = not self.fnn.records[ri].member.borrowed  # (lane w1009)
                self.fnn.records[ri].member.moved = False
                self.fnn.records[ri].member.param_keys.clear()
                self.fnn.records[ri].member.param_values.clear()
                self.fnn.records[ri].member.fitted_on = self.fnn.records[at].member.fitted_on.copy()
                self.fnn.records[ri].member.fitted_labels = self.fnn.records[at].member.fitted_labels  # lane w1100
                self.fnn.records[ri].member.fitted_as = self.fnn.records[at].member.fitted_as
                self.fnn.records[ri].member.fitted_names = self.fnn.records[at].member.fitted_names.copy()  # audit w1097a
                self.fnn.records[ri].member.fitted_inputs = self.fnn.records[at].member.fitted_inputs.copy()
                self.fnn.records[ri].member.fitted_keys = self.fnn.records[at].member.fitted_keys.copy()
                self.fnn.records[ri].member.fitted_values = self.fnn.records[at].member.fitted_values.copy()
            else:
                continue
            self.fnn.records[at].member.state = 0
            self.fnn.records[at].member.owned = False

    def _member_graph(mut self, mut plan: FnPlan, hs: List[Int], x: List[Tensor], h0: Int) raises -> Int:
        """`_function_graph` of an estimator node's answer `h0`. The rule reads the state's construction parameters
        (whether a scaler divides, whether a PCA whitens): each is asked of the library once per state, and they are part
        of what the rule is bound with. A state fitted on tensors that require a gradient adds them as inputs of the
        node, with what they are ("@fit"): the rules of a closed fit serve them (glm/rules_closed_fits.mojo), and a
        backward that would need any other fit's derivative is refused by name, never answered as zero."""
        var ri = self.fnn.record_of(self._slot(h0), self.generation[self._slot(h0)])
        var n = len(self.fnn.records[ri].grad_input)
        if n == 0:
            return h0
        if not plan.rule_read:  # audit w1106j: the state was fitted on tensors that require a gradient, the call's own do not
            self._function_rule(plan)
        var owner = self.fnn.records[ri].member.source
        if owner < 0 or self.fnn.records[ri].member.part >= 0:
            owner = ri
        var through = n > len(hs) and plan.rule >= 0
        # lane w1100: the construction parameters a rule THROUGH this class's fit reads beside the method's own (the
        # penalty of a logistic regression, a generalized linear model's power): asked only of a call whose state was
        # fitted on a tensor that requires a gradient, so a call that is not pays the one Bool above, as before. Audit
        # w1100a: WHICH they are is found once per node per session (`MemberTarget.fit_keys`; before, the table was read
        # and cut at every such call), and a call through a fit appends the names it found then
        var fit_keys = 0
        if through:
            if not plan.member.fit_keys_read:
                plan.member.fit_keys = fn_rule_fit_keys(plan.name)  # (lane w1110: the class's family, through the rule door)
                plan.member.fit_keys_read = True
            fit_keys = len(plan.member.fit_keys)
            for k in range(fit_keys):  # small-loop(a fit rule's parameters: at most seven)
                plan.member.rule_keys.append(plan.member.fit_keys[k].copy())
        plan.member.rule_word = 0
        var marks = 0  # the names put after the rule's own for this call
        if plan.rule >= 0 and (through or len(plan.member.rule_keys) > 0):
            if not (through and self._member_theta_values(plan, x, ri)):  # (one Bool for a state no tensor made or fitted)
                plan.member.rule_values = member_rule_values(self.fnn.records[owner].member, plan.member.rule_keys,
                                                             fn_rule_door())
            if through:
                var fitted_as = self.fnn.records[ri].member.fitted_as
                var said = String("")  # audit w1097a: the settings that are tensors, for the words of a refusal
                for j in range(len(self.fnn.records[ri].member.fitted_names)):  # small-loop(none for most; one to three)
                    said += (", '" if j > 0 else "'") + self.fnn.records[ri].member.fitted_names[j] + "'"
                if fitted_as >= MEMBER_FIT_SETTINGS:  # (audit w1100a: and with a fit's data behind the settings, 16 + its kind)
                    marks = self._member_settings_named(plan, ri)
                plan.member.rule_keys.append(String("@fit"))
                plan.member.rule_values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(fitted_as), said^))
                marks += 1
                if fitted_as == MEMBER_FIT_NAMED:  # (the names of the fit's tensors, and its other values)
                    ref fitted = self.fnn.records[ri].member
                    for j in range(len(fitted.fitted_inputs)):  # small-loop(a fit's arrays)
                        plan.member.rule_keys.append(String(MEMBER_FIT_INPUT) + fitted.fitted_inputs[j])
                        plan.member.rule_values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(j), fitted.fitted_inputs[j].copy()))
                    for j in range(len(fitted.fitted_keys)):  # small-loop(a fit's other values)
                        plan.member.rule_keys.append(String(MEMBER_FIT_VALUE) + fitted.fitted_keys[j])
                        plan.member.rule_values.append(fitted.fitted_values[j].copy())
                    marks += len(fitted.fitted_inputs) + len(fitted.fitted_keys)
            plan.member.rule_word = member_rule_word(plan.member.rule_values)
        var edges = hs.copy()
        var edge_t = x.copy()
        var added = List[Int]()
        for j in range(len(hs), n):  # small-loop(the tensors the state was fitted on that require a gradient)
            var t = self.fnn.records[ri].grad_input[j]
            var edge = self._add(t, 0, False, 0)
            if self.fnn.records[ri].grad_ids[j]:  # (lane w1100: a classifier's labels are integer words, as its inputs say)
                self.int_words[self._slot(edge)] = True
            added.append(edge)
            edges.append(edge)
            edge_t.append(t)
        var h = h0
        swap(plan.keys, plan.member.rule_keys)
        swap(plan.values, plan.member.rule_values)
        try:
            var rule = plan.rule
            h = self._function_graph(plan, edges, edge_t, h0, rule, -1)
        finally:
            swap(plan.keys, plan.member.rule_keys)
            swap(plan.values, plan.member.rule_values)
            for _ in range(marks):  # small-loop("@fit", and the settings that are tensors: none for most)
                _ = plan.member.rule_keys.pop()
            for k in range(fit_keys):  # small-loop(as above; lane w1100)
                _ = plan.member.rule_keys.pop()
            self._drop_temps(added)
        if (plan.member.net & MEMBER_NET_NEEDS) != 0 and h != h0:
            # ("@state" is the first array argument, and an input: `_function_rule` refuses a layer of the plan's own)
            self._member_net_kept(hs[plan.array_inputs[0]], ri, h)
        return h

    def _member_theta_values(self, mut plan: FnPlan, x: List[Tensor], ri: Int) raises -> Bool:
        """Audit w1097a: whether call `ri`'s state is a kernel cloned with a theta that requires a gradient; then the values its
        rule is bound with hold no number of the kernel, whose numbers are theta's: none is asked of the library (before,
        each was, at every call, and a loop that moved theta and the rows bound its rule anew at every step). Where the rows
        require a gradient too, the last value is the kernel's construction with every free number as its place in theta
        (kernel_methods/kernel_text.mojo `member_theta_text`), the same text at every step. Reached only by a recorded call
        on a state that depends on tensors."""
        ref member = self.fnn.records[ri].member
        if member.fitted_as != MEMBER_FIT_SETTINGS or member.fitted_names[0] != MEMBER_FIT_THETA:
            return False
        var text = String("")
        for i in range(len(x)):  # small-loop(the node's inputs)
            if self.tape.requires_grad(x[i]):
                text = fn_rule_theta_text(member.state)  # (lane w1110: the kernels' family, through the rule door)
                break
        plan.member.rule_values.clear()
        for _ in range(len(plan.member.rule_keys)):  # small-loop(a rule's parameters: one to three)
            plan.member.rule_values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
        # (handed on as the text of the setting's own mark by `_member_settings_named`)
        plan.member.theta_text = text^
        return True

    def _member_settings_named(self, mut plan: FnPlan, ri: Int) raises -> Int:
        """Lane w1097: the settings call `ri`'s state was made with as tensors, put after the values its rule reads: each as
        "@set:<name>", its number the setting's place among the tensors that follow the node's inputs. THE NUMBERS OF SUCH
        A SETTING ARE NO PART OF WHAT A RULE IS BOUND WITH (they reach it as a tensor), so that a loop that moves a
        parameter binds its rule once: the value of that name is left out (a kernel's theta: `_member_theta_values`). How
        many were put. Reached only by a recorded call on such a state."""
        ref names = self.fnn.records[ri].member.fitted_names
        if names[0] == MEMBER_FIT_THETA:
            plan.member.rule_keys.append(String("@set:") + names[0])
            plan.member.rule_values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, plan.member.theta_text.copy()))
            return 1
        for k in range(len(plan.member.rule_keys)):  # small-loop(a rule's parameters: one to six)
            var moved = False
            for j in range(len(names)):  # small-loop(the settings that are tensors: one to three)
                moved = moved or names[j] == plan.member.rule_keys[k]
            if moved:
                plan.member.rule_values[k] = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        for j in range(len(names)):  # small-loop(as above)
            plan.member.rule_keys.append(String("@set:") + names[j])
            plan.member.rule_values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(j), names[j].copy()))
        return len(names)

    def _member_net_kept(mut self, state: Int, ri: Int, h: Int) raises:
        """Lane w914: the recorded gradient of a layer's forward (the custom operation just recorded, tensor `h`) reads the
        layer's state at its backward: the operation's record names the state's own record, so that the backward program's node
        is lent the state, and the graph remembers which call the state must still hold (`_function_refuse`). Once per
        recorded forward of a layer."""
        var last = len(self.cbw.records) - 1
        var found = self.fnn.attached.find(self._slot(state))
        if found and last >= 0 and len(self.cbw.records[last].saved) > 0:  # (a refusing rule keeps nothing)
            var a = found.value()
            self.cbw.records[last].state_record = a.record
            self.cbw.records[last].state_serial = a.serial
            self.cbw.records[last].state_output = a.output
        var kept = FnRefusal(self.tensors[self._slot(h)], self.fnn.records[ri].name)
        kept.state = self.fnn.records[ri].member.state
        kept.serial = self.fnn.records[ri].serial
        self.fnn.refusals.append(kept^)
    # lane w887 end

    def _function_tensor[wide: Bool = False](
        mut self, mut rec: FnRecord, k: Int, handle: Int = 0, answer: Optional[FunctionResultPtr] = None
    ) raises -> Int:
        """Output entry `k` of the call `rec` describes, as a tensor of this session: a float32, complex64 or int32
        field's words ARE the tensor where the field lives with the session: a host field of a host session, a device
        field of a device session (a leaf over the field's bytes: no copy). Every other width, a host field of a device
        session and an output of no element is a LAZY LEAF (autograd/tape.mojo): nothing is
        copied here, and its one cast or upload is made by the first session operation that reads it
        (`function_records` counts it). An output that is not an array of numbers, or is absent in this call, is
        refused in words. `handle`, `answer`: the call's own RESULT where the caller has found it (`_function_run`; 0: it
        is found here)."""
        if k < 0 or k >= len(rec.outs):
            raise Error("ValueError: Session.function: " + rec.name + " has no output " + String(k))
        var o = rec.outs[k]
        if o.result == 0:
            raise Error("ValueError: Session.function: " + rec.name + ": output '" + rec.out_names[k]
                        + "' does not exist in this call")
        var home = answer.value() if o.result == handle else result_at(o.result)
        ref f = home[].arrays[o.field]
        var dtype = fn_field_dtype(f)
        var form = fn_tensor_form(dtype)
        if form == FN_T_NONE:
            raise Error("TypeError: Session.function: " + rec.name + ": output '" + rec.out_names[k]
                        + "' is not an array of numbers (dtype code " + String(dtype)
                        + "): Session.function_report lists it")
        var shape = fn_tensor_shape(f)
        var resident = f.on_device()  # lane w880: the function answered on this session's device
        var source = dummy_ptr()  # the field's words, alive in the RESULT the record holds until the graph is reset
        if f.count() > 0:
            source = _field_words(f, resident)
        if (wide and rec.wide and (dtype == MEMBER_F64 or dtype == MEMBER_C128) and f.count() > 0
                and (Self.E.IS_DEVICE or not resident)):
            # lane w1456: A FLOAT64 CALL'S FLOAT64 ANSWER IS A FLOAT64 TENSOR OF THE SESSION: the field's own words are the
            # wide values where they lie (`_wide_field`'s statements, for a tensor the caller holds): on the session's own
            # column a tensor over them, no copy, no cast, no rounding; a host field of a device session by ONE upload of
            # its words as they are, counted in the record. Marked, so that no float32 operation reads its halves. (A
            # device field of a HOST session is read as every such output is: float32, below.) Lane w1463: `wide` is a
            # compile-time word, True in the instance a call takes that came through `_op_run_wide`: the instance of
            # every other call holds neither this test nor this branch (lane w1456: one Bool an answer).
            # Lane w1478 (lane w1471's note 1): A COMPLEX128 ANSWER OF A FLOAT64 CALL IS A FLOAT64 TENSOR TOO, its pairs
            # the last axis of 2 that `fn_tensor_shape` gives a complex field (as fft.fft(x, dtype='float64') answers with
            # pairs=True): before, it was rounded to float32 pairs although float64 digits were asked for. Its words
            # are four a number (two float64 parts)
            var words = (4 if dtype == MEMBER_C128 else 2) * f.count()
            var held = source
            rec.out_kinds[k] = FN_OUT_ALIAS
            comptime if Self.E.IS_DEVICE:
                if resident:
                    if Int(source) not in rec.adopted:
                        fn_adopt(self.ex, source, words)
                        rec.adopted.append(Int(source))
                else:
                    held = self.tape.reserve(self.ex, words)
                    self.ex.upload(held, source, words)
                    rec.uploads += 1
                    self.fnn.went_up += 1
                    rec.out_kinds[k] = FN_OUT_FIELD
            var wide_t = self.tape.variable_nd(self.ex, held, wide_shape(shape), False)
            var wide_h = self._add(wide_t, 0, False, 0)
            return self._mark_wide(wide_h)
        var t: Tensor
        if resident == Self.E.IS_DEVICE and (form == FN_T_FLOAT or form == FN_T_IDS) and f.count() > 0:
            rec.out_kinds[k] = FN_OUT_ALIAS
            comptime if Self.E.IS_DEVICE:
                # the executor's own readers find the words by address; named once however many tensors view the field
                if Int(source) not in rec.adopted:
                    fn_adopt(self.ex, source, shape.count())
                    rec.adopted.append(Int(source))
            t = self.tape.variable_nd(self.ex, source, shape, False)
        else:
            # float32 words from a float field (4 or 8 bytes an element, a complex field's parts its last axis), int32
            # words from an integer one: autograd/cast_ops.mojo's upload, the Session upload's own
            var integers = form == FN_T_IDS or form == FN_T_IDS_CAST
            var item = member_dtype_bytes(dtype)
            var kind = CAST_KIND_FLOAT
            if integers:
                # (lane w910a) a bfloat16 or float16 answer is its 16 bits, read as given: never sign-extended, never
                # taken for a float's value
                kind = (CAST_KIND_UNSIGNED if (dtype == MEMBER_BOOL or dtype == MEMBER_BF16 or dtype == MEMBER_F16)
                        else fn_cast_kind(dtype))
            else:
                item = 4 if form == FN_T_FLOAT else 8
            t = self.tape.lazy_leaf(self.ex, source, kind, item, integers, shape, resident)
            if rec.out_kinds[k] == FN_OUT_NONE:
                rec.out_kinds[k] = FN_OUT_FIELD
            if f.count() > 0:
                rec.lazy.append(t)
                rec.lazy_out.append(k)
        var h = self._add(t, 0, False, 0)
        self.int_words[self._slot(h)] = form == FN_T_IDS or form == FN_T_IDS_CAST
        return h

    def _wide_field(mut self, hs: List[Int], x: List[Tensor]) raises -> Int:
        """Lane w1026, OPS_WIDE's kind WIDE_FIELD (autograd/wide.mojo): the tensor a function node answered, as WIDE
        VALUES. Where the function answered float64, its field's own words are the wide values: on the session's own
        column a tensor over them (no copy, no rounding: a host field of a host session, a device field of a device
        session, named for the executor as `_function_tensor` names one), and a host field of a device session by ONE
        upload of its words as they are, counted in the node's record. Any other answer (float32, or a tensor no function
        made) is its float32 words widened, which is exact. Once per function node inside a wide chain. NO CAST IS
        WASTED: the tensor of a float64 answer is a lazy leaf (`_function_tensor`), whose cast is made by the first
        operation that reads its value, and this one reads its handle alone."""
        if len(hs) != 1:
            raise Error("ValueError: ops: a wide field takes the tensor a function node answered")
        var slot = self._slot(hs[0])
        if self.int_words[slot]:
            raise Error("ValueError: ops: the operands of this operation must be floating-point tensors")
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri >= 0:
            var o = self.fnn.records[ri].outs[self.fnn.output_of(slot)]
            if o.result != 0:
                ref f = result_at(o.result)[].arrays[o.field]
                # (a device field of a HOST session is not read here: its float32 tensor, fetched as every such output
                # is, is widened below)
                # (lane w1478, lane w1471's note 1: a complex128 field's pairs are float64 numbers too, four words a number)
                var field_dtype = fn_field_dtype(f)
                if ((field_dtype == MEMBER_F64 or field_dtype == MEMBER_C128) and f.count() > 0
                        and (Self.E.IS_DEVICE or not f.on_device())):
                    var shape = wide_shape(fn_tensor_shape(f))
                    var words = (4 if field_dtype == MEMBER_C128 else 2) * f.count()
                    var resident = f.on_device()
                    var source = _field_words(f, resident)
                    var held = source
                    comptime if Self.E.IS_DEVICE:
                        if resident:
                            if Int(source) not in self.fnn.records[ri].adopted:
                                fn_adopt(self.ex, source, words)
                                self.fnn.records[ri].adopted.append(Int(source))
                        else:
                            held = self.tape.reserve(self.ex, words)
                            self.ex.upload(held, source, words)
                            self.fnn.records[ri].uploads += 1
                            self.fnn.went_up += 1
                    var wide = self.tape.variable_nd(self.ex, held, shape, False)
                    var field_h = self._add(wide, 0, False, 0)
                    return self._mark_wide(field_h)  # lane w1456: every wide value is marked
        if self._is_wide(slot):
            # lane w1456: the answer of a float64 call is the wide value already (`_function_tensor`), here without a
            # field of its own record beside this handle: the same numbers, copied as they are (one launch; never
            # through the operation runner, which reaches this function: AGENTS.md part 6)
            return self._wide_copy(x[0], self.shapes[slot].copy())
        var kinds: List[Int] = [WIDE_WIDEN]
        var widened = wide_op(self.tape, self.ex, x, kinds)
        var widened_h = self._add(widened, 0, False, 0)
        return self._mark_wide(widened_h)

    def _float64_answer(mut self, h: Int) raises -> Int:
        """Lane w1463: the handle of tensor h, an answer of a function node, as its holders are to know it: tagged
        (`_tag`) where the call that answered it was a float64 call (`FnRecord.wide`) and the tensor itself holds
        float32 numbers or ids, so that a further output asked of it comes through `_op_run_wide` and is answered in
        float64 where its field is. A float64 answer is tagged already; an answer of any other call is h. Reached from
        the float64 instances of `_function_node` and `_function_output` alone."""
        var slot = self._slot(h)
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri >= 0 and self.fnn.records[ri].wide and not self._tagged(slot):
            return self._tag(h)
        return h

    def _function_output[nested: Bool = False, wide: Bool = False](
        mut self, hs: List[Int], ints: List[Int], fs: List[Float32], x: List[Tensor]
    ) raises -> Int:
        """OPS_FUNCTION_OUTPUT [k]: output number k (autograd/function_node.mojo `fn_outputs`: a visible output, or one
        part of one) of the call that made tensor hs[0] (no second run: the RESULT the session kept). With
        the words of `fn_refusal_words` it is the one node of a refusing backward program (autograd/function_rules.mojo):
        it raises, naming the function."""
        if len(ints) >= 1 and ints[0] < 0:
            raise Error(fn_refusal_text(fn_refusal_name(ints)))
        if len(hs) != 1 or len(ints) != 1 or len(fs) != 0:
            raise Error("ValueError: ops: a function output takes the function node's tensor and the output's number")
        var slot = self._slot(hs[0])
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri < 0:
            raise Error("ValueError: Session.function: tensor " + String(hs[0]) + " is not the output of a function "
                        + "node of the current graph")
        var entry = self.fnn.records[ri].entry_of(ints[0])
        var rec = FnRecord()
        swap(rec, self.fnn.records[ri])
        var h = 0
        var serial = rec.serial
        try:
            h = self._function_tensor[wide](rec, entry)
        finally:
            swap(rec, self.fnn.records[ri])
        var made = self._slot(h)
        self.fnn.attached[made] = FnAttach(self.generation[made], ri, serial, entry)
        if (self.tape.is_recording() and not self.int_words[made]
                and len(self.fnn.records[ri].grad_input) > 0):
            comptime if nested:
                self._retire(made)
                raise Error("ValueError: Session.function: an output of " + self.fnn.records[ri].name + " inside a "
                    + "scan cell, a checkpointed segment or a custom operation's program cannot carry a gradient")
            else:
                # a further output goes through the function's rule as the first does (a rule without this output is
                # refused by name). The node's edges are the function's inputs, never its first output, which may be
                # integers (find_peaks) and then requires no gradient
                var pi = self.fnn.records[ri].plan
                var edge_t = self.fnn.records[ri].grad_input.copy()
                var edges = List[Int](capacity=len(edge_t))
                for j in range(len(edge_t)):  # small-loop(the function's inputs)
                    var edge_h = self._add(edge_t[j], 0, False, 0)
                    self.int_words[self._slot(edge_h)] = self.fnn.records[ri].grad_ids[j]
                    if wide and j < len(self.fnn.records[ri].grad_wide) and self.fnn.records[ri].grad_wide[j]:
                        # lane w1463 (a defect of lane w1456's float64 width: an input's new handle here carried no
                        # mark, so a further output's rule was told that a float64 call's float64 inputs hold float32
                        # numbers, of twice the extent): the handle is marked as the input was when the call ran
                        # (`FnRecord.grad_wide`). The float32 instance holds nothing of it
                        edge_h = self._mark_wide(edge_h)
                    edges.append(edge_h)
                var plan = FnPlan()
                swap(plan, self.fnn.plans[pi])
                try:
                    if not plan.rule_read:  # audit w1106j: an estimator's node whose own answer carried no gradient
                        self._function_rule(plan)
                    var rule = plan.rule
                    h = self._function_graph[wide](plan, edges, edge_t, h, rule, ints[0])
                except error:
                    self._drop_temps([h])  # (lane w906: as `_function_node`)
                    raise error^
                finally:
                    swap(plan, self.fnn.plans[pi])
                    self._drop_temps(edges)
        if wide:  # (a compile-time word: the float32 instance returns h as it did)
            return self._float64_answer(h)
        return h

    def _function_graph[wide: Bool = False](
        mut self, mut plan: FnPlan, hs: List[Int], x: List[Tensor], h0: Int, rule: Int, output: Int
    ) raises -> Int:
        """A recording session's function output `h0`, made differentiable: when one of the node's float inputs
        requires a gradient (and the output holds float values), ONE custom operation (autograd/nn_cbw.mojo) over
        (the inputs, the output) whose forward answers the output and whose backward is the function's derivative
        rule (autograd/function_rules.mojo `fn_rule_programs`). Without one its backward program refuses, and the
        tensor is listed (`FnNodes.refusals`) so that a backward that needs it is refused before it touches a gradient
        (`_function_refuse`). `output`: the output's number (-1: the one the function node itself answers). Bound once
        per node, output and set of shapes (`plan.bound_*`); a graph without such an input, and an output of no
        element (it carries no gradient), record nothing more."""
        var slot0 = self._slot(h0)
        if self.int_words[slot0] or self.shapes[slot0].count() < 1:
            return h0
        var wanted = False
        for i in range(len(x)):  # small-loop(the node's inputs)
            if not self.int_words[self._slot(hs[i])] and self.tape.requires_grad(x[i]):
                wanted = True
        if not wanted:
            return h0
        if plan.n_numbers < 0:  # (once per node per session)
            var fields = plan.args.rule_numbers(plan.extent_kind == FN_EXTENT_PARTS)
            plan.n_numbers = len(fields)
            if len(fields) > 0:
                plan.numbers = fields_mint(fields^)
        if plan.n_numbers == 0:
            return self._function_graph_bound(plan, hs, x, h0, rule, output)
        # lane w1456: a float64 call's numbers (a t_span written in the call) are float64 tensors of the graph, the
        # numbers as they were written. Lane w1463: `wide` is this function's compile-time word (True for a call that
        # came through `_op_run_wide` alone): the float32 instance holds neither the test nor the float64 making
        var numbers_wide = wide and self._is_wide(slot0)
        # lane w885: the numbers the call was given for arrays (logpdf(x, 0.0, 2.0)) are inputs of the custom operation
        # too, each a tensor that takes no gradient, after the node's own (autograd/function_node.mojo `_plan_inputs`
        # numbers them so) and before the tensors an estimator's state was fitted on (`_member_graph`), which stay last
        # (glm/rules_closed_fits.mojo)
        var all_hs = List[Int](capacity=len(hs) + plan.n_numbers)
        var all_x = List[Tensor](capacity=len(hs) + plan.n_numbers)
        for i in range(plan.n_inputs):  # small-loop(the node's inputs)
            all_hs.append(hs[i])
            all_x.append(x[i])
        var made = List[Int](capacity=plan.n_numbers)
        try:
            if wide and numbers_wide:
                self._function_numbers[True](plan.numbers, plan.n_numbers, made)
            else:
                self._function_numbers[False](plan.numbers, plan.n_numbers, made)
            for k in range(len(made)):  # small-loop(the call's arrays of numbers: one to three)
                all_hs.append(made[k])
                all_x.append(self.tensors[self._slot(made[k])])
            for i in range(plan.n_inputs, len(hs)):  # small-loop(the tensors a state was fitted on: none for a function)
                all_hs.append(hs[i])
                all_x.append(x[i])
            return self._function_graph_bound(plan, all_hs, all_x, h0, rule, output)
        finally:
            self._drop_temps(made)  # (the graph holds the tensors; lane w906: each call left its handles to the session)

    def _function_numbers[wide: Bool = False](mut self, kept: Int, n: Int, mut made: List[Int]) raises:
        """The numbers of a call, the `n` fields of RESULT `kept` (`FnPlan.numbers`), as tensors of the recorded graph into
        `made`, each made as a function's answer is (`_function_tensor`: cast when the rule first reads it). The words are
        the plan's, alive as long as the session. `wide` (lane w1456's Bool of the session, a compile-time word since
        lane w1463): the call is float64, and its numbers are float64 tensors as they were written. Once per recorded
        call that has any."""
        var fields = FnRecord()
        fields.wide = wide
        for k in range(n):  # small-loop(the call's arrays of numbers: one to three)
            fields.outs.append(FnOut(kept, k))
            fields.out_names.append(String("numbers"))
            fields.out_kinds.append(FN_OUT_NONE)
            made.append(self._function_tensor[wide](fields, k))

    def _function_graph_bound(
        mut self, mut plan: FnPlan, hs: List[Int], x: List[Tensor], h0: Int, rule: Int, output: Int
    ) raises -> Int:
        """`_function_graph` over the operation's inputs: the node's, then the numbers of its call."""
        var slot0 = self._slot(h0)
        # which output this is and its dtype, as the node's record says
        var ri = self.fnn.record_of(slot0, self.generation[slot0])
        var which = output if output >= 0 else plan.primary
        # (`which` is the output's NUMBER, which is not its place in the record once an output before it came in parts)
        var out_dtype = MEMBER_F32
        if ri >= 0:
            out_dtype = self.fnn.records[ri].out_dtypes[self.fnn.output_of(slot0)]
        # the signature the operation is bound with: the output, its dtype and shape, each input's kind, whether it
        # requires a gradient, and its shape
        # (lane w887: and, for an estimator, the construction parameters its rule reads; 0 for a function)
        var sig = _function_signature(256 * which + out_dtype + plan.member.rule_word, self.shapes[slot0])
        for i in range(len(hs)):  # small-loop(the node's inputs: their shapes' words)
            var s: Int
            if self._plain(hs[i]):  # (`_slot`'s own test, once)
                s = (hs[i] & _SLOT_MASK) - 1
            else:
                # lane w1456: which of the inputs hold float64 numbers is part of the binding (a float64 tensor of n
                # numbers and a float32 one of 2 n have one shape). Lane w1463: folded in here, on the failing side of
                # the input's handle test, where a count was asked once a differentiable call. (The output's width is
                # not folded: a call is float64 where an input is, and its output's dtype and shape are in the
                # signature already)
                s = self._slot(hs[i])
                if self._is_wide(s):
                    sig = _function_signature(4 * sig + 2, ShapeN.matrix(1 + i, 2))
            var kind = (1 if self.int_words[s] else 0) + (2 if self.tape.requires_grad(x[i]) else 0)
            sig = _function_signature(4 * sig + kind, self.shapes[s])
        # lane w883: an extent of the call that no shape above holds and a solver's rule is built from (solve_ivp's
        # own step count when the states are asked at t_eval) is part of the binding. One range compare for every
        # other rule
        var extent = 0
        # (lane w1110: whether the rule is a solver's is one bit of the plan's word, answered with the rule; its extent, its
        # conditions and what an error of its forward means are the solvers' family's, asked through the rule door:
        # autograd/function_rules.mojo. The same tests at the same places; an indirect call where a direct one stood)
        var solver = rule >= 0 and (plan.rule_traits & RULE_T_SOLVER) != 0
        if solver and ri >= 0:
            extent = fn_rule_call_extent(rule, self.fnn.records[ri].out_names, self.fnn.records[ri].outs,
                                         self.fnn.records[ri].numbers, self.fnn.records[ri].notices)
        elif plan.extent_kind != FN_EXTENT_NONE:
            # (one integer compare per differentiable function node that is no solver, where lane w921 compared the rule's
            # number with the determinant's)
            extent = self._function_extent(plan, ri, hs)
        if extent > 0:
            var counted: List[Int] = [extent]
            sig = _function_signature(4 * sig + 1, ShapeN.of(counted))
        var bound = self._function_bound(plan, sig, rule, which, out_dtype, extent, hs, x, slot0)
        var args = List[Int](capacity=len(hs) + 1)
        var xs = List[Tensor](capacity=len(hs) + 1)
        for i in range(len(hs)):  # small-loop(the node's inputs)
            args.append(hs[i])
            xs.append(x[i])
        args.append(h0)
        xs.append(self.tensors[slot0])
        var wrapped = 0
        var why = String("")
        if plan.bound_ruled[bound] and solver:
            # lane w883: A SOLVER'S RULE HOLDS FOR A CALL THAT MEETS ITS CONDITIONS (optimize/rules_solvers.mojo:
            # a converged solve, which the call's own record says, and a system of the implicit function theorem that
            # can be solved, which the rule's forward program meets here). A call that does not meet them carries the
            # refusal with its reason in the rule's place: a backward that needs the derivative is refused in those
            # words before it writes a gradient, and a result used as a constant refuses nothing. Two compares for
            # every other rule
            if ri >= 0:
                why = fn_rule_unmet(rule, self.fnn.records[ri].out_names, self.fnn.records[ri].outs,
                                    self.fnn.records[ri].numbers, self.fnn.records[ri].notices)
            if why.byte_length() == 0:
                try:
                    wrapped = self._cbw_forward_bound(plan.bound_ops[bound], args, xs)
                except error:
                    why = fn_rule_failed(rule, String(error))
            if why.byte_length() > 0:
                bound = self._function_bound(plan, sig ^ _FN_REFUSED_SIGNATURE, -1, which, out_dtype, 0, hs, x, slot0)
        elif (plan.bound_ruled[bound] and ri >= 0 and len(self.fnn.records[ri].notices) > 0 and rule >= 0
                and (plan.rule_traits & RULE_T_WARNED) != 0):
            # lane w916a: a matrix equation whose own call warned that it moved the coefficients has no derivative there. The
            # call's decision, read from its record; one length test for every call that warned of nothing
            # (lane w1110: asked of the rule's family for a rule that says a warning may matter, RULE_T_WARNED; every
            # other rule's answer was "" and is not asked)
            why = fn_rule_unmet(rule, self.fnn.records[ri].out_names, self.fnn.records[ri].outs,
                                self.fnn.records[ri].numbers, self.fnn.records[ri].notices)
            if why.byte_length() > 0:
                bound = self._function_bound(plan, sig ^ _FN_REFUSED_SIGNATURE, -1, which, out_dtype, 0, hs, x, slot0)
        if wrapped == 0:
            wrapped = self._cbw_forward_bound(plan.bound_ops[bound], args, xs)
        var sw = self._slot(wrapped)
        if not plan.bound_ruled[bound]:
            var refusal = FnRefusal(self.tensors[sw], plan.name)
            if why.byte_length() == 0:  # (lane w906: what the rule itself said when it was bound, "" for most)
                why = plan.bound_guards[bound].text.copy()
            refusal.why = why^
            self.fnn.refusals.append(refusal^)
        elif plan.bound_guards[bound].program.n_nodes() > 0:
            # lane w882: the rule holds under a condition on the numbers; its one value is computed here, with the graph,
            # and read only by a backward that needs this derivative
            var refusal = FnRefusal(self.tensors[sw], plan.name)
            try:
                refusal.flag.append(self._function_guard(plan.bound_guards[bound], args))
            except error:
                # (lane w1106e; lane w906 raised it here, and the call itself, whose answer stands, was lost: a singular
                # system of the derivative is met by a function's guard alone) the condition could not be computed at these
                # numbers: a backward that needs the derivative is refused with the reason
                refusal.why = String("its derivative cannot be computed at these numbers: ") + String(error)
            refusal.text = plan.bound_guards[bound].text.copy()
            self.fnn.refusals.append(refusal^)
        # the field beside the function's output stays beside the tensor that carries its gradient
        var found = self.fnn.attached.find(slot0)
        if found:
            var a = found.value()
            self.fnn.attached[sw] = FnAttach(self.generation[sw], a.record, a.serial, a.output)
        self._retire(slot0)
        return wrapped

    def _function_widths(self, hs: List[Int], slot0: Int, mut in_shapes: List[ShapeN], mut in_wide: List[Bool]) raises -> Bool:
        """Lane w1456: what a rule is told of a FLOAT64 call (autograd/rule_door.mojo `RuleAsk.in_wide`, `out_wide`): into
        `in_wide`, by input, whether its tensor holds float64 numbers, and each such input's entry of `in_shapes` made
        its ARRAY's shape (a float64 tensor's last axis is twice its array's). True: the output (slot `slot0`) holds
        float64 numbers. `in_wide` is left empty where nothing is float64 (then the answer is False). Once per
        binding, in a session that holds a float64 tensor."""
        var marks = List[Bool](capacity=len(hs))
        var some = False
        for i in range(len(hs)):  # small-loop(the node's inputs)
            var held = self._is_wide(self._slot(hs[i]))
            marks.append(held)
            if held:
                some = True
                in_shapes[i] = wide_numbers(in_shapes[i])
        var out_wide = self._is_wide(slot0)
        if some or out_wide:
            in_wide = marks^
        return out_wide

    def _function_bound_wide(
        mut self, mut plan: FnPlan, sig: Int, rule: Int, which: Int, out_dtype: Int, extent: Int,
        in_shapes: List[ShapeN], in_ids: List[Bool], needs: List[Bool], in_wide: List[Bool], out_wide: Bool, slot0: Int
    ) raises -> Int:
        """Lane w1456: `_function_bound`'s binding for a FLOAT64 call (`_function_widths` said so; `in_shapes` are the
        arrays' already). The rule is asked only where it says it serves one (autograd/rule_door.mojo RULE_T_WIDE), for
        an answer that is itself float64 and arguments that are all plain arrays; every other such call is bound with
        the refusal, in words that say the call is float64 (autograd/function_rules.mojo FLOAT64_RULE_WORDS), so a
        backward that needs the derivative is refused before it writes a gradient and a result used as a constant
        refuses nothing. Once per node, output and set of shapes and widths."""
        var forward = OpsProgram()
        var backward = OpsProgram()
        var saved = List[Int]()
        var guard = FnGuard()
        var out_shape = self.shapes[slot0]
        if out_wide:
            out_shape = wide_numbers(out_shape)
        var asked = rule
        # lane w1463 (lane w1465's hookup, its for_the_fable_lane.txt 1 and 2): a tensor given for a VALUE ({"@value": i}: a
        # diffusivity, a speed) no longer ends a float64 rule that reads such tensors (RULE_T_VALUES): it is one more
        # array of the rule's, by the value's name, as `_function_bound` hands it to a float32 rule. Such a tensor holds
        # float32 numbers (`_function_lend` refuses a float64 one for a value): the kit widens it where it computes and
        # rounds its gradient once
        var by_value = rule >= 0 and (plan.rule_traits & RULE_T_VALUES) != 0
        if (rule < 0 or not out_wide or (plan.rule_traits & RULE_T_WIDE) == 0 or plan.extent_kind == FN_EXTENT_PARTS
                or (len(plan.args.value_at) > 0 and not by_value)):
            asked = -1
        var array_keys = plan.array_keys.copy()
        var array_inputs = plan.array_inputs.copy()
        if by_value:
            for j in range(len(plan.args.value_at)):  # small-loop(the node's settings that are tensors)
                if plan.member.kind != MEMBER_NONE:
                    array_keys.append(plan.member.rule_keys[plan.args.value_at[j]].copy())
                else:
                    array_keys.append(plan.keys[plan.args.value_at[j]].copy())
                array_inputs.append(plan.args.value_inputs[j])
        var ruled = fn_rule_programs_of(asked, plan.name, plan.arguments, plan.keys, plan.values, array_keys,
                                        array_inputs, in_shapes, in_ids, needs, which, out_dtype, out_shape, extent,
                                        in_wide, out_wide, forward, backward, saved, guard)
        if not ruled and asked < 0 and rule >= 0 and guard.text.byte_length() == 0:
            # (audit w1465a: a rule that was ASKED and has none for these arguments leaves the text empty, and its
            # family's own words are said. Of a rule that was not asked: it computes in float32, or it is float64 and
            # what stopped it is a setting given as a tensor)
            var by_setting = out_wide and (plan.rule_traits & RULE_T_WIDE) != 0 and plan.extent_kind != FN_EXTENT_PARTS
            guard.text = String(FLOAT64_VALUE_WORDS) if by_setting else String(FLOAT64_RULE_WORDS)
        var op = cbw_bind(forward^, backward^, saved, 1)
        if ruled and guard.failed.byte_length() > 0:  # (as `_function_bound`)
            op.failed = String("ValueError: backward: the function '") + plan.name + "': " + guard.failed
        var oi = self.cbw.add(op^)
        plan.bound_sigs.append(sig)
        plan.bound_ops.append(oi)
        plan.bound_ruled.append(ruled)
        plan.bound_guards.append(guard^)
        return len(plan.bound_sigs) - 1

    def _function_extent(self, plan: FnPlan, ri: Int, hs: List[Int]) raises -> Int:
        """What the binding of a node's gradient depends on beside its shapes (`FnPlan.extent_kind`; lane w1026: the
        determinant's test, moved here whole, and two more), `ri` the call's record (-1 none):
          FN_EXTENT_DET    lane w921: which form of the cofactors holds at the determinants this call answered (host words
                           it holds)
          FN_EXTENT_KEPT   1 where this call kept the function's kept output, which the rule reads
                           (autograd/function_rule_kit.mojo `RuleCall.kept`); 0 for a median, which keeps none
          FN_EXTENT_PAIRS  which inputs hold COMPLEX numbers as pairs, one bit an input: a tensor an earlier function
                           answered as complex (the dtype of the field beside it), or one this node's argument marks
                           "@complex". A shape cannot say it, and the rule's programs differ by it
        Once per differentiable call of such a node, and of no other."""
        if plan.extent_kind == FN_EXTENT_DET:
            # (lane w1110: the determinant's own family reads its record, through the rule door)
            if ri < 0:
                return 1
            return fn_rule_call_extent(plan.rule, self.fnn.records[ri].out_names, self.fnn.records[ri].outs,
                                       self.fnn.records[ri].numbers, self.fnn.records[ri].notices)
        if plan.extent_kind == FN_EXTENT_KEPT:
            return 1 if ri >= 0 and self.fnn.records[ri].has_output(FN_KEPT_NUMBER) else 0
        if plan.extent_kind == FN_EXTENT_PARTS:  # lane w1106e: the sparse arguments' shapes, folded; 0 for a call without one
            if ri < 0 or len(self.fnn.records[ri].part_shapes) == 0:
                return 0
            var fold = 1
            for j in range(len(self.fnn.records[ri].part_shapes)):  # small-loop(two numbers a sparse argument)
                var one: List[Int] = [self.fnn.records[ri].part_shapes[j] + 1]  # (0: not told)
                fold = _function_signature(fold, ShapeN.of(one))
            return (fold & 0x3FFFFFFFFFFFFFFF) | 1
        var extent = 0
        for i in range(min(len(hs), 62)):  # small-loop(the node's inputs)
            if self._function_holds_pairs(plan, hs[i], i):
                extent |= 1 << i
        return extent

    def _function_shapes(self, plan: FnPlan, hs: List[Int], mut rec: FnRecord) raises:
        """Lane w1106e: the rows and columns of each sparse argument of a recorded call whose rule reads them, into the record:
        the numbers the arguments hold, or the two of the shape an earlier function answered, read where that call keeps them
        (host words); -1, -1 for a shape given any other way, which has no rule. Once per differentiable call of such a node."""
        for k in range(len(plan.args.forms)):  # small-loop(the node's array arguments)
            if plan.args.forms[k] != FN_ARG_SPARSE:
                continue
            var at = plan.args.parts[k]
            var rows = plan.args.sparse[at].rows
            var cols = plan.args.sparse[at].cols
            if plan.args.sparse[at].shape_input >= 0:
                rows = -1
                cols = -1
                var slot = self._slot(hs[plan.args.sparse[at].shape_input])
                var ri = self.fnn.record_of(slot, self.generation[slot])
                if ri >= 0:
                    var o = self.fnn.records[ri].outs[self.fnn.output_of(slot)]
                    ref f = result_at(o.result)[].arrays[o.field]
                    if f.dtype == MEMBER_I64 and f.count() == 2 and not f.on_device():
                        var words = fn_lent[DType.int64](Int(f.data.unsafe_ptr()), 2)
                        rows = Int(words[0])
                        cols = Int(words[1])
            rec.part_shapes.append(rows)
            rec.part_shapes.append(cols)

    def _function_parts(self, plan: FnPlan, slot0: Int, mut keys: List[String], mut values: List[SchemaValue],
                        mut array_keys: List[String], mut array_inputs: List[Int]) raises:
        """Lane w1106e: a node's arguments as a rule that reads sparse ones by their parts is given them: each part an array of
        its own ("A.data", "A.indices", "A.indptr"), and one more named value, SPARSE_NUMBERS, the layout, the rows and the
        columns of each. `slot0`: the function's output. Once per binding."""
        var ri = self.fnn.record_of(slot0, self.generation[slot0])
        var numbers = List[Float64]()
        for k in range(len(plan.array_keys)):  # small-loop(the node's array arguments)
            if plan.args.forms[k] != FN_ARG_SPARSE:
                array_keys.append(plan.array_keys[k].copy())
                array_inputs.append(plan.array_inputs[k])
                continue
            var at = plan.args.parts[k]
            for p in range(3):  # small-loop(the matrix's three parts)
                array_keys.append(plan.args.sparse[at].lent_as[p].copy())
                array_inputs.append(plan.args.sparse[at].rule_inputs[p])
            var place = 2 * (len(numbers) // 3)
            var told = ri >= 0 and place + 1 < len(self.fnn.records[ri].part_shapes)
            numbers.append(Float64(plan.args.sparse[at].layout))
            numbers.append(Float64(self.fnn.records[ri].part_shapes[place]) if told else -1.0)
            numbers.append(Float64(self.fnn.records[ri].part_shapes[place + 1]) if told else -1.0)
        if len(numbers) > 0:
            keys.append(String(SPARSE_NUMBERS))
            values.append(SchemaValue(numbers^))

    def _function_holds_pairs(self, plan: FnPlan, h: Int, i: Int) raises -> Bool:
        """Lane w1026: whether input `i` of a node, the tensor of handle `h`, holds complex numbers as float pairs (a last
        axis of 2): the field an earlier function kept beside it is complex, or the argument that names it is marked
        "@complex" (autograd/function_args.mojo FN_ARG_PAIRS). Asked of a node whose rule serves complex arrays alone."""
        var slot = self._slot(h)
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri >= 0:
            var dtype = self.fnn.records[ri].out_dtypes[self.fnn.output_of(slot)]
            if dtype == MEMBER_C64 or dtype == MEMBER_C128:
                return True
        for k in range(len(plan.array_inputs)):  # small-loop(the node's array arguments)
            if plan.array_inputs[k] == i and plan.args.forms[k] == FN_ARG_PAIRS:
                return True
        return False

    def _function_bound(
        mut self, mut plan: FnPlan, sig: Int, rule: Int, which: Int, out_dtype: Int, extent: Int, hs: List[Int],
        x: List[Tensor], slot0: Int
    ) raises -> Int:
        """Where in `plan.bound_*` the custom operation of signature `sig` is (`_function_graph`), bound at its first
        use: the function's derivative rule `rule` for these arguments and shapes, or the refusal (rule -1, or a rule
        that has none for them). One scan of the node's few bindings per differentiable call (lane w883: the binding
        `_function_graph` held inline, the same statements, so that a solver's call that does not meet its rule's
        conditions can take the refusal's)."""
        var bound = -1
        for j in range(len(plan.bound_sigs)):  # small-loop(the shapes this node was bound with: one or two)
            if plan.bound_sigs[j] == sig:
                bound = j
        if bound >= 0:
            return bound
        var in_shapes = List[ShapeN](capacity=len(hs))
        var in_ids = List[Bool](capacity=len(hs))
        var needs = List[Bool](capacity=len(hs))
        for i in range(len(hs)):  # small-loop(the node's inputs)
            var s = self._slot(hs[i])
            in_shapes.append(self.shapes[s])
            in_ids.append(self.int_words[s])
            needs.append(self.tape.requires_grad(x[i]))
        if self.wide_live > 0:
            # lane w1456: A FLOAT64 CALL (an input or the output is a float64 tensor) has its own binding
            # (`_function_bound_wide`): the rule is asked only where it serves one, and is told the widths. One Int compare
            # a binding for every session without a float64 tensor, whose statements below are what they were
            var in_wide = List[Bool]()
            var out_wide = self._function_widths(hs, slot0, in_shapes, in_wide)
            if out_wide or len(in_wide) > 0:
                return self._function_bound_wide(plan, sig, rule, which, out_dtype, extent, in_shapes, in_ids, needs,
                                                 in_wide, out_wide, slot0)
        var forward = OpsProgram()
        var backward = OpsProgram()
        var saved = List[Int]()
        var guard = FnGuard()
        var ruled: Bool
        var by_value = rule >= 0 and (plan.rule_traits & RULE_T_VALUES) != 0  # (lane w1110: the plan's word)
        if (plan.extent_kind == FN_EXTENT_PARTS  # lane w1106e: a sparse argument by its parts
                or (len(plan.args.value_at) > 0 and by_value)):
            var keys = plan.keys.copy()
            var values = plan.values.copy()
            var array_keys = List[String]()
            var array_inputs = List[Int]()
            self._function_parts(plan, slot0, keys, values, array_keys, array_inputs)
            if by_value:  # lane w1106g: a tensor given for a VALUE is one more array of the rule's, by the value's name
                for j in range(len(plan.args.value_at)):  # small-loop(the node's settings that are tensors)
                    # (lane w1249: of a method the plan's own names stand in `rule_keys` here: `_member_graph` changed the two)
                    if plan.member.kind != MEMBER_NONE:
                        array_keys.append(plan.member.rule_keys[plan.args.value_at[j]].copy())
                    else:
                        array_keys.append(plan.keys[plan.args.value_at[j]].copy())
                    array_inputs.append(plan.args.value_inputs[j])
            ruled = fn_rule_programs(rule, plan.name, plan.arguments, keys, values, array_keys, array_inputs, in_shapes,
                                     in_ids, needs, which, out_dtype, self.shapes[slot0], extent, forward, backward, saved,
                                     guard)
        else:
            ruled = fn_rule_programs(rule, plan.name, plan.arguments, plan.keys, plan.values, plan.array_keys,
                                     plan.array_inputs, in_shapes, in_ids, needs, which, out_dtype, self.shapes[slot0],
                                     extent, forward, backward, saved, guard)
        var op = cbw_bind(forward^, backward^, saved, 1)
        if ruled and guard.failed.byte_length() > 0:  # (audit w1100b; one length test, once per binding)
            op.failed = String("ValueError: backward: the function '") + plan.name + "': " + guard.failed
        if ruled and (plan.rule_traits & RULE_T_ONCE) != 0:
            # lane w1439 (audit w1430, T8): a rule that holds on a surface or at a choice alone carries its function's
            # name, for the walk that would differentiate the rule itself. One masked test, once per binding
            op.once = plan.name.copy()
        var oi = self.cbw.add(op^)
        plan.bound_sigs.append(sig)
        plan.bound_ops.append(oi)
        plan.bound_ruled.append(ruled)
        plan.bound_guards.append(guard^)
        return len(plan.bound_sigs) - 1

    def _function_guard(mut self, guard: FnGuard, args: List[Int]) raises -> Tensor:
        """The one value of a rule's guard (autograd/function_rule_kit.mojo, THE GUARD) over `args`, the node's inputs
        and the function's output, unrecorded: a tensor of the recorded graph's tape, alive until its reset. Called
        while the session records, once per recorded node whose rule has a guard."""
        var values = args.copy()
        var temps = List[Int]()
        var operands = List[Int]()
        var flag = Tensor(0, 0, 0)
        self.tape.no_grad()
        try:
            for k in range(guard.program.n_nodes()):  # driver-loop: over the guard program's nodes
                operands.clear()
                for j in range(guard.program.a_at[k], guard.program.a_at[k + 1]):  # small-loop(a node's input refs)
                    operands.append(values[guard.program.args[j]])
                var h = self._program_op[nested=True](k, guard.program.code[k], operands, guard.ints[k], guard.fs[k])
                temps.append(h)
                values.append(h)
            flag = self.tensor(values[guard.program.outs[0]])
        finally:
            self.tape.record()
            self._drop_temps(temps)
        return flag

    def _function_refuse(mut self, root: Tensor) raises:
        """A backward from `root` over a graph that holds a function's output with no derivative rule: refused, naming
        the function, when the backward would need that derivative, BEFORE any gradient is written (one walk of the
        graph from the root, `Tape.reaches`, once per backward and only for such a graph). A function whose result the
        root does not depend on, or that was given detached tensors, refuses nothing. A rule with a guard (lane w882)
        refuses when the guard's value is not 0: one value read back per such node the root depends on."""
        self._function_refuse_on(root, List[Bool]())

    def _function_refuse_on(mut self, root: Tensor, on_the_way: List[Bool]) raises:
        """`_function_refuse`, told which values a narrowed recorded backward differentiates (`on_the_way`: autograd/
        asked_gradients.mojo `asked_flags`; empty: every value that requires a gradient). Lane w1439 (its task K3): a
        function's missing rule is NEEDED only where the backward goes on INTO one of the function's inputs. A product
        asked AT the function's own answer (Session.vjp(l, [w]), w that answer) ends there: every input of the node is
        off the way (a narrowed first-order backward has taken their flags; a recorded one names them in
        `on_the_way`), and nothing is refused. A node without inputs is refused as before. One walk of a node's
        inputs a reached refusal, host words."""
        var asked = List[Tensor]()
        var names = List[Int]()
        for j in range(len(self.fnn.refusals)):  # small-loop(the graph's functions without a rule)
            var t = self.fnn.refusals[j].tensor
            if t._owner == root._owner and t._generation == root._generation:
                asked.append(t)
                names.append(j)
        if len(asked) == 0:
            return
        var roots: List[Tensor] = [root]
        var reached = self.tape.reaches(roots, asked)
        for j in range(len(asked)):  # small-loop(as above)
            if not reached[j]:
                continue
            var at = asked[j]._index
            var node = self.tape._nodes[at]
            # (a layer's refusal, `state` not 0, guards a rule whose gradients go into the layer's own state, which is no
            # input of the node: it is asked as before)
            if node.count > 0 and self.fnn.refusals[names[j]].state == 0:
                var needed = False
                for e in range(node.count):  # driver-loop: over node inputs
                    var parent = self.tape._parents[node.start + e]
                    if self.tape._nodes[parent].requires_grad and (len(on_the_way) == 0 or on_the_way[parent]):
                        needed = True
                if not needed:
                    continue
            var which = names[j]
            if self.fnn.refusals[which].state != 0:  # lane w914: the layer must still hold this call's values
                var last = self.fnn.replaced.find(self.fnn.refusals[which].state)
                if last and last.value() > self.fnn.refusals[which].serial:
                    raise Error(fn_guard_text(self.fnn.refusals[which].name, fn_rule_net_moved()))
                continue
            if len(self.fnn.refusals[which].flag) == 0:
                if self.fnn.refusals[which].why.byte_length() > 0:
                    # lane w883: the rule's condition this call did not meet, decided when the node ran
                    raise Error(fn_guard_text(self.fnn.refusals[which].name, self.fnn.refusals[which].why))
                var name = self.fnn.refusals[which].name.copy()
                # (lane w1110: what each family adds, joined by the units that hold them: autograd/rule_door.mojo
                # RULE_OP_WORDS; the six families' functions that were called here are in their rows)
                raise Error(fn_refusal_text(name) + fn_rule_words(name))
            var flag: Tensor = self.fnn.refusals[which].flag[0]  # a copy first: _add takes self mutably
            var h = self._add(flag, 0, False, 0)
            var value = self.scalar(h)
            self._retire(self._slot(h))
            if value != Float32(0):
                raise Error(fn_guard_text(self.fnn.refusals[which].name, self.fnn.refusals[which].text))

    def _function_leaf_state(self, t: Tensor) -> Int:
        """`Tape.leaf_state` of `t` on the tape of this session that holds it: the graph's, or the scratch tape of a
        program's last run, a custom rule's or a checkpoint's."""
        var state = self.tape.leaf_state(t)
        if state == LEAF_GONE:
            state = self.prog_tape.leaf_state(t)
        if state == LEAF_GONE:
            state = self.cbw_tape.leaf_state(t)
        if state == LEAF_GONE:
            state = self.ckpt_tape.leaf_state(t)
        return state

    def function_records(mut self) -> List[Int]:
        """Session.function_report's records, in the order the functions were called: the nodes whose graph this
        session still holds. A lazy leaf an operation has read since the last report is counted here (its one cast or
        upload happened then: autograd/tape.mojo `leaf_state`). Once per report."""
        var order = self.fnn.in_order()
        var shown = List[Int](capacity=max(len(order), 1))
        for i in range(len(order)):  # small-loop(the graph's function nodes, once per report)
            var j = order[i]
            if self._function_leaf_state(self.fnn.records[j].made) == LEAF_GONE:
                continue
            shown.append(j)
            var q = 0
            while q < len(self.fnn.records[j].lazy):  # small-loop(one node's outputs not read yet)
                if self._function_leaf_state(self.fnn.records[j].lazy[q]) != LEAF_MADE:
                    q += 1
                    continue
                var k = self.fnn.records[j].lazy_out[q]
                var form = fn_tensor_form(self.fnn.records[j].out_dtypes[k])
                if form == FN_T_FLOAT or form == FN_T_IDS:
                    self.fnn.records[j].out_kinds[k] = FN_OUT_UPLOAD
                else:
                    self.fnn.records[j].out_kinds[k] = FN_OUT_CAST
                    self.fnn.records[j].copies += 1
                comptime if Self.E.IS_DEVICE:
                    if not self.fnn.records[j].resident[k]:  # (a device answer's cast crosses nothing: lane w880)
                        self.fnn.records[j].uploads += 1
                _ = self.fnn.records[j].lazy.pop(q)
                _ = self.fnn.records[j].lazy_out.pop(q)
        return shown^

    def function_copies(self, home: Bool) -> Int:
        """Lane w1284: the arrays that the function nodes of this session, a derivative rule's own among them, brought home (`home`) or
        sent to the device since the session was made: none on the host's column, where nothing is copied. Once per report that asks.

        Audit w1302, WHAT IS IN IT, by where it is counted. Home: an array lent to a node that came home (`_function_lend`, both
        places), what a node's entry or an estimator brought home or sent up itself through the hand-off helpers (the process's
        crossings, read around the call: both directions are in this one number), and the blocks a chain inside an estimator
        handed on in host memory (`_function_run`, an estimator's node). Up: a wide value's host field (`_wide_field`), those same
        blocks, and every lazy answer over host elements that an operation read, on whichever of the four tapes held it
        (`Tape.leaf_uploads`; the tapes change places and none is dropped, so the sum holds every one; `ckpt_gtape` holds rows
        of gradients alone and no answer). A node whose call raised added nothing.
        WHAT IS NOT, stated in the doc of `function_report` (src/core/schema/nn_session.json): what the caller gives a session
        operation or reads back (`function_value` of a device field is one download; `Tape.values` of a lazy answer that no
        operation has read is its upload and its download: a caller's read, counted nowhere), and what an operation of the session
        moves itself. AND WHAT NO COUNTER SEES: an entry that copies a lent array home by a call of its own, past the hand-off
        helpers (core/device_lent.mojo `lent_home` notes each one): such an entry's answer still shows, because the host answer
        it makes is uploaded when an operation reads it (the tests read the answer for that reason)."""
        comptime if not Self.E.IS_DEVICE:
            return 0
        else:
            if home:
                return self.fnn.came_home
            return (self.fnn.went_up + self.tape.leaf_uploads + self.prog_tape.leaf_uploads + self.cbw_tape.leaf_uploads
                    + self.ckpt_tape.leaf_uploads)

    def function_outputs(
        mut self, first: Int, name: String, mut names: List[String], mut leading: Int, mut classes: List[String],
        mut now: Int
    ) raises -> List[Int]:
        """The answer of a call of function `name` in a session: the tensors of the call that made `first`, one per
        visible output that is an array of numbers in this call (of any length, 0 included), `names` beside them (a part
        of an output "lap.data"). The first `leading` are the ones the reference's answer unpacks into: every one, in the
        function's order, or the outputs its signature lists (a test's statistic and pvalue), the others after them by
        name only; when only one of several listed exists it is the whole answer (svd(compute_uv=False)). What the
        reference leaves out is left out. `first` in its place, the others one OPS_FUNCTION_OUTPUT each, logged like every
        operation, so a capture holds the ones a program's outputs use. Lane w897: `classes` beside the tensors, the class of
        one that is an estimator ("" for every other), and `now`, for a method that changed its estimator, 1 + the place of
        the tensor that is it from here on (0: none; it is not one of the `leading`)."""
        var outs = List[Int]()
        names.clear()
        classes.clear()
        leading = 1
        now = 0
        var slot = self._slot(first)
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri < 0:
            outs.append(first)
            names.append(String("result"))
            classes.append(String(""))
            return outs^
        var primary = self.fnn.output_of(slot)
        # an estimator's state is no part of the answer beside another output (fit_transform's array): it comes last, by
        # its name, for the caller's object to hold from there on (autograd/member_node.mojo); -1 for a function
        var state = self.fnn.records[ri].member.entry
        var listed = self.fnn.leading(name)
        var dropped = self.fnn.dropped(name)
        var order = List[Int]()  # the answer's entries of the record: the listed outputs, then the others
        var others = List[Int]()
        for k in range(len(self.fnn.records[ri].outs)):  # small-loop(the function's visible outputs)
            var o = self.fnn.records[ri].outs[k]
            if o.result == 0 or fn_tensor_form(self.fnn.records[ri].out_dtypes[k]) == FN_T_NONE:
                continue
            if len(dropped) > 0 and fn_output_listed(dropped, self.fnn.records[ri].out_names[k]):
                continue
            if k == state:
                others.append(k)
            elif len(listed) == 0 or fn_output_listed(listed, self.fnn.records[ri].out_names[k]):
                order.append(k)
            else:
                others.append(k)
        if len(listed) > 1 and len(order) == 1:
            others.clear()
        leading = len(order) if len(order) > 0 else len(others)
        order.extend(others^)
        var dot = name.rfind(".")
        var changed = state >= 0 and dot > 0  # (a class's own path makes the estimator: its answer)
        if changed and leading == len(order):  # (the estimator alone, or the last of a call that answers no array)
            leading -= 1
        var one = List[Int]()
        var which = List[Int]()
        var no_fs = List[Float32]()
        for j in range(len(order)):  # small-loop(the answer's tensors)
            names.append(self.fnn.records[ri].out_names[order[j]].copy())
            var part = self.fnn.records[ri].member.place(order[j])
            if part == -1:
                classes.append(String(name[byte=:dot]) if changed else name.copy())
                now = 1 + j if changed else 0
            elif part >= 0:
                classes.append(verify_c_state_class(self.fnn.records[ri].member.answered[part].state))
            else:
                classes.append(String(""))
            if order[j] == primary:
                outs.append(first)
                continue
            one.clear()
            one.append(first)
            which.clear()
            which.append(self.fnn.records[ri].numbers[order[j]])
            try:
                outs.append(self.op(OPS_FUNCTION_OUTPUT, one, which, no_fs))
            except error:
                # (lane w906: an output of more axes than a tensor has: the caller is given none of the call's tensors)
                self._drop_temps(outs)
                self._drop_temps(one)
                raise error^
        return outs^

    def function_notices(self, first: Int, mut texts: List[String], mut categories: List[Int]) raises:
        """The warnings of the call that made tensor `first` (the function's own notices, the host-ran notice of
        core/host_ran.mojo among them), for Session.function's answer: a function's warning is never dropped."""
        var slot = self._slot(first)
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri < 0:
            # lane w998: the handle a node answered for the tensor it wrote in place (`FnNodes.returned_*`)
            var back = self.fnn.returned_record
            if (self.fnn.returned_slot != slot or self.fnn.returned_generation != self.generation[slot] or back < 0
                    or back >= len(self.fnn.records) or self.fnn.records[back].dead
                    or self.fnn.records[back].serial != self.fnn.returned_serial):
                return
            ri = back
        for k in range(len(self.fnn.records[ri].notices)):  # small-loop(one call's warnings: none or one)
            texts.append(self.fnn.records[ri].notices[k].copy())
            categories.append(self.fnn.records[ri].notice_categories[k])

    def function_value(mut self, h: Int, mut found: Bool) raises -> ResultArray:
        """A copy of the field kept beside tensor `h` (a function node's output in the function's own width: float64,
        int64, complex128, ...), named "array"; `found` False for a tensor no function node made (the caller reads
        its float32 words instead). One copy of the field's bytes (a device field's one download), once per read."""
        var slot = self._slot(h)
        var ri = self.fnn.record_of(slot, self.generation[slot])
        if ri < 0:
            found = False
            return ResultArray(String("array"), MEMBER_F32, 0, 1, 0, List[UInt8]())
        var part = self.fnn.records[ri].member.place(self.fnn.output_of(slot))
        if part >= -1:  # lane w887: an estimator's state, saved
            var family = self.fnn.records[ri].member.family
            var state = self.fnn.records[ri].member.state
            if part >= 0:
                family = self.fnn.records[ri].member.answered[part].family
                state = self.fnn.records[ri].member.answered[part].state
            if state == 0:
                raise Error(member_state_refusal(self.fnn.records[ri].name, True))
            found = True
            return member_state_words(family, state)
        var o = self.fnn.records[ri].outs[self.fnn.output_of(slot)]
        ref kept = result_at(o.result)[].arrays[o.field]
        found = True
        if kept.on_device():
            var dtype = fn_field_dtype(kept)
            var nbytes = kept.count() * member_dtype_bytes(dtype)
            var data = List[UInt8](length=max(nbytes, 8), fill=UInt8(0))
            fn_fetch(self.ex, kept.device_word(0), Int(data.unsafe_ptr()), nbytes)
            var answer = result_shaped(String("array"), dtype, fn_field_dims(kept), data^)
            answer.published = True  # (its float words were, on the device)
            return answer^
        var field = kept.copy()
        field.name = String("array")
        return field^
    # lane w877 end


# activation-ckpt begin: module helpers of the scan and the checkpoint (OpsSession above)
def _scan_step_error(err: Error, step_at: Int) -> Error:
    """A scan step's error named with its step (time index); an error raised outside the steps unchanged."""
    var message = String(err)
    if step_at < 0:
        return Error(message)
    if message.startswith("ValueError: "):
        return Error("ValueError: scan step " + String(step_at) + ": " + String(message[byte=12:]))
    return Error("scan step " + String(step_at) + ": " + message)


def _word_addr(addr: Int, words: Int) -> Int:
    """The address `words` float32 words past `addr`."""
    return Int(FP(unsafe_from_address=addr).unsafe_offset(words))
# activation-ckpt end


# nn-blocks-cbw begin: the rule set of a graph that may hold custom nodes
@fieldwise_init
struct CbwRules[S: Exec & Movable & Deinitable](BackwardRules, ImplicitlyCopyable, Movable):
    """StepOpRules plus NN_CBW_TAG, whose rule runs the custom operation's
    captured backward program in the session at address `session` (an
    OpsSession[S]; an open session never moves). Every other tag is
    StepOpRules' own, so a graph without custom nodes differentiates exactly
    as with StepOpRules."""
    var inner: StepOpRules
    var session: Int

    def supports(self, tag: Int) -> Bool:
        if tag == NN_CBW_TAG:
            return True
        return self.inner.supports(tag)

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == NN_CBW_TAG:
            # the rule overwrites every element of each differentiable
            # input's destination; an ids input's is never read
            return False
        return self.inner.zeroed_destination(tag, saved, edge)

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == NN_CBW_TAG:
            return False
        return self.inner.writes_total(tag, saved, edge)

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # lane w1009 (`BackwardRules.reads`: the version counter): a custom operation's backward is the caller's
        # captured program, which may read any input and the output, as a torch.autograd.Function that saved them;
        # every other tag is `inner`'s
        if tag == NN_CBW_TAG:
            return True
        return self.inner.reads(tag, saved, edge, k)

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag != NN_CBW_TAG:
            self.inner.apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
            return
        # The session's own executor (the same object as `ex`) runs the
        # backward program's operations.
        var s = Pointer[OpsSession[Self.S], MutUntrackedOrigin](unsafe_from_address=self.session)
        s[]._cbw_apply(saved.i0, saved.i1, upstream, gradients)
# nn-blocks-cbw end


# activation-ckpt begin: the rule set of a graph that holds a checkpointed segment
@fieldwise_init
struct CkptRules[S: Exec & Movable & Deinitable](BackwardRules, ImplicitlyCopyable, Movable):
    """CbwRules plus NN_CKPT_TAG, whose rule recomputes the segment in the session at address `session` and
    continues its inputs' gradients (OpsSession._ckpt_apply). Its own wrapper (lane fable-finalize): only a
    graph that recorded a checkpointed node differentiates with it (OpsSession.cbw_backward_scalar and
    cbw_backward_seeded, on `cbw.ckpt_live`), so a graph with custom operations and no checkpoint tests no tag
    for it. Every other tag is CbwRules' own."""
    var inner: CbwRules[Self.S]
    var session: Int

    def supports(self, tag: Int) -> Bool:
        if tag == NN_CKPT_TAG:
            return True
        return self.inner.supports(tag)

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == NN_CKPT_TAG:
            # every edge is writes_total (below); no fill
            return False
        return self.inner.zeroed_destination(tag, saved, edge)

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == NN_CKPT_TAG:
            # the recompute continues each input's fold in place (autograd/nn_ckpt.mojo), after the consumers
            # before it
            return True
        return self.inner.writes_total(tag, saved, edge)

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # `BackwardRules.reads` (the version counter; audit of lane w1009: this wrapper answered the trait's default
        # for EVERY tag, so a graph with a checkpointed segment refused a backward that the same graph without one
        # runs). The checkpointed node's rule runs the segment again from its inputs: every input and the output;
        # every other tag is `inner`'s
        if tag == NN_CKPT_TAG:
            return True
        return self.inner.reads(tag, saved, edge, k)

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag != NN_CKPT_TAG:
            self.inner.apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
            return
        var c = Pointer[OpsSession[Self.S], MutUntrackedOrigin](unsafe_from_address=self.session)
        c[]._ckpt_apply(saved.i0, saved.i1, upstream, gradients)
# activation-ckpt end


def _keeps_shape(code: Int) -> Bool:
    """Ops whose output has x's shape: elementwise maps, dropout, the row
    softmaxes and layer norm, detach."""
    return (code == OPS_RELU or code == OPS_SIGMOID or code == OPS_TANH or code == OPS_EXP
            or code == OPS_LOG or code == OPS_SQRT or code == OPS_SCALE or code == OPS_SOFTMAX
            or code == OPS_LOG_SOFTMAX or code == OPS_LAYER_NORM or code == OPS_DROPOUT
            or code == OPS_DETACH or code == OPS_RMS_NORM or code == OPS_ROTARY or code == OPS_TRANSFORMER_SOFTMAX)


# ---------------------------------------------------------------- the session table
# One lock word guards the table (ids, addr, kind, next_id): open, close and the
# lookup take it, nothing else. A session's storage is allocated once and never
# moves, so the pointer a lookup returns stays valid after the lock is released
# until that session is closed; its owner (a door's prepared record, a member
# state) serializes its own calls. Every caller looks a session up once per
# public operation and runs its forwards, layers, batches and tokens through
# the returned pointer: no loop takes the lock. The table used to rely on the
# GIL, which member workers (GIL released, in parallel) do not hold.
# (partition_entries and distributed_entries reuse this struct for their own
# tables; they carry the word and do not take it yet.)
struct _OpsStore(Defaultable, Movable):
    var ids: List[Int]
    var addr: List[Int]
    var kind: List[Int]
    var next_id: Int
    var synchronization: List[Int64]

    def __init__(out self):
        self.ids = List[Int]()
        self.addr = List[Int]()
        self.kind = List[Int]()
        self.next_id = 1
        self.synchronization = List[Int64](length=2, fill=0)


# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime _OPS_NAME = "MojolearnAutogradOpsSessionsIdenticalV2" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnAutogradOpsSessionsFastV2"
comptime _OPS_SESSIONS = SharedSlot[_OpsStore, _OPS_NAME, 2]


@always_inline
def _ops_lock_word(s: Pointer[_OpsStore, MutUntrackedOrigin]) -> MutPointer[Int64, MutUntrackedOrigin]:
    # The list's buffer is allocated once at creation and never grows.
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](s[].synchronization.unsafe_ptr())


def ops_session_registry_token() raises -> Int:
    # Identity of this native registry image, never an external object cache.
    # A frontend may retain/compare it, but must not dereference it.
    return Int(_OPS_SESSIONS.get_or_create_ptr())


def ops_session_open[E: Exec & Movable & Deinitable, KIND: Int](var ex: E, record: Bool) raises -> Int:
    """A new session on `ex`; returns its id (>= 1)."""
    var p = unsafe_alloc[OpsSession[E]](1)
    p.unsafe_write(OpsSession[E](ex^, record))
    var s = _OPS_SESSIONS.get_or_create_ptr()
    var lock = _ops_lock_word(s)
    shared_slot_lock(lock)
    var sid = s[].next_id
    s[].next_id += 1
    s[].ids.append(sid)
    s[].addr.append(Int(p))
    s[].kind.append(KIND)
    shared_slot_unlock(lock)
    return sid


def _find_held(s: Pointer[_OpsStore, MutUntrackedOrigin], sid: Int, kind: Int) -> Int:
    # Under the table's lock. -1: not open; -2: another binding's session.
    for i in range(len(s[].ids)):  # small-loop(ids: open sessions): a session lookup, no data
        if s[].ids[i] == sid:
            if s[].kind[i] != kind:
                return -2
            return i
    return -1


def _find_refused(sid: Int, found: Int) -> Error:
    if found == -2:
        return Error("ops: session " + String(sid) + " belongs to another binding")
    return Error("ops: session " + String(sid) + " is not open")


def ops_session[E: Exec & Movable & Deinitable, KIND: Int](sid: Int) raises -> Pointer[OpsSession[E], MutUntrackedOrigin]:
    """The open session `sid` of this executor kind. One lookup per public
    operation: everything that operation runs goes through the pointer."""
    var s = _OPS_SESSIONS.get_or_create_ptr()
    var lock = _ops_lock_word(s)
    shared_slot_lock(lock)
    var i = _find_held(s, sid, KIND)
    var address = 0
    if i >= 0:
        address = s[].addr[i]
    shared_slot_unlock(lock)
    if i < 0:
        raise _find_refused(sid, i)
    return Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=address)


def ops_session_close[E: Exec & Movable & Deinitable, KIND: Int](sid: Int) raises:
    """Release session `sid`'s storage and drop it from the table."""
    var s = _OPS_SESSIONS.get_or_create_ptr()
    var lock = _ops_lock_word(s)
    shared_slot_lock(lock)
    var i = _find_held(s, sid, KIND)
    var address = 0
    if i >= 0:
        address = s[].addr[i]
        _ = s[].ids.pop(i)
        _ = s[].addr.pop(i)
        _ = s[].kind.pop(i)
    shared_slot_unlock(lock)
    if i < 0:
        raise _find_refused(sid, i)
    # Out of the table: no lookup reaches it while it closes.
    var p = Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=address)
    try:
        p[].close()
    except e:
        p.unsafe_deinit_pointee()
        p.unsafe_free()
        raise e
    p.unsafe_deinit_pointee()
    p.unsafe_free()
