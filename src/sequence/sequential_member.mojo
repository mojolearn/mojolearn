# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SEQUENTIAL AS A MEMBER OF THE C LIBRARY (family 63 NN_SEQUENTIAL, kind 0; lanes NN2a and NN2a2, 2026-12-07;
docs/plans/C_LIBRARY_NN_SURFACE.md 1, 4.2, 5, 8, 10, 12). `mojolearn.Sequential` made by name
(core/schema/nn_sequential.json), built by its layer methods and containers, compiled, fitted, stepped, saved, loaded
and predicted through the generic member calls, with no Python object and no table a Python image publishes.

ONE BODY. Every training and inference call is the model entry's own request (autograd/model_descriptor.mojo
`model_request_execute`, reached through the entry `model_native_v1` of the library's column:
sequence/model_host_dispatch.mojo on the CPU column, sequence/model_device_dispatch.mojo on a GPU column), built from
the words the Python door builds (bindings/sequential_execution_pack.mojo `sequential_fit` :125-370,
`sequential_fit_source` :461-695, `sequential_forward` :808-883; bindings/sequential_step_pack.mojo `sequential_step`
:248-565, `sequential_forward_train` :568-638; bindings/sequential_language_model_unpack.mojo `sequential_next_tokens`
:444-501; bindings/sequential_sliding_window_pack.mojo :91-249). Checkpoints are the core's one MLCKPT01 builder and
reader (autograd/model_checkpoint.mojo `model_checkpoint_build`, `model_checkpoint_read_bytes`; the door
bindings/sequential_checkpoint_door.mojo :117-366), the weight transfers the entry's MODEL_IMPORT_PARAMS /
MODEL_EXPORT_PARAMS (the door bindings/sequential_weights_pack.mojo). So a C fit and a Python fit of the same model on
the same column give the same bits, and a file written by either loads in the other.

ROUTE SLOTS (core/member_route_rows_nn2a.mojo): `entry` the model entry of the column; its `word` 0 (a private call
workspace per descriptor call, as the CNN member's route).

NEW WORDS (core/schema/nn_sequential.json packs them): [0] the form: 0 Sequential(...) ([1] the input_shape's
dimension count (0: None), [2 ..] its dimensions: autograd/sequential_admit.mojo `sequential_shape_hook`), 1 UNet
(THE UNET WORDS), 4 FNO (THE FNO WORDS), 2 LanguageModel (THE LANGUAGE MODEL WORDS), 3 Sequential.load ([1]
the path's byte count, [2 ..] its UTF-8 bytes eight a word: `sequential_checkpoint_hook`).

METHODS (op TRANSFORM with the query in `call.block` and MEMBER_FAMILY_QUERY):
  queries 0 .. 106 the layer methods, 108 compile, 109 add (option words: autograd/sequential_admit.mojo FORMS);
    107 layers (export block FAMILY+7).
  ADMIT METHODS (grammar C59: `MEMBER_VALUES_GIVEN`; values = the reader's finals in the method's order, the array
    block, the RESULT sink; sequence/sequential_member_args.mojo reads them):
    29 residual_block(body, shortcut), 30 parallel(*branches), 83 gated(gate, up), 88 transformer_encoder(
      encoder_layer, num_layers, norm), 89 transformer_decoder(decoder_layer, num_layers, memory, norm): the nested
      Sequential states' layers, read from their handles through the C state table (core/member_state_table.mojo
      `member_state_find`) and copied at the call, as the door copies them (`_emit`): BORROWED, nothing is held
      after the call (C53 "borrow"; the hold rule of C_LIBRARY_NN_SURFACE.md 3.3 is not needed: Python keeps no
      reference either).
    110 apply_gradients(arrays: grads), 111 forward(arrays: X, lengths), 112 evaluate(arrays: X, y, lengths,
      target_lengths), 113 next_tokens(arrays: X, lengths), 114 state_dict(), 115 load_state_dict(state, source,
      names, prefix, strict; arrays: the mapping's tensors, named), 116 parameters(), 117 named_parameters(),
      118 to(device, dtype), 119 save(path, optimizer) (lane w685: was save_checkpoint; 120, export, retired: it
      is save(path, optimizer=False)), 121 sliding_window_inference(arrays: X,
      roi_weight_map; values: roi_size .. buffer_dim), 122 train_step / 123 train_steps / 124 loss_and_grads
      (values: seed; arrays: X, y, lengths, target_lengths), 130 backward(arrays: X, grad_out; values: of).
  FIT (MEMBER_FIT_OPTIONS words, core/schema/nn_sequential.json fit): [0] epochs; [1] batch_size given; [2]
    batch_size; [3] shuffle given; [4] shuffle; [5] [6] seed (split32); [7] resume; [8] restore_best_weights; [9 ..
    13] source (pack state_words: given, member word, C handle); [14] steps given; [15] steps; [16] y's rank, the
    adapter's (leftovers3; 0 none). The fit's array block
    (C54): [0] lengths, [1] target_lengths, [2] graph (the edge index), [3] graph_weight, [4 ..] validation_data
    (its items: X, y and, with lengths, the validation lengths).
  PREDICT / PREDICT_PROBA (MEMBER_FIT_OPTIONS words: [0] 1: dtype='float16'); arrays [0] lengths, [1] graph, [2]
    graph_weight.
  IMPORT block _BLOCK_CHECKPOINT: a model file's bytes (core/archive_member_entry.mojo `archive_model_load`:
    mojolearn_model_load of an MLCKPT01 file).

EXPORT BLOCKS: `MEMBER_BLOCK_SCALARS` float64 [n_iter_, n_features_in_, n_outputs_, classes, epochs_run_,
best_epoch_]; FAMILY params_; FAMILY+1 loss_curve_; FAMILY+2 optimizer_m_; FAMILY+3 optimizer_v_; FAMILY+4
classes_; FAMILY+5 optimizer_w_; FAMILY+6 fit_loop_; FAMILY+7 the description's records (`layers`); FAMILY+8
validation_loss_curve_.

THE TRAINING SESSION (the door's, bindings/sequential_step_pack.mojo module note; sequence/
model_train_session_device.mojo): on a GPU column a step leaves the parameters and the optimizer buffers on the
device between steps (the entry answers 1); while it does, the slot's arrays are stale, and every other operation of
the state settles first (`_settle`: one download of the four buffers), as the door's `sequential_session_settle` does.
The owner word is the slot's address (a Python model's is its identity key: never the same word). FREE drops it.

CARE (C_LIBRARY_NN_SURFACE.md 12, row C6): the program, its layer scalars, the fit's float words and the parameter
counts are kept on the slot (`_program`: rebuilt only when the layers, the compile words or the input shape change;
the door caches its description the same way); a step fills the slot's kept lists (descriptor words, option words,
addresses, input records, loss words, the class-index and lengths casts) in place, so a step allocates nothing in
this member after its first call: per step it pays what the Python step pays less the door's Python objects, its
record lookup and its description pass. The core's request parse (NativeModelRequest) is paid by both alike.

THE STORE: a process slot by name, `MojolearnSequentialMemberStoreV1` (fixed chunks; a slot never moves; the lock
covers mint, free and lookup only). SECOND BINARY: compiled into the C library only; it publishes nothing to a Python
image and reads no slot a Python image writes except the resident and session stores of the column's model entry
(keyed by this slot's address, a word no Python model shares) and NN1's BatchSource store (read through its member,
autograd/session_member.mojo, by a C handle). SERIAL BY NATURE: the store's bookkeeping and the description's driver
loops; the training and the forward are the entry's own parallel kernels.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS
from std.memory import unsafe_memcpy, bitcast
from autograd.block_step_ops import OPS_ATTN_STEP, block_weight_sizes, block_offsets, block_guard  # leftovers3
from std.math import isfinite
from core.cast_in import CastIn, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CAST_KIND_BOOL
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_TRANSFORM, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_EXPORT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_STEPS,
    MEMBER_CAN_MULTI_OUTPUT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY,
    MEMBER_HOME_HOST, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, member_dtype_bytes,
)
from core.abi.abi_given import MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN
from core.abi.abi_calls import MEMBER_VALUES_GIVEN
from core.abi.abi_core import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED  # lane core10 (item 5)
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT  # lane w833: `_predict_from`
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT  # `_fit_from`
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT  # lane w1041: `MemberHandedDst` in the ABI entry
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_route
from core.io.io_core import member_handoff_home, member_word_view  # lane w1198: `_wide_lengths`
from core.fold_x_word import fold_x_slot, fold_x_word
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_DEV_ADOPT
from core.arena_cache_run import arena_cache_free
from core.device_route import DeviceRoute, DEVICE_GPU, DEVICE_CPU
from core.device_plan import device_plan_logical
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, member_route_device_refusal
from core.member_state_entry import member_state_find
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_NUMBERS,
)
from transformer.safetensors_core import (
    StTensor, st_checkpoint_open, st_checkpoint_index, st_checkpoint_read, st_checkpoint_close,
    StCheckpoint,  # lane w677: load_state_dict keeps the file open while it matches the names
    ST_F32,  # lane w677a: a file's weight must be read as float32 words (its num_batches_tracked an int64)
)
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.cluster_member_words import member_words_take_text
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.result_array import ResultArray
from core.native_json_value import (
    JsonDoc, json_add_null, json_add_int, json_add_float, json_add_string, json_add_array, json_add_object, json_push,
    json_put,
)
from core.native_json_value import json_add_bool, json_truthy  # lane w640b: a recipe's batch_first
# lane recipe-core: the recipe's Sequential form read back (`sequential_recipe_load`)
from core.native_json_value import (
    JSON_ARRAY, JSON_OBJECT, JSON_NUMBER, json_member, json_kind, json_count, json_item, json_string, json_number_int,
)
from core.member_schema_text import schema_parse_float
from autograd.fit_state_words import (
    FIT_STATE_WORDS, FS_AMP, FS_EPOCH, FS_MU, FS_NPARAMS, FS_OPT, FS_SEED_HI, FS_SEED_LO, FS_STEP, FS_VALID,
)
from autograd.model_description import (
    LAYER_SIGMOID, LAYER_SOFTMAX, MODEL_NO_PARAMETERS, OUT_AUTOCAST_F16, OUT_NEXT_TOKEN, OUT_SEG_ARGMAX, SPEC2_ARGS, SPEC2_VERSION,
    ModelSpec, parse_model,
)
from autograd.model import (
    STEP_PART_STEP, STEP_PART_GRADS, STEP_PART_APPLY, STEP_PART_EVAL, STEP_PART_SETTLE, STEP_PART_DROP, STEP_PART_GRADS_X,
    model_sequence_steps,
)
from core.member_lengths_there import member_lengths_check  # lane w1198: `_lengths_refuse_there`
from autograd.model_execution import model_counts_native, model_float_words, MODEL_TRAIN_FORWARD_MARK
from autograd.model_execution import MODEL_BACKWARD_MARK  # lane w1106i
from autograd.model_descriptor import (
    MODEL_FIT, MODEL_FIT_LABELS, MODEL_PREDICT, MODEL_PREDICT_LABELS, FIT_STATE3_MARK, FIT_STEP_MARK,
    FIT_SESSION_MARK, FIT_SOURCE_MARK, MODEL_RESIDENT_MARK, MODEL_RESIDENT_F32_MARK, MODEL_GRAPH_MARK,
    model_descriptor_words_into,
)
from autograd.model_checkpoint import (
    model_checkpoint_build, model_checkpoint_read_bytes, model_checkpoint_info_of, model_load_checkpoint_of,
    model_layout,
)
from autograd.nn_pgseq import pgseq_resolve
from autograd.model_verify import (
    verify_digest, verify_fill, verify_model_info, model_input_id_range, model_reads_graph, verify_ring_edges,
    verify_ring_graph, VERIFY_GRAPH_RING,
)
# lane custom-evidence: the one report writer and the verifier's file inputs
from core.model_verify_report import VerifyGiven, verify_report_text, verify_array_entry
from autograd.nn_optim import NN_SCHED_ARGS, NN_TRAIN_MARK, NN_TRAIN_WORDS, nn_opt_keeps_third
# lane seq-dtypes2: the wide fit's optimizer admission and refusal of reduce_on_plateau, param_groups' word width
from autograd.nn_optim import NN_SCHED_PLATEAU, nn_optim_admit
from autograd.optim import clip_layout_table
from autograd.nn_pgseq import PGSEQ_GROUP_WORDS
from autograd.nn_losses3_ops import NN_LOSS_MARK, NN_LOSS_WORDS
from autograd.model_blocks import block_param_names, is_block
from autograd.model_blocks import LAYER_BATCH_NORM  # lane audit-wide: the layer a wide training forward writes
from autograd.batch_source import batch_source_fit_words, BatchSourcePtr
# the BatchSource state through the nn stack's seam (sub-lane split-stack-nn: once per fit call; the single library
# inlines the same session_member calls, a split build asks the stack unit)
from autograd.seam_nnrt_source import (
    seam_batch_source_open as session_batch_source_open, seam_batch_source_moved as session_batch_source_moved,
)
from autograd.sliding_window import (
    SWI_MARK, SWI_PRECISION_F32, SWI_PRECISION_F16, SWI_OPT_N, SWI_OPT_BATCH, SWI_OPT_RANK, SWI_OPT_SIZE,
    SWI_OPT_STEP, SWI_OPT_BLEND, SWI_OPT_DEN, SWI_OPT_PAD, SWI_OPT_CVAL, SWI_OPT_MIRROR, SWI_OPT_PRECISION,
    SWI_OPT_WEIGHTS, SWI_OPT_WORDS,
)
from autograd.sliding_window_ops import SWI_BLEND_CONSTANT, SWI_BLEND_GAUSSIAN
from training.checkpoint import Checkpoint, checkpoint_body, save_checkpoint_sha256
# lane dist-train (2026-12-07): fit(devices=, logical_shards=, checkpoint_every=, checkpoint_path=) (THE FIT PLAN)
from autograd.model_descriptor import FIT_PLAN_MARK, FIT_PLAN_MAX_DEVICES
from autograd.model_fit_plan import FitCheckpointHook
from autograd.fit_checkpoint_write import fit_checkpoint_write
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_CPU
from checks.vendor import COMPILED_VENDOR
# lane seq-dtypes (2026-12-07): the float64 and float16 models (sequence/seq_wide.mojo), reached only when the slot's
# dtype is not float32 (`_wide_of`)
from sequence.seq_wide import (
    WidePlan, WideConfig, seq_wide_plan, seq_wide_fit, seq_wide_predict, seq_wide_convert, wide_item, wide_dtype_name,
    WIDE_F64, WIDE_F16, WIDE_LOSS_MSE, WIDE_LOSS_CE, WIDE_LOSS_L1, WIDE_OPT_SGD, WIDE_OPT_ADAM, WIDE_OPT_ADAMW,
    WIDE_OUT_RAW, WIDE_OUT_PROBA, WIDE_OUT_PROBA2, WIDE_OUT_LABELS,
)
# lane seq-dtypes2: the wide fit's arrays and buffers, the wide steps (sequence/seq_wide_step.mojo)
from sequence.seq_wide import (
    WideData, WideState, seq_wide_step, WIDE_PART_STEP, WIDE_PART_GRADS, WIDE_PART_APPLY, WIDE_PART_EVAL,
    WIDE_PART_FORWARD, WIDE_PART_GRADS_X,
)
# lane audit-wide: the wide model's training session (parameters and optimizer buffers resident between steps) and the
# state_dict / load_state_dict words across the host's workers
from sequence.seq_wide import (
    seq_wide_session_open, seq_wide_session_find, seq_wide_session_unpin, seq_wide_session_settle,
    seq_wide_session_drop, seq_wide_session_lost, seq_wide_gather, seq_wide_place, WIDE_SRC_F32, WIDE_SRC_F64,
    WIDE_SRC_F16, WIDE_SRC_BF16,
)
from autograd.sequential_compile_words import (  # lane untangle3: the words leaf (the admission is the schema hook's)
    SEQ_LOSS_MSE, SEQ_LOSS_HUBER, SEQ_LOSS_L1, SEQ_LOSS_SMOOTH_L1, SEQ_LOSS_KL_DIV, SEQ_LOSS_BCE, SEQ_LOSS_POISSON_NLL,
    SEQ_LOSS_SOFT_MARGIN, SEQ_LOSS_MULTILABEL_SOFT_MARGIN, SEQ_LOSS_HINGE_EMBEDDING,
)
from autograd.model_checkpoint import model_checkpoint_wide_append, model_checkpoint_wide_read
# lane w677a (record version 6): each record's state_dict module index and num_batches_tracked, saved and read back
from autograd.model_checkpoint import model_checkpoint_modules_append
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from sequence.fit_loop_words import FIT_LOOP_MARK, fit_loop_words, fit_loop_ms_words
from sequence.xseq_neural_run import XseqNeuralEntry, xseq_neural_run_call
from sequence.neural_model_ops import MODEL_IMPORT_PARAMS, MODEL_EXPORT_PARAMS  # the leaf (split-stack-nn)
from sequence.neural_model_ops import MODEL_LIVE_STEP  # lane w605 (the leaf)
from sequence.perf3_seq_resident_words import seq_resident_token, seq_resident_owner_died
# lane w600 (S1), w600a: the protocol by which a standalone optimizer steps this model's own parameters in place
# (`_params_live`); the words are a leaf both units import (the optimizer's code is never compiled here). Lane w605:
# the step itself runs in this model's library (OPEN / STEP / SETTLE, forwarded to the model entry's MODEL_LIVE_STEP)
from sequence.module_params_words import (
    LIVE_QUERY, LIVE_OP_LAYOUT, LIVE_OP_VIEW, LIVE_OP_DONE, LIVE_W_OP, LIVE_W_ANSWER, LIVE_W_SHAPES, LIVE_W_CAPACITY,
    LIVE_WORDS, LIVE_A_PARAMS, LIVE_A_COUNT, LIVE_A_KEY, LIVE_A_TENSORS, LIVE_SHAPE_HEAD,
)
from sequence.module_params_words import (
    LIVE_OP_OPEN, LIVE_OP_STEP, LIVE_OP_SETTLE, LIVE_WORDS_VIEW, LIVE_W_REQUEST, LIVE_W_REQUEST_COUNT,
    LIVE_W_FLOATS, LIVE_W_FLOATS_COUNT, LIVE_A_OWNER, LIVE_A_TOKEN, LIVE_PHASE_STEP, LS_PHASE, LS_HEAD, LS_M_OWNER,
    LS_M_TOKEN, LS_M_N, LS_M_KEY, LIVE_PHASE_RELEASE,
)
# lane w600a: the native layout of each parameter tensor (the shapes and offsets the compiled fit's Adafactor reads,
# autograd/model_execution.mojo model_fit_setup, which imports the same three: no module added to this closure)
from autograd.weight_import import WI_LAYOUT_NATIVE, _expected, _slot_offset, _slots
from autograd.weight_import import wi_torch_blocks  # lane w703a: an optimizer's tensors in PyTorch's layout
from sequence.module_params_words import LIVE_BLOCK_WORDS
# lane w677 (S6): state_dict's PyTorch names, order and shapes (the plan, `_key_plan`)
from autograd.weight_import import WI_LAYOUT_TORCH, WI_MAX_SLOTS, wi_shape_str
from core.result_array import RESULT_DTYPE_TEXT
from autograd.model_blocks import LAYER_RECURRENT, LAYER_PROJECTED_LSTM
from autograd.nn_attention import LAYER_NN_MHA, NN_MHA_BIAS, nn_mha_kdim
# lane w600a: the copies parameters() hands out, recognised by an optimizer's bind in every language (a leaf)
from sequence.param_copy_registry import param_copy_key_start, param_copy_key_add, param_copy_note, param_copy_forget
from core.sequential_checkpoint_run import _quote
from autograd.amp_words import AMP_PART_SCALER  # amp-fix: the scaler part's flag in the state's flags word
from sequence.sequential_member_args import (
    SeqArray, seq_array, seq_array_key, seq_cast_kind, seq_array_cast_in, seq_array_dims_into, seq_array_f32_into,
    seq_array_i32_into, seq_value_kind, seq_value_none, seq_value_int, seq_value_float, seq_value_truthy,
    seq_value_text, seq_value_at, seq_value_handles, seq_result_append, seq_result_shaped, SEQ_DTYPE_F16,
    SEQ_DTYPE_BF16,
)
from autograd.sequential_describe import (
    SeqDesc, SeqLayer, seq_append, seq_simple, seq_program, seq_sample_shape, seq_unet, seq_fno, seq_language_model,
    # lane w677 (S6): the records one call adds are one module (state_dict's keys; seq_add_form is called through it)
    seq_add_module, seq_module_close,
    # lane w677a: the one rule for "a layer takes its size from the sample's shape" (was a copy of its loop, twice)
    seq_needs_shape,
    seq_width_layer,  # lane w719: the layer whose weight or declared size states the model's input width
    SEQ_UNET_OUTPUT_MARK,
    # lane w640 (S4): the declared input sizes checked when the program is built
    seq_check_declared,
    # lane w640b: PyTorch's batch_first at the boundary
    SEQ_LAYOUT_TIME, SEQ_LAYOUT_NONE, seq_note_layout, SeqDeclared,
)
from autograd.sequential_admit import SEQ_EMBEDDING  # lane w640b: a time-major model's rank-2 ids
from autograd.sequential_admit import SEQ_FLATTEN  # lane w721: a model without layers answers its input
from autograd.sequential_admit import (
    SEQ_QUERY_LAYERS_END, SEQ_QUERY_LAYERS, SEQ_QUERY_COMPILE, SEQ_QUERY_ADD, SEQ_QUERY_QUADRATIC_PROGRAM, SEQ_QUERY_EQUILIBRIUM, SEQ_UNET_FORM, SEQ_UNET_WORDS,
    SEQ_QUERY_SPECTRAL_CONV2D, SEQ_QUERY_SPECTRAL_CONV3D, SEQ_FNO_FORM, SEQ_FNO_WORDS,
    SEQ_CHECKPOINT_FORM, SEQ_RESIDUAL, SEQ_BRANCH, SEQ_CONCAT, SEQ_MULTIPLY, SEQ_MHA, SEQ_LM_HEAD, SEQ_MHA_SELF,
    SEQ_MHA_MEMORY_UNSET, SEQ_LINEAR, SEQ_LAYER_NORM, SEQ_CONV2D, SEQ_CONV1D, seq_query_bare_code, SEQ_CONV3D,
    # lane w640 (S4): Sequential(*layers)'s words
    SEQ_NEW_LAYERS_AT, SEQ_NEW_LAYER_WORDS,
    # lane w677 (S6): the first layer's declared size, read by state_dict before a fit
    SEQ_DECL_SIZE_IN_FEATURES, SEQ_DECL_SIZE_NORMALIZED,
)
from autograd.sequential_compile_words import (  # lane untangle3: the words leaf (the admission is the schema hook's)
    SEQ_COMPILE_WORDS, SEQ_C_LOSS, SEQ_C_REDUCTION, SEQ_C_OPT, SEQ_C_FLAGS, SEQ_C_SCHED, SEQ_C_STEP_SIZE,
    SEQ_C_NO_CHANGE, SEQ_C_LR, SEQ_C_F1, SEQ_C_F2, SEQ_C_EPS, SEQ_C_WD, SEQ_C_F7, SEQ_C_TOL, SEQ_C_GAMMA, SEQ_C_SCALAR,
    SEQ_C_SCHED_ARGS, SEQ_C_TRAIN, SEQ_C_LOSS_WORDS, SEQ_LOSS_CROSS_ENTROPY, SEQ_LOSS_NLL, SEQ_LOSS_BCE_WITH_LOGITS,
    SEQ_LOSS_MULTI_MARGIN, SEQ_LOSS_TOKEN_CROSS_ENTROPY, SEQ_LOSS_CTC, SEQ_LOSS_DICE, SEQ_LOSS_DICE_CE, SEQ_LM_FORM,
    SEQ_LM_DIMS, SEQ_LM_WORDS, seq_compile_groups_decode,
)
from autograd.sequential_compile_words import seq_compile_amp_at  # lane mixed-precision (lane untangle3: the leaf)
# lane w600a (S2): compile's per-class weights, one block carried into the fit's, the checkpoint's and the recipe's words
from autograd.sequential_compile_words import seq_compile_tail_end, seq_compile_cw_words, SEQ_CW_MARK
from autograd.sequential_compile_words import seq_compile_ms_words, SEQ_MS_MARK  # lane w854: the milestones past the eighth
from autograd.amp_words import NN_AMP_MARK, NN_AMP_WORDS
from core.sequential_blocks import SEQ_BLOCK_CHECKPOINT  # lane split-build: the block word in a model-free module
# lane w800: THE DECLARED MODEL
from core.sequential_blocks import SEQ_BLOCK_DECLARED, SEQ_BLOCK_DECLARED_TEXTS
from core.saved_parts import (
    MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_texts, saved_take_texts, saved_row_u8, saved_damaged,
)
from core.member_walk import walk_row_f64, walk_take_f64
from core.abi.abi_core import MEMBER_IMPORT_DONE
from autograd.sequential_describe import SEQ_LAYOUT_BATCH

comptime _NAME = "Sequential"
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _NEW_FIXED = 2
#: the C state table's family number this member reads handles of (core/member_families.mojo: NN_SEQUENTIAL 63;
#: WIRE_WAVE1_CONTRACT.md A1)
comptime _FAMILY_NN_SEQUENTIAL = 63
# ---- the fit's option words (module note)
comptime _FW_EPOCHS = 0
comptime _FW_BATCH_GIVEN = 1
comptime _FW_BATCH = 2
comptime _FW_SHUFFLE_GIVEN = 3
comptime _FW_SHUFFLE = 4
comptime _FW_SEED = 5
comptime _FW_RESUME = 7
comptime _FW_RESTORE_BEST = 8
comptime _FW_SOURCE = 9
comptime _FW_STEPS_GIVEN = 14
comptime _FW_STEPS = 15
comptime _FW_Y_NDIM = 16  # leftovers3: y's rank as the adapter filled it (0: none given); read when packed
comptime _FIT_WORDS = 16
# lane dist-train: fit's FINALS (the values block, its params in schema order, core/schema/nn_sequential.json) of the
# four keywords that have no option word: devices, logical_shards, checkpoint_every, checkpoint_path
comptime _FV_DEVICES = 9
comptime _FV_SHARDS = 10
comptime _FV_CK_EVERY = 11
comptime _FV_CK_PATH = 12
# lane driver-gaps (2026-12-08): train_step's and train_steps' values after the seed (value 0): devices and
# logical_shards (THE FIT PLAN of a step; core/schema/nn_sequential.json rows in parity-WIRING.md "## driver-gaps")
comptime _SV_DEVICES = 1
comptime _SV_SHARDS = 2
# lane w914: loss_and_grads' value after the seed: the gradient of its input
comptime _SV_INPUT_GRAD = 1
# ---- the fit's array block (module note)
comptime _FA_LENGTHS = 0
comptime _FA_TARGET_LENGTHS = 1
comptime _FA_GRAPH = 2
comptime _FA_GRAPH_WEIGHT = 3
comptime _FA_VALIDATION = 4
# ---- the export blocks (module note)
comptime _BLOCK_PARAMS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_CURVE = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_M = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_V = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCK_CLASSES = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_W = MEMBER_BLOCK_FAMILY + 5
comptime _BLOCK_LOOP_MS = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_LAYERS = MEMBER_BLOCK_FAMILY + 7
comptime _BLOCK_VAL_CURVE = MEMBER_BLOCK_FAMILY + 8
# lane mixed-precision: grad_scaler_state_, torch's GradScaler.state_dict() values as float64 [scale, growth_factor,
# backoff_factor, growth_interval, _growth_tracker] of the last fit or step compiled with grad_scaler=True
comptime _BLOCK_AMP = MEMBER_BLOCK_FAMILY + 9
# rt4r2-walk (2026-12-08): the fitted form predict reads (`_predict` / `_outputs` / `_program`): [the compiled loss,
# whether X is ranked, the per-sample rank, the per-sample dims...] (core/schema/nn_sequential.json fit_form_), so the
# digest sees them (the loss decides labels vs values and the width; the sample shape the program predict builds)
comptime _BLOCK_FIT_FORM = MEMBER_BLOCK_FAMILY + 10
comptime _BLOCKS = 12
#: the IMPORT block of a model file's bytes (mojolearn_model_load): SEQ_BLOCK_CHECKPOINT, now
#: sequence/sequential_blocks.mojo (imported above; lane split-build)
# ---- the admit methods' queries (module note)
comptime _Q_RESIDUAL_BLOCK = 29
comptime _Q_PARALLEL = 30
comptime _Q_GATED = 83
comptime _Q_ENCODER = 88
comptime _Q_DECODER = 89
comptime _Q_APPLY = 110
comptime _Q_FORWARD = 111
comptime _Q_EVALUATE = 112
comptime _Q_NEXT_TOKENS = 113
comptime _Q_STATE_DICT = 114
comptime _Q_LOAD_STATE_DICT = 115
comptime _Q_PARAMETERS = 116
comptime _Q_NAMED_PARAMETERS = 117
comptime _Q_TO = 118
comptime _Q_SAVE = 119  # save(path, *, optimizer=True) (lane w685: was save_checkpoint's query)
# TOMBSTONE: SEQUENTIAL_SAVE_CHECKPOINT_EXPORT_FROM_CHECKPOINT (removed API: one save / load pair) deleted 2026-12-23 by
# lane w685; code recoverable at lane/w677-nn-state-dict-init a70f804b23: _Q_EXPORT = 120 (export(path), now
# save(path, optimizer=False): the same `_save_path(slot, call, True)`); query 120 is retired, never reused.
# Restore: experiments/removed/SEQUENTIAL_SAVE_CHECKPOINT_EXPORT_FROM_CHECKPOINT.patch (OWED: docs/TOMBSTONES.md).
comptime _Q_SLIDING_WINDOW = 121
comptime _Q_TRAIN_STEP = 122
comptime _Q_TRAIN_STEPS = 123
comptime _Q_LOSS_AND_GRADS = 124
comptime _Q_LOAD_REGISTRY = 125  # leftovers3: LanguageModel(parameters=) through C (`_load_registry`)
# lane core-formats (2026-12-07): predict_labels (the old mojolearn.adapters.medimage.predict_labels)
comptime _Q_PREDICT_LABELS = 126
# lane w640 (S6): PyTorch's train(mode) / eval() (core/schema/nn_sequential.json queries 128, 129)
comptime _Q_TRAIN_MODE = 128
comptime _Q_EVAL_MODE = 129
comptime _Q_BACKWARD = 130  # lane w1106i: backward(X, grad_out, of)
# the NumPy dtype numbers of the checkpoint's classes_ descriptor (core/cast_in.mojo cast_in_kind's table)
comptime _NPY_INT8 = 1
comptime _NPY_UINT8 = 2
comptime _NPY_INT32 = 5
comptime _NPY_UINT32 = 6
comptime _NPY_INT64 = 7
comptime _NPY_FLOAT32 = 11
comptime _NPY_FLOAT64 = 12
comptime _NPY_HALF = 23
#: the model weights' dtype numbers of the import records (autograd/weight_import.mojo [5]: NumPy's, or BF16)
comptime _WI_BF16 = 4096
#: the shape words of state_dict's first export call (bindings/sequential_weights_pack.mojo, four tensors a layer)
comptime _EXPORT_SHAPE_WORDS = 12
#: the verify sidecar's probe rows (bindings/sequential_checkpoint_door.mojo `_sidecar`)
comptime _PROBE_ROWS = 16
#: the graph's edge cap (bindings/sequential_graph_unpack.mojo)
comptime _MAX_EDGES = 1 << 29

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct SeqMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    # the model: its description and its compile words (empty: not compiled)
    var desc: SeqDesc
    var compiled: List[Float64]
    # leftovers3 (nn2a2): a LanguageModel form's nine config dimensions (batch, length, d_model, n_heads, n_kv,
    # head_dim, intermediate, n_layers, vocab_size), read by load_registry's map; empty for every other model
    var lm_dims: List[Int]
    # the parameter groups' per-tensor words (the fit's tail): a loaded checkpoint's, or a C compile's resolved against
    # the kept program once per program rebuild (empty: none)
    var groups: List[Float64]
    # lane nn2b2: compile(param_groups=, no_decay=)'s groups as compile stored them (the door's compile options
    # `param_groups`: layers, names, no_decay, the PGSEQ words; autograd/sequential_compile_admit.mojo); empty: none
    var pg_layers: List[List[Int]]
    var pg_names: List[List[String]]
    var pg_no_decay: List[String]
    var pg_words: List[Float64]
    # the fitted state (the door's fields of the same names)
    var has_params: Bool
    # lane w640 (S6): PyTorch's module mode (train() / eval()), read by `forward` only: True runs it in training mode
    # (dropout on, batch norms on batch statistics), False as predict does; fit, train_step and predict keep their own
    var training: Bool
    # lane w677 (S6): num_batches_tracked a load_state_dict gave each record (or a new training state kept from the
    # last, `_bn_restart`), one word per record (empty: all 0); state_dict answers it plus the batches trained since
    var bn_base: List[Int]
    # lane w677a: the training forwards the held state's batch counter (FS_STEP) does not count, one word for the whole
    # model: +1 a loss_and_grads (a training forward, no step), -1 an apply_gradients (a step, no forward); written
    # once per such call, never per layer or batch; folded into bn_base when a new training state starts
    var bn_shift: Int
    var params: List[Float32]
    var moment: List[Float32]
    var variance: List[Float32]
    var third: List[Float32]
    var fit_state: List[Int64]
    var curve: List[Float32]
    var n_iter: Int
    var epochs_run: Int
    var best_epoch: Int
    var val_curve: List[Float32]
    var n_features: Int
    var n_outputs: Int
    var sample: List[Int]
    var ranked: Bool
    var fit_loss: Int
    var target: Int
    var batch: Int
    var shuffle: Bool
    var y_1d: Bool
    var imported: Bool
    # classes_: the labels' bytes in their dtype (`class_dtype` a MEMBER code), `class_count` of them
    var classes: List[UInt8]
    var class_dtype: Int
    var class_count: Int
    var loop: List[Int64]
    var loop_ms: List[Float64]
    var scalars: List[Float64]
    var layer_words: List[Float64]
    # lane mixed-precision: the grad_scaler_state_ block's words (filled at its export)
    var amp_out: List[Float64]
    # rt4r2-walk: the fit_form_ block's words (filled at its export)
    var fit_form: List[Float64]
    # THE DECLARED MODEL's blocks (lane w800): the words and names last exported, or the words a load has brought and not
    # yet taken (empty in every other state)
    var declared_words: List[Float64]
    var declared_texts: List[UInt8]
    # the resident weight block (module note): `token` names the current params; `named` a predict named it
    var token: Int
    var named: Bool
    # the training session (module note): its token (0: none) and parameter count
    var session_token: Int
    var session_count: Int
    # lane driver-gaps: the plan the session was opened with (train_step(devices=, logical_shards=); empty / 0: one
    # device); a step naming another plan settles the session first (sequence/model_train_session_device.mojo)
    var session_devices: List[Int]
    var session_shards: Int
    # THE PROGRAM CACHE (module note, Care): valid while `prog_ok`, for (width, ranked, sample)
    var prog_ok: Bool
    var prog_width: Int
    var prog_ranked: Bool
    var prog_sample: List[Int]
    var prog: List[Int]
    var prog_scal: List[Float64]
    var fit_scal: List[Float64]
    var prog_params: Int
    var prog_outputs: Int
    # THE STEP'S KEPT LISTS (module note, Care): filled in place each call
    var s_words: List[Int]
    var s_ip: List[Int]
    var s_addr: List[Int]
    var s_src: List[CastIn]
    var s_loss: List[Float32]
    var s_y: List[Float32]
    var s_len: List[Float32]
    var s_tlen: List[Float32]
    var s_grads: List[Float32]
    var s_dims: List[Int]
    var s_sample: List[Int]
    # lane seq-dtypes: the model's dtype (MEMBER_F32 0: every path above, as before; MEMBER_F64 1 / SEQ_DTYPE_F16 6:
    # `to(dtype=)`'s float64 / float16 model, sequence/seq_wide.mojo) and that model's buffers in its dtype (the
    # float32 lists above then hold nothing but the curve and the training-state words a checkpoint writes)
    var wide: Int
    var w_params: List[UInt8]
    var w_moment: List[UInt8]
    var w_variance: List[UInt8]
    var w_curve: List[Float64]
    # lane seq-dtypes2: a wide model's third optimizer buffer (centered rmsprop's momentum)
    var w_third: List[UInt8]
    var w_grads: List[UInt8]
    # lane audit-wide: the wide training session's token (sequence/seq_wide.mojo, the session store's module note; 0:
    # none: while one is held the w_* buffers are stale and every other operation settles first, `_wide_settle`), and
    # the kept plan and compile words of the kept program (rebuilt with it: `_changed`, `_program`, `_wide_convert`
    # clear the marks; a wide call parsed the program and resolved the parameter groups' layout every call before)
    var w_session: Int
    var w_session_n: Int
    var w_session_dirty: Bool  # a step wrote the session (else the slot's arrays still hold its words)
    var w_plan: WidePlan
    var w_plan_ok: Bool
    var w_cfg: WideConfig
    var w_cfg_ok: Bool

    def __init__(out self):
        self.fitted = False
        self.desc = SeqDesc()
        self.compiled = List[Float64]()
        self.lm_dims = List[Int]()
        self.groups = List[Float64]()
        self.pg_layers = List[List[Int]]()
        self.pg_names = List[List[String]]()
        self.pg_no_decay = List[String]()
        self.pg_words = List[Float64]()
        self.has_params = False
        self.training = True
        self.bn_base = List[Int]()
        self.bn_shift = 0
        self.params = List[Float32]()
        self.moment = List[Float32]()
        self.variance = List[Float32]()
        self.third = List[Float32]()
        self.fit_state = List[Int64]()
        self.curve = List[Float32]()
        self.n_iter = 0
        self.epochs_run = 0
        self.best_epoch = -1
        self.val_curve = List[Float32]()
        self.n_features = 0
        self.n_outputs = 0
        self.sample = List[Int]()
        self.ranked = False
        self.fit_loss = -1
        self.target = 0
        self.batch = 32
        self.shuffle = True
        self.y_1d = False
        self.imported = False
        self.classes = List[UInt8]()
        self.class_dtype = MEMBER_I64
        self.class_count = 0
        self.loop = List[Int64]()
        self.loop_ms = List[Float64]()
        self.scalars = List[Float64]()
        self.layer_words = List[Float64]()
        self.amp_out = List[Float64]()
        self.fit_form = List[Float64]()
        self.declared_words = List[Float64]()
        self.declared_texts = List[UInt8]()
        self.token = 0
        self.named = False
        self.session_token = 0
        self.session_count = 0
        self.session_devices = List[Int]()
        self.session_shards = 0
        self.prog_ok = False
        self.prog_width = 0
        self.prog_ranked = False
        self.prog_sample = List[Int]()
        self.prog = List[Int]()
        self.prog_scal = List[Float64]()
        self.fit_scal = List[Float64]()
        self.prog_params = 0
        self.prog_outputs = 0
        self.s_words = List[Int]()
        self.s_ip = List[Int]()
        self.s_addr = List[Int]()
        self.s_src = List[CastIn]()
        self.s_loss = List[Float32]()
        self.s_y = List[Float32]()
        self.s_len = List[Float32]()
        self.s_tlen = List[Float32]()
        self.s_grads = List[Float32]()
        self.s_dims = List[Int]()
        self.s_sample = List[Int]()
        self.wide = MEMBER_F32
        self.w_params = List[UInt8]()
        self.w_moment = List[UInt8]()
        self.w_variance = List[UInt8]()
        self.w_curve = List[Float64]()
        self.w_third = List[UInt8]()
        self.w_grads = List[UInt8]()
        self.w_session = 0
        self.w_session_n = 0
        self.w_session_dirty = False
        self.w_plan = WidePlan()
        self.w_plan_ok = False
        self.w_cfg = WideConfig()
        self.w_cfg_ok = False


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# SeqMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock, `_release_state`). V7: the store became MemberStoreTable[SeqMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V2 (leftovers3): lm_dims; V3 (lane mixed-precision): amp_out; V4 (merge with lane seq-dtypes): the wide model's
# fields as well; V5 (lane audit-wide): the wide session's token and the kept wide plan and compile words (a slot
# layout change takes a new name and version together); V6 (rt4r2-walk): fit_form; V8 (lane w677, S6; audit w677a: bn_shift): bn_base, and the
# description's records' module / path / suffix (autograd/sequential_describe.mojo SeqLayer); with them the layout
# changes lanes w640 / w640b made without a bump (SeqDesc's declared / layout / layout_by, the slot's training word)
# V10 (lane w995): the kept wide plan's clip table
# V11 (lane w1131): the kept wide plan's random streams (`WidePlan.draw`, and its description's `ModelSpec.draws`)
# V12 (2026-12-30): the slot layout moved again with the neural-stack cleanup (lane w1134 removed
# fields only the old package's doors read) joined to the optimizer merge's layout.
comptime _STORE = MemberStore[SeqMemberSlot, "MojolearnSequentialMemberStoreV13", 13, "Sequential", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[SeqMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var desc: SeqDesc) raises -> Int:
    """A new state holding the description (built here, outside the store's lock; every other field starts as a new
    model's, the program cache included)."""
    var state = SeqMemberSlot()
    state.desc = desc^
    return _STORE.mint(state^)


def _release_state(handle: Int, address: Int) raises:
    """FREE of a state; `address` is the caller's lookup of `handle` (`_STORE.lookup`, never a second one here). A
    named model's death is posted to the resident words FIRST, while the state is still live, so its address (the
    owner word) cannot be reused by a new state before the post (the old `_lookup(handle, True)` posted it under the
    store's lock for the same reason); then the state comes back from the store (refused as a lookup refuses) and
    its description, fitted buffers and kept lists are freed after the unlock. Once per free."""
    if _SlotP(unsafe_from_address=address)[].named:
        seq_resident_owner_died(address)
    _ = _STORE.release(handle)


def _entry(call: _CallP) -> XseqNeuralEntry:
    return XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word)


def _entry_of(route: DeviceRoute) -> XseqNeuralEntry:
    return XseqNeuralEntry(route.entry.call, route.entry.word)


# ---------------------------------------------------------------------------------------------------------------
# the inputs (the door's x snapshot / sequential_descriptor: a CastIn of the caller's array as it is)


def _cast_in(view: MemberMatrix, what: String) raises -> CastIn:
    """The caller's row-major host view as a CastIn (no copy: the model entry reads it in place)."""
    if view.home != MEMBER_HOME_HOST:
        raise Error("TypeError: a Sequential member reads " + what + " as a host array")
    var kind_size = seq_cast_kind(view.dtype & 255)
    var item = kind_size[1]
    var first = view.data + view.offset * view.stride * item
    return CastIn(first, kind_size[0], item, view.rows, view.cols, view.stride * item, item)


def _dims_into(view: MemberMatrix, mut dims: List[Int]):
    """X's shape (n first) into a kept list: a rank-3 X (x.steps > 1) is n x steps x (cols / steps)."""
    dims.clear()
    dims.append(view.rows)
    if view.steps > 1:
        dims.append(view.steps)
        dims.append(view.cols // view.steps)
    else:
        dims.append(view.cols)


def _time_major_x(slot: _SlotP, rank3: Bool) -> Bool:
    """Whether X is read as (length, batch, ...) (lane w640b: PyTorch's batch_first=False, the default of the model's
    sequence layers): a sequence X (rank 3 and more), or a rank-2 X of token ids when the model begins with an
    embedding. Two compares a call."""
    if not slot[].desc.time_major():
        return False
    return rank3 or (len(slot[].desc.layers) > 0 and slot[].desc.layers[0].code == SEQ_EMBEDDING)


def _x_block(slot: _SlotP, xa: SeqArray, mut extents: List[Int64]) -> SeqArray:
    """The tensor calls' X as the model reads it (lane w640b; forward, train_step, train_steps, loss_and_grads,
    evaluate): as given, or the (length, batch, ...) X of a batch_first=False model as the (batch, length, ...) array
    the model takes: its first two extents swapped into `extents` (the caller keeps it while the array is read) and
    its cast reading it transposed (`seq_array_cast_in` of a time-major array: a stepped view, core/cast_in.mojo
    CastIn.stepped; no copy and no pass of its own: the input cast's one launch moves it). Once per call."""
    if not xa.given() or xa.rank < 2 or not _time_major_x(slot, xa.rank >= 3):
        return xa
    extents.clear()
    for k in range(xa.rank):  # small-loop(the array's rank, at most 8)
        extents.append(Int64(xa.dim(k)))
    var first = extents[0]
    extents[0] = extents[1]
    extents[1] = first
    var v = xa
    v.extents = Int(extents.unsafe_ptr())
    v.time_major = True
    return v


def _classifying(loss: Int) -> Bool:
    """The door's classification losses (labels in, classes_ out)."""
    return (loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_BCE_WITH_LOGITS or loss == SEQ_LOSS_NLL
            or loss == SEQ_LOSS_MULTI_MARGIN)


def _seg(slot: _SlotP) -> Bool:
    """The door's `_segmentation_admitted`: compiled with dice / dice_ce, or (not compiled) a UNet builder's final
    convolution mark."""
    if len(slot[].compiled) == 0:
        var n = len(slot[].desc.layers)
        return n > 0 and slot[].desc.layers[n - 1].f == SEQ_UNET_OUTPUT_MARK
    var loss = Int(slot[].compiled[SEQ_C_LOSS])
    return loss == SEQ_LOSS_DICE or loss == SEQ_LOSS_DICE_CE


from core.member_call_words import member_option_span as _options


def _npy_num(dtype: Int) -> Int:
    """The NumPy dtype number of a MEMBER dtype (the checkpoint's classes_ descriptor)."""
    if dtype == MEMBER_F32:
        return _NPY_FLOAT32
    if dtype == MEMBER_F64:
        return _NPY_FLOAT64
    if dtype == MEMBER_I32:
        return _NPY_INT32
    if dtype == MEMBER_U8:
        return _NPY_UINT8
    if dtype == MEMBER_U32:
        return _NPY_UINT32
    if dtype == MEMBER_I8:
        return _NPY_INT8
    if dtype == SEQ_DTYPE_F16:
        return _NPY_HALF
    return _NPY_INT64


def _member_of_cast(kind: Int, size: Int) -> Int:
    """The MEMBER dtype of a checkpoint's class (CAST_KIND_*, item size): the door's `class_dtypes` table."""
    if kind == CAST_KIND_FLOAT:
        return MEMBER_F64 if size == 8 else (MEMBER_F32 if size == 4 else SEQ_DTYPE_F16)
    if kind == CAST_KIND_SIGNED:
        return MEMBER_I64 if size == 8 else (MEMBER_I32 if size == 4 else MEMBER_I8)
    if kind == CAST_KIND_UNSIGNED:
        return MEMBER_U32 if size == 4 else MEMBER_U8
    return MEMBER_U8  # bool


# ---------------------------------------------------------------------------------------------------------------
# THE PROGRAM CACHE (module note, Care)


def _changed(slot: _SlotP):
    """The layers or the compile words changed: the kept program, its counts and the fit's words are rebuilt at
    their next use."""
    slot[].prog_ok = False
    slot[].layer_words = List[Float64]()
    slot[].w_plan_ok = False  # lane audit-wide: the kept wide plan and compile words go with the program
    slot[].w_cfg_ok = False


def _fit_scalars_into(slot: _SlotP) raises:
    """The fit's float words (the door's `_sequential_fit_scalars`, :402-458) into the slot's kept list: the nine
    option floats, one per layer, the schedule's words, the training and loss words behind their marks when compile
    stored them, then the parameter-group words (a loaded checkpoint's, or a C compile's groups resolved here against
    the program's tensors: the door's `pgseq_door_words`, which it ran per fit or save call). Once per program
    rebuild."""
    if len(slot[].pg_words) > 0:
        var spec = parse_model(slot[].prog, model_float_words(slot[].prog_scal))
        var offsets = List[Int]()
        var layout = List[String]()
        model_layout(spec, offsets, layout)
        slot[].groups = pgseq_resolve(layout, slot[].pg_layers, slot[].pg_names, slot[].pg_no_decay, slot[].pg_words)
    ref c = slot[].compiled
    slot[].fit_scal.clear()
    if len(c) < SEQ_COMPILE_WORDS:
        return
    var head: List[Int] = [SEQ_C_LR, SEQ_C_F1, SEQ_C_F2, SEQ_C_EPS, SEQ_C_WD, SEQ_C_F7, SEQ_C_TOL, SEQ_C_GAMMA,
                           SEQ_C_SCALAR]
    for k in range(len(head)):  # small-loop(9: the option floats)
        slot[].fit_scal.append(c[head[k]])
    for k in range(len(slot[].prog_scal)):  # driver-loop: over the layers' scalars (model structure)
        slot[].fit_scal.append(slot[].prog_scal[k])
    for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
        slot[].fit_scal.append(c[SEQ_C_SCHED_ARGS + k])
    if c[SEQ_C_TRAIN] != 0.0:
        slot[].fit_scal.append(Float64(NN_TRAIN_MARK))
        for k in range(NN_TRAIN_WORDS - 1):  # small-loop(3: the training words)
            slot[].fit_scal.append(c[SEQ_C_TRAIN + 1 + k])
    if c[SEQ_C_LOSS_WORDS] != 0.0:
        slot[].fit_scal.append(Float64(NN_LOSS_MARK))
        for k in range(NN_LOSS_WORDS - 1):  # small-loop(3: the loss words)
            slot[].fit_scal.append(c[SEQ_C_LOSS_WORDS + 1 + k])
    # lane mixed-precision: compile's autocast and GradScaler words (autograd/amp_words.mojo NN_AMP_MARK), when stored
    var amp_at = seq_compile_amp_at(c)
    if amp_at >= 0:
        for k in range(NN_AMP_WORDS):  # small-loop(7: the mixed-precision words)
            slot[].fit_scal.append(c[amp_at + k])
    # lane w600a (S2): compile's per-class weights, the block as compile stored it (model_fit_setup reads it there)
    var cw_start = SEQ_COMPILE_WORDS + (NN_AMP_WORDS if amp_at >= 0 else 0)
    # (lane w854: then the milestones past the eighth, SEQ_MS_MARK's block)
    for k in range(cw_start, seq_compile_tail_end(c)):  # small-loop(the two blocks' words, once per program)
        slot[].fit_scal.append(c[k])
    for k in range(len(slot[].groups)):  # driver-loop: over a loaded model's group words (model structure)
        slot[].fit_scal.append(slot[].groups[k])


def _program(slot: _SlotP, width: Int, sample: List[Int], ranked: Bool, bare: Bool = False) raises:
    """The kept program for (width, ranked, sample): rebuilt (program, layer scalars, counts, the fit's float words)
    only when it is not the kept one. Per call: one compare of a few words when it is. `bare` (lane w716a): the caller
    only runs a model without any parameter forward; every other caller refuses one here, at the rebuild. Such a
    program is never the kept one, so the refusal needs no test on the kept path."""
    if (slot[].prog_ok and slot[].prog_width == width and slot[].prog_ranked == ranked
            and slot[].prog_sample == sample):
        return
    # lane w703e: the kept program is overwritten from here on, so it is none until it is whole: a refusal below (a
    # declared size, the layers' shapes, the parameter groups) left the refused input's program under the fitted one's
    # key, and the next predict ran it
    slot[].prog_ok = False
    seq_program(slot[].desc, width, sample, ranked, _seg(slot), slot[].prog, slot[].prog_scal)
    # lane w640 (S4): a declaration's input size the layers could not check when it was added (one length test for
    # every other model; once per program rebuild)
    seq_check_declared(slot[].desc, slot[].prog, slot[].prog_scal)
    var counts = model_counts_native(slot[].prog, slot[].prog_scal)
    slot[].prog_params = counts[0]
    slot[].prog_outputs = counts[1]
    slot[].w_plan_ok = False  # lane audit-wide: the kept wide plan and compile words are this program's
    slot[].w_cfg_ok = False
    if counts[0] == 0:
        if not bare:
            raise Error(MODEL_NO_PARAMETERS)
        return
    _fit_scalars_into(slot)
    slot[].prog_width = width
    slot[].prog_ranked = ranked
    slot[].prog_sample = sample.copy()
    slot[].prog_ok = True


def _parameterless(slot: _SlotP) -> Bool:
    """Whether the model has layers and none of them holds a parameter (torch: `list(model.parameters()) == []`), from
    the description alone, whatever the input's size. Asked by configure, state_dict and load_state_dict, and by a
    forward of a model never fitted or loaded: once per call, up to the first layer that holds one."""
    for i in range(len(slot[].desc.layers)):  # driver-loop: over the layers (model structure)
        if len(_layer_tensor_names(slot[].desc.layers[i])) > 0:
            return False
    return len(slot[].desc.layers) > 0


@always_inline
def _no_tensors(slot: _SlotP) -> Bool:
    """Whether state_dict() of the model has no entries, as torch's: a model without layers (nn.Sequential()) or
    without any parameter (`_parameterless`). Once per state_dict or load_state_dict call (lane w720: an empty model's
    was refused)."""
    return len(slot[].desc.layers) == 0 or _parameterless(slot)


def _not_fitted(slot: _SlotP) -> Error:
    """predict's refusal of a model without parameters of its own: one that can be fitted, or one that has none to fit
    (lane w716a). On that refusal's path only."""
    if _no_tensors(slot):
        return Error("NotFittedError: this Sequential has no parameters to fit: call forward(X), which answers its "
            + "output")
    return Error("NotFittedError: call fit before predict")


@always_inline
def _params_held(held: Int, n_params: Int) raises:
    """The model's own `held` parameters are read (a warm fit writes them too) by the program's count. Lane w703e: a
    layer added after a fit or a load_state_dict changes that count, and a predict, a forward or a warm fit went past
    the held words. One compare."""
    if held != n_params:
        raise Error("ValueError: params_ does not hold this model's " + String(n_params) + " parameters")


def _fitted_program(slot: _SlotP) raises:
    """The kept program of the fitted model (its features and sample shape), and its parameters' count checked
    (`_params_held`; a float64 / float16 model's are its held session's, else w_params'). Once per public call."""
    _program(slot, 0 if slot[].ranked else slot[].n_features, slot[].sample, slot[].ranked)
    if slot[].wide == MEMBER_F32:
        _params_held(len(slot[].params), slot[].prog_params)
    elif slot[].w_session != 0:
        _params_held(slot[].w_session_n, slot[].prog_params)
    else:
        _params_held(len(slot[].w_params) // wide_item(slot[].wide), slot[].prog_params)


# ---------------------------------------------------------------------------------------------------------------
# THE TRAINING SESSION (module note; the door's `_session_end`, `sequential_session_settle`)


def _session_end(slot: _SlotP, entry: XseqNeuralEntry, write: Bool) raises:
    """End the slot's training session: with `write`, its parameters and optimizer buffers go into the slot's arrays
    first (STEP_PART_SETTLE: one download of the four buffers), else they are dropped (STEP_PART_DROP)."""
    var token = slot[].session_token
    var count = slot[].session_count
    slot[].session_token = 0
    slot[].session_count = 0
    slot[].session_devices.clear()  # lane driver-gaps: the session's plan goes with it (the store frees its state)
    slot[].session_shards = 0
    # lane w605: the parameters settle whenever params_ has the session's length; the optimizer buffers only when the
    # model has them (a session a bound optimizer opened on a model never fitted or stepped by train_step holds zero
    # buffers there: nothing of them is the model's, and the store skips a 0 address). Before w605 a session always
    # came from train_step, whose PACK makes all three of one length, so its settle is unchanged
    var settle = write and len(slot[].params) == count
    var addresses: List[Int] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    if settle:
        addresses[2] = Int(slot[].params.unsafe_ptr())
        if len(slot[].moment) == count and len(slot[].variance) == count:
            addresses[4] = Int(slot[].moment.unsafe_ptr())
            addresses[5] = Int(slot[].variance.unsafe_ptr())
        if len(slot[].fit_state) == FIT_STATE_WORDS:
            # amp-fix: the training state, where the store writes the scaler's words the session kept on the device
            # (sequence/model_train_session_device.mojo `_amp_settle`; nothing for a model without the scaler)
            addresses[6] = Int(slot[].fit_state.unsafe_ptr())
    var options: List[Int] = [Int(slot), token, count, 1 if settle else 0, FIT_SESSION_MARK,
                              STEP_PART_SETTLE if settle else STEP_PART_DROP, FIT_STEP_MARK]
    if settle and len(slot[].third) == count:
        addresses.append(Int(slot[].third.unsafe_ptr()))
        options.append(FIT_STATE3_MARK)
    var sources: List[CastIn] = [CastIn.f32_c(0, 1, 1), CastIn.f32_c(0, 1, 1)]
    var words = List[Int]()
    model_descriptor_words_into(words, List[Int](), options, sources)
    _ = xseq_neural_run_call(entry, MODEL_FIT, addresses, words, List[Float64]())
    _ = slot[].params.unsafe_ptr()
    _ = slot[].third.unsafe_ptr()
    _ = slot[].fit_state.unsafe_ptr()
    if settle:
        slot[].token = seq_resident_token()  # params_ was written: the predict's kept blocks are never read again


@always_inline
def _settle(slot: _SlotP, entry: XseqNeuralEntry) raises:
    """Every operation but the steps settles first (module note): one compare when no session is held."""
    if slot[].session_token != 0:
        _session_end(slot, entry, True)


# ---------------------------------------------------------------------------------------------------------------
# the graph of fit(graph=) / predict(graph=) (bindings/sequential_graph_unpack.mojo `sequential_graph`)


struct _Graph(Movable):
    var given: Bool
    var edges: List[Int32]
    var weights: List[Float32]
    var has_weights: Bool
    var nodes: Int
    var count: Int

    def __init__(out self):
        self.given = False
        self.edges = List[Int32](length=2, fill=Int32(0))
        self.weights = List[Float32]()
        self.has_weights = False
        self.nodes = 0
        self.count = 0

    def append_to(self, mut addresses: List[Int], mut options: List[Int]):
        """The request's graph words, after every other mark (MODEL_GRAPH_MARK); nothing without a graph."""
        if not self.given:
            return
        addresses.append(Int(self.edges.unsafe_ptr()))
        addresses.append(Int(self.weights.unsafe_ptr()) if self.has_weights else 0)
        options.append(self.nodes)
        options.append(self.count)
        options.append(MODEL_GRAPH_MARK)


def _graph(edges: SeqArray, weights: SeqArray, sample: List[Int], ranked: Bool) raises -> _Graph:
    """Admit `graph=` (the door's, in its order and words) against the model's sample shape ((nodes, channels))."""
    var g = _Graph()
    if not edges.given():
        if weights.given():
            raise Error("ValueError: graph must be edge_index or (edge_index, edge_weight)")
        return g^
    if not ranked or len(sample) != 2:
        raise Error("ValueError: graph= needs samples of shape (nodes, channels): give X as (1, nodes, channels)")
    var nodes = sample[0]
    if edges.rank != 2:
        raise Error("ValueError: graph: edge_index must have 2 axes, got rank " + String(edges.rank))
    if edges.dim(0) != 2:
        raise Error("ValueError: graph: edge_index must have shape (2, E), got (" + String(edges.dim(0)) + ", "
            + String(edges.dim(1)) + ")")
    var e = edges.dim(1)
    if e > _MAX_EDGES:
        raise Error("ValueError: graph: edge_index has more than 2**29 edges")
    seq_array_i32_into(edges, g.edges, "edge_index")
    for k in range(2 * e):  # admission: every index checked once (as the door checks them)
        var v = Int(g.edges[k])
        if v < 0 or v >= nodes:
            raise Error("ValueError: graph: edge " + String(k % e) + " names node " + String(v) + "; the samples have "
                + String(nodes) + " nodes")
    if e == 0:
        g.edges = List[Int32](length=2, fill=Int32(0))  # a one-word pad, never read
    if weights.given():
        if weights.rank != 1:
            raise Error("ValueError: graph: edge_weight must have 1 axes, got rank " + String(weights.rank))
        if weights.dim(0) != e:
            raise Error("ValueError: graph: edge_weight has " + String(weights.dim(0)) + " entries; edge_index has "
                + String(e) + " edges")
        seq_array_f32_into(weights, g.weights, "edge_weight")
        g.has_weights = True
    g.nodes = nodes
    g.count = e
    g.given = True
    return g^


def _lengths_into(a: SeqArray, n: Int, mut dst: List[Float32], name: String) raises -> Int:
    """The door's `_sequential_lengths`: None (0), else one C-ordered float32 vector of n values (the one admission
    cast) in the caller's kept list; its address. The values are checked by the entry (model_lengths_check). One of
    a fit's that a session lent in a slot (lane w1183; core/member_keyword_slot.mojo): the slot's word, below 0, which the entry
    reads there; target_lengths are checked there by it too, sequences' lengths by `_lengths_refuse_there`."""
    if not a.given():
        return 0
    if a.rank != 1 or a.dim(0) != n:
        raise Error("ValueError: " + name + " must be a vector of one length per sample (" + String(n) + ")")
    if a.data < 0:
        return a.data
    seq_array_f32_into(a, dst, name)
    return Int(dst.unsafe_ptr())


def _lengths_refuse_there(slot: _SlotP, call: _CallP, lengths: Int, n: Int, operation: String) raises:
    """autograd/model.mojo `model_lengths_check` of `n` sequences' lengths that lie in the slot the word `lengths` names
    (lane w1198), in its words, before the fit reads them there. One flag comes home; nothing for host lengths."""
    if lengths >= 0:
        return
    var steps = model_sequence_steps(parse_model(slot[].prog, model_float_words(slot[].prog_scal)), operation)
    if steps == 0:
        raise Error("ValueError: " + operation + ": lengths apply to the recurrent layers (rnn, lstm, gru); this "
                    + "model has none")
    member_lengths_check(call[].route, lengths, n, steps, operation, True)


# ---------------------------------------------------------------------------------------------------------------
# the methods


def _transform(slot: _SlotP, call: _CallP) raises:
    """A layer method, compile, add or layers (module note); an admit method goes to `_admit`."""
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(_NAME, MEMBER_OP_TRANSFORM)
    if (call[].flags & MEMBER_VALUES_GIVEN) != 0:
        _admit(slot, call)
        return
    var query = call[].block
    # (lane w605: LIVE_QUERY is routed by `_sequential_member` before the settle; the compare that was here could no
    # longer be reached and is gone)
    var o = _options(call)
    var words = List[Float64](capacity=o[1])
    if o[1] > 0:
        var src = _F64P(unsafe_from_address=o[0])
        for k in range(o[1]):  # small-loop(the method's option words)
            words.append(src[unsafe_offset=k])
    if ((query >= 0 and query < SEQ_QUERY_LAYERS_END) or query == SEQ_QUERY_ADD or query == SEQ_QUERY_QUADRATIC_PROGRAM
            or query == SEQ_QUERY_EQUILIBRIUM or query == SEQ_QUERY_SPECTRAL_CONV2D or query == SEQ_QUERY_SPECTRAL_CONV3D):
        if len(words) == 0:
            var code = seq_query_bare_code(query)
            if code < 0:
                raise Error("RuntimeError: mojolearn core: Sequential layer method " + String(query)
                    + " packed no words")
            _ = seq_append(slot[].desc, code, 0, 0, 0.0, List[Int](length=6, fill=0))
        else:
            seq_add_module(slot[].desc, words)  # lane w677: the layer's records are one module (state_dict's index)
        _changed(slot)
        return
    if query == SEQ_QUERY_LAYERS:
        # `layers`: its RESULT is the export block _BLOCK_LAYERS, read right after this call
        _layers_words(slot)
        return
    if query == _Q_TRAIN_MODE or query == _Q_EVAL_MODE:
        # lane w640 (S6): PyTorch's train(mode=True) / eval(): the mode `forward` reads (one Bool; train's mode is its
        # one option word); nothing else of the model changes
        slot[].training = query == _Q_TRAIN_MODE and (len(words) == 0 or words[0] != 0.0)
        return
    if query == SEQ_QUERY_COMPILE:
        if len(words) < SEQ_COMPILE_WORDS:
            raise Error("RuntimeError: mojolearn core: Sequential.configure packed " + String(len(words))
                + " words, not " + String(SEQ_COMPILE_WORDS))
        # lane w716a: layers that hold no parameter leave the optimizer nothing to train (torch's optimizer refuses an
        # empty parameter list); a model without layers yet may be configured first and built after
        if _parameterless(slot):
            raise Error("ValueError: Sequential.configure: " + MODEL_NO_PARAMETERS)
        # lane nn2b2: compile(param_groups=, no_decay=): the groups the compile hook stored after the compile words
        # (autograd/sequential_compile_admit.mojo SEQ_PG_MARK), decoded once here; resolved against the program's
        # tensors once per program rebuild (`_fit_scalars_into`), never per step
        seq_compile_groups_decode(words, slot[].pg_layers, slot[].pg_names, slot[].pg_no_decay, slot[].pg_words)
        # lane rt3 (smoke a81d6963ca mixed_precision: grad_scaler_state_ "no attribute" after a scaled fit, every
        # optimizer): the stored words keep compile's mixed-precision words, which follow SEQ_COMPILE_WORDS and come
        # before the groups' (autograd/sequential_compile_admit.mojo `seq_compile_amp_at`, `seq_compile_groups_decode`
        # base); the resize to SEQ_COMPILE_WORDS dropped them, so `_fit_scalars_into` gave the fit no AMP words (the
        # fit ran unscaled) and the attribute and the checkpoint saw no scaler
        # (lane w600a, S2: and the per-class weights after them, `seq_compile_tail_end`)
        var kept_words = seq_compile_tail_end(words)
        words.resize(kept_words, 0.0)
        slot[].compiled = words^
        slot[].groups = List[Float64]()
        _changed(slot)
        return
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: Sequential has no method query " + String(query))


# ---------------------------------------------------------------- fit


def _fit(slot: _SlotP, call: _CallP) raises:
    """The door's `sequential_fit` (array form) and `sequential_fit_source` (source=), in their order and words."""
    var o = _options(call)
    if o[1] < _FIT_WORDS:
        raise Error("RuntimeError: mojolearn core: Sequential.fit packed " + String(o[1]) + " option words, not "
            + String(_FIT_WORDS))
    var w = _F64P(unsafe_from_address=o[0])
    var lengths_a = seq_array(call, _FA_LENGTHS)
    var tlen_a = seq_array(call, _FA_TARGET_LENGTHS)
    var graph_a = seq_array(call, _FA_GRAPH)
    var graph_w = seq_array(call, _FA_GRAPH_WEIGHT)
    var vcount = call[].array_count - _FA_VALIDATION if call[].array_count > _FA_VALIDATION else 0
    var plan_words = _fit_plan_words(call)  # lane dist-train: once a fit
    if w[unsafe_offset=_FW_SOURCE] != 0.0:
        if graph_a.given():
            raise Error("TypeError: Sequential.fit(source=) takes no graph")
        # lane driver-gaps (2026-12-08): a source fit takes devices and logical_shards (each batch the source gives
        # split into the array fit's logical shards); its position is the source's, so a periodic checkpoint stays
        # the array fit's (save after a call with steps= keeps the source's position)
        if plan_words.every > 0:
            raise Error("ValueError: Sequential.fit(source=) stops at a batch with steps= and keeps the source's "
                + "position in save; checkpoint_every applies to a fit on arrays")
        _fit_source(slot, call, w, lengths_a, tlen_a, vcount, plan_words)
        return
    if len(slot[].desc.layers) == 0:
        raise Error("ValueError: add at least one layer before fit")
    if len(slot[].compiled) == 0:
        raise Error("ValueError: call configure before fit")
    if vcount != 0:
        if vcount == 3 and not lengths_a.given():
            raise Error("ValueError: validation_data=(X, y, lengths) needs the training lengths (fit(..., lengths=))")
        if vcount == 2 and lengths_a.given():
            raise Error("ValueError: with lengths, validation_data takes (X, y, lengths)")
    var restore_best = w[unsafe_offset=_FW_RESTORE_BEST] != 0.0
    if restore_best and vcount == 0:
        raise Error("ValueError: restore_best_weights requires validation_data")
    var resume = w[unsafe_offset=_FW_RESUME] != 0.0
    if resume and len(slot[].fit_state) == 0:
        raise Error("ValueError: resume=True continues an earlier fit: call fit (or Sequential.load of a model "
                    + "saved with its optimizer state) first")
    var batch = Int(w[unsafe_offset=_FW_BATCH]) if w[unsafe_offset=_FW_BATCH_GIVEN] != 0.0 else (slot[].batch if resume else 32)
    var shuffle = (w[unsafe_offset=_FW_SHUFFLE] != 0.0) if w[unsafe_offset=_FW_SHUFFLE_GIVEN] != 0.0 else (slot[].shuffle if resume else True)
    var epochs = Int(w[unsafe_offset=_FW_EPOCHS])
    if epochs < 1 or batch < 1:
        raise Error("ValueError: epochs and batch_size must be >= 1")
    var seed_lo = Int(w[unsafe_offset=_FW_SEED])
    var seed_hi = Int(w[unsafe_offset=_FW_SEED + 1])
    ref x = call[].x
    if x.data == 0:
        raise Error("ValueError: X must have shape (n_samples, ...) with 2 to 8 dimensions")
    var xd = _cast_in(x, "X")
    var n = x.rows
    var d = x.cols
    if resume and d != slot[].n_features:
        raise Error("ValueError: X has a different feature count from the fitted model")
    _dims_into(x, slot[].s_dims)
    var sample = List[Int]()
    var ranked = _fit_sample(slot, resume, slot[].s_dims, sample)
    if resume and (ranked != slot[].ranked or sample != slot[].sample):
        raise Error("ValueError: resume=True takes inputs of the shape the model was fitted on")
    var warm = not resume and slot[].imported
    if warm and (d != slot[].n_features or ranked != slot[].ranked or sample != slot[].sample):
        raise Error("ValueError: X has a different feature count or sample shape from the imported weights")
    _program(slot, 0 if ranked else d, sample, ranked)
    var n_params = slot[].prog_params
    if warm:
        _params_held(len(slot[].params), n_params)
    var n_out = slot[].prog_outputs
    ref c = slot[].compiled
    var loss = Int(c[SEQ_C_LOSS])
    # the targets (the door's `sequential_targets`, :84-122)
    ref y = call[].y
    if not y.given():
        raise Error("TypeError: Sequential.fit() missing 1 required positional argument: 'y'")
    var classification = _classifying(loss)
    var yd = _cast_in(y, "y")
    if y.rows != n or (classification and y.cols != 1):
        raise Error("ValueError: y must hold one target row per input sample")
    var target = 0
    var classes = List[UInt8]()
    var class_dtype = y.dtype & 255
    var y_1d = False
    var ctc_y = List[Float32]()
    if loss == SEQ_LOSS_CTC and y.data < 0:
        pass  # (lane w1183: in a slot, float32 or int32: cast, checked and packed there, autograd/model.mojo)
    elif loss == SEQ_LOSS_CTC:
        # ctc's label sequences: one C-ordered float32 copy (the door's one admission cast)
        ctc_y.resize(y.rows * y.cols, Float32(0))
        for r in range(y.rows):  # admission: the door's one cast copy of the label sequences
            for j in range(y.cols):  # admission: the door's one cast copy of the label sequences
                ctc_y[r * y.cols + j] = _cast_read(yd, r, j)
        yd = CastIn.f32_c(Int(ctc_y.unsafe_ptr()), y.rows, y.cols)
    elif loss != SEQ_LOSS_TOKEN_CROSS_ENTROPY:
        if classification:
            target = 2 if loss == SEQ_LOSS_BCE_WITH_LOGITS else 1
            classes = List[UInt8](length=n * yd.itemsize, fill=0)
        else:
            # leftovers3 (nn2a2 doubt): option word 16 is y's rank as the adapter filled it (fit's y_ndim); 0 (none
            # given: a C caller) keeps the one-column rule
            var y_ndim = Int(w[unsafe_offset=_FW_Y_NDIM]) if o[1] > _FW_Y_NDIM else 0
            y_1d = (y_ndim == 1) if y_ndim > 0 else (y.cols == 1)
            if y.cols != n_out:
                raise Error("ValueError: y has " + String(y.cols) + " outputs but the model has " + String(n_out))
    # the fit's buffers (the door's `_sequential_fit_buffers`, :373-399)
    var keeps = nn_opt_keeps_third(Int(c[SEQ_C_OPT]), Int(c[SEQ_C_FLAGS]))
    var params = List[Float32]()
    var moment = List[Float32]()
    var variance = List[Float32]()
    var fit_state = List[Int64]()
    var third = List[Float32]()
    var curve: List[Float32]
    var previous = 0
    if resume:
        # the fitted buffers are continued in place, as the door's resume reads and writes params_ and the optimizer
        # state of the model. Lane w703d: they stay in the slot until the entry has returned (`_fit_own`); they were
        # taken out here, so a refusal below (validation_data, lengths, graph) left the model without its parameters
        if keeps and len(slot[].third) != n_params:
            third = List[Float32](length=n_params, fill=0.0)  # none held: a new one, the slot's untouched
        curve = List[Float32](length=slot[].n_iter + epochs, fill=0.0)
        if len(slot[].curve) > 0:
            previous = Int(slot[].curve.unsafe_ptr())
    else:
        if not warm:  # (warm: load_state_dict's weights: the fit starts from them, in place)
            params = List[Float32](length=n_params, fill=0.0)
        moment = List[Float32](length=n_params, fill=0.0)
        variance = List[Float32](length=n_params, fill=0.0)
        fit_state = List[Int64](length=FIT_STATE_WORDS, fill=0)
        if keeps:
            third = List[Float32](length=n_params, fill=0.0)
        curve = List[Float32](length=epochs, fill=0.0)
    var params_at = Int(slot[].params.unsafe_ptr()) if resume or warm else Int(params.unsafe_ptr())
    var moment_at = Int(slot[].moment.unsafe_ptr()) if resume else Int(moment.unsafe_ptr())
    var variance_at = Int(slot[].variance.unsafe_ptr()) if resume else Int(variance.unsafe_ptr())
    var state_at = Int(slot[].fit_state.unsafe_ptr()) if resume else Int(fit_state.unsafe_ptr())
    var third_at = Int(slot[].third.unsafe_ptr()) if resume and len(third) == 0 else Int(third.unsafe_ptr())
    var ip: List[Int] = [n, loss + 256 * Int(c[SEQ_C_REDUCTION]), target, Int(c[SEQ_C_OPT]), Int(c[SEQ_C_FLAGS]),
                         Int(c[SEQ_C_SCHED]), Int(c[SEQ_C_STEP_SIZE]), batch, epochs, 1 if shuffle else 0, seed_lo,
                         seed_hi, Int(c[SEQ_C_NO_CHANGE]), 0 if resume or warm else 1, 1 if resume else 0]
    var addresses: List[Int] = [0, 0, params_at, Int(curve.unsafe_ptr()), moment_at, variance_at, state_at, previous]
    var sources: List[CastIn] = [xd, yd]
    # lengths, target lengths (the ninth and tenth addresses; with validation data the lengths follow the
    # validation addresses, the 14th and 15th)
    var lengths = List[Float32]()
    var lengths_at = _lengths_into(lengths_a, n, lengths, "lengths")
    _lengths_refuse_there(slot, call, lengths_at, n, "fit")
    if tlen_a.given() and vcount != 0:
        raise Error("ValueError: validation_data with target_lengths is not supported")
    var tlen = List[Float32]()
    var tlen_at = _lengths_into(tlen_a, n, tlen, "target_lengths")
    if lengths_at != 0 and vcount == 0:
        addresses.append(lengths_at)
    if tlen_at != 0:
        if lengths_at == 0:
            addresses.append(0)
        addresses.append(tlen_at)
    # validation_data (the door :248-283)
    var val_curve = List[Float32]()
    var val_info = List[Int64]()
    var val_lengths = List[Float32]()
    if vcount != 0:
        if vcount != 2 and vcount != 3:
            raise Error("ValueError: validation_data must be (X, y), or (X, y, lengths) with lengths")
        var va = seq_array(call, _FA_VALIDATION)
        var vb = seq_array(call, _FA_VALIDATION + 1)
        if va.rank < 2 or va.rank > 8:
            raise Error("ValueError: validation X must have shape (n_samples, ...) with 2 to 8 dimensions")
        var vxd = seq_array_cast_in(va, "validation X")
        var vdims = List[Int]()
        seq_array_dims_into(va, vdims)
        var vsample = List[Int]()
        var vranked = seq_sample_shape(slot[].desc, vdims, vsample)
        if vranked != ranked or vsample != sample or vxd.cols != d:
            raise Error("ValueError: validation inputs must have the training sample shape")
        var vrows = vxd.rows
        var vyd: CastIn
        if vb.rank < 1 or vb.rank > 2 or vb.dim(0) != vrows:
            if vb.rank > 2 and (loss == SEQ_LOSS_DICE or loss == SEQ_LOSS_DICE_CE) and vb.dim(0) == vrows:
                vyd = seq_array_cast_in(vb, "validation y")  # the dice masks as their (n, values) rows
            else:
                raise Error("ValueError: validation targets must match the validation rows")
        else:
            vyd = seq_array_cast_in(vb, "validation y")
        if target != 0 and vb.rank != 1:
            raise Error("ValueError: validation classification targets must be a vector")
        val_curve = List[Float32](length=epochs, fill=0.0)
        val_info = List[Int64](length=2, fill=0)
        sources.append(vxd)
        sources.append(vyd)
        if target != 0:
            # the classes buffer as allocated (n slots); the fit entry cuts the descriptor to the classes it found
            var item = yd.itemsize
            sources.append(CastIn(Int(classes.unsafe_ptr()), yd.kind, item, n, 1, item, item))
        else:
            sources.append(CastIn.f32_c(0, 1, 1))
        addresses.append(0)
        addresses.append(0)
        addresses.append(0)
        addresses.append(Int(val_curve.unsafe_ptr()))
        addresses.append(Int(val_info.unsafe_ptr()))
        if lengths_at != 0:
            var vl = seq_array(call, _FA_VALIDATION + 2)
            var vl_at = _lengths_into(vl, vrows, val_lengths, "validation lengths")
            _lengths_refuse_there(slot, call, vl_at, vrows, "fit (validation_data)")
            addresses.append(lengths_at)
            addresses.append(vl_at)
        ip.append(1 if restore_best else 0)
    var graph = _graph(graph_a, graph_w, sample, ranked)
    var loop = fit_loop_words()
    if keeps:
        addresses.append(third_at)
        ip.append(FIT_STATE3_MARK)
    addresses.append(Int(loop.unsafe_ptr()))
    ip.append(FIT_LOOP_MARK)
    graph.append_to(addresses, ip)
    # lane dist-train: THE FIT PLAN's words, the last mark (autograd/model_descriptor.mojo FIT_PLAN_MARK), and the
    # periodic checkpoint's writer words, made once a fit (the save words `_checkpoint` passes, from this fit's own)
    var hook = FitCheckpointHook()
    if plan_words.given():
        if plan_words.every > 0:
            hook.call.append(fit_checkpoint_write)
            hook.path = plan_words.path.copy()
            hook.prog = slot[].prog.copy()
            _save_words(slot, False, target, batch, shuffle, d, n_out, y_1d, 0, 0, hook.ip, hook.fp)
            hook.addrs = [params_at, moment_at, variance_at, state_at, Int(curve.unsafe_ptr())]
            if keeps:
                hook.addrs.append(third_at)
            if target != 0:
                # the classes buffer the label sort fills before the loop; its count is the dispatch's
                var item = member_dtype_bytes(class_dtype)
                hook.classes = [Int(classes.unsafe_ptr()), _npy_num(class_dtype), item, 0, 1, item, item]
        _plan_words_append(plan_words, ip)
        addresses.append(Int(Pointer(to=hook)) if plan_words.every > 0 else 0)
    var entry = _entry(call)
    var n_iter = 0
    var class_count = List[Int](length=1, fill=0)
    var words = List[Int]()
    if target != 0:
        model_descriptor_words_into(words, slot[].prog, ip, sources, Int(classes.unsafe_ptr()), n_out, target,
                                    Int(class_count.unsafe_ptr()))
        n_iter = xseq_neural_run_call(entry, MODEL_FIT_LABELS, addresses, words, slot[].fit_scal)
    else:
        model_descriptor_words_into(words, slot[].prog, ip, sources)
        n_iter = xseq_neural_run_call(entry, MODEL_FIT, addresses, words, slot[].fit_scal)
    _fit_own(slot, resume, warm, keeps, params, moment, variance, third, fit_state)
    # every buffer the entry read or wrote is named after the call (AGENTS.md part 6: a local is freed at its last
    # named use)
    _ = previous
    _ = third.unsafe_ptr()
    _ = loop.unsafe_ptr()
    _ = hook.written  # lane dist-train: read through its address by the fit's periods
    _ = classes.unsafe_ptr()
    _ = class_count.unsafe_ptr()
    _ = curve.unsafe_ptr()
    _ = params.unsafe_ptr()
    _ = moment.unsafe_ptr()
    _ = variance.unsafe_ptr()
    _ = fit_state.unsafe_ptr()
    _ = lengths.unsafe_ptr()
    _ = tlen.unsafe_ptr()
    _ = ctc_y.unsafe_ptr()
    _ = val_curve.unsafe_ptr()
    _ = val_info.unsafe_ptr()
    _ = val_lengths.unsafe_ptr()
    _ = graph.edges.unsafe_ptr()
    _ = graph.weights.unsafe_ptr()
    # the fitted fields (the door :342-370)
    if target != 0:
        var count = class_count[0]
        classes.resize(count * yd.itemsize, 0)
        slot[].class_count = count
        slot[].class_dtype = class_dtype
    else:
        slot[].class_count = 0
    if vcount != 0:
        slot[].epochs_run = Int(val_info[0])
        slot[].best_epoch = Int(val_info[1])
        val_curve.resize(slot[].epochs_run, Float32(0))
        slot[].val_curve = val_curve^
    else:
        slot[].epochs_run = n_iter
        slot[].best_epoch = -1
        slot[].val_curve = List[Float32]()
    if not resume:
        _bn_restart(slot, warm)  # lane w677: num_batches_tracked of the new training state (one compare a fit)
    _fitted(slot, params^, moment^, variance^, third^, fit_state^, curve^, n_iter, d, n_out, sample^, ranked, loss,
            target, batch, shuffle, y_1d)
    slot[].classes = classes^
    slot[].loop = loop^
    slot[].scalars = [Float64(n_iter), Float64(d), Float64(n_out), Float64(slot[].class_count),
                      Float64(slot[].epochs_run), Float64(slot[].best_epoch)]


struct _FitPlanWords(Movable):
    """Lane dist-train: fit's devices, logical shards and checkpoint period / path, as given (THE FIT PLAN)."""
    var devices: List[Int]
    var shards: Int
    var every: Int
    var path: String

    def __init__(out self):
        self.devices = List[Int]()
        self.shards = 0
        self.every = 0
        self.path = String("")

    def given(self) -> Bool:
        return len(self.devices) > 0 or self.every > 0


def _plan_words_append(plan_words: _FitPlanWords, mut ip: List[Int]):
    """THE FIT PLAN's option words (autograd/model_descriptor.mojo FIT_PLAN_MARK, the last mark): the devices, their
    count, the logical shards, the checkpoint period, the mark. One body for the array fit, the source fit and the
    steps (lane driver-gaps); the caller appends the checkpoint writer's address (or 0) to its addresses."""
    for k in range(len(plan_words.devices)):  # small-loop(the named devices, at most 64)
        ip.append(plan_words.devices[k])
    ip.append(len(plan_words.devices))
    ip.append(plan_words.shards)
    ip.append(plan_words.every)
    ip.append(FIT_PLAN_MARK)


def _fit_plan_words(call: _CallP) raises -> _FitPlanWords:
    """fit's devices (None, an int or a list of distinct device ids >= 0), logical_shards (None: the device count; an
    int >= the device count), checkpoint_every (None or a positive int: optimizer batches) and checkpoint_path (the
    file each period replaces), read once a fit from the call's finals; the words of Program.distribute's door
    (autograd/distributed_entries.mojo check_device_ids) where they apply."""
    return _plan_words_read(call, _FV_DEVICES, _FV_SHARDS, _FV_CK_EVERY, _FV_CK_PATH, "fit")


def _plan_words_read(call: _CallP, at_devices: Int, at_shards: Int, at_every: Int, at_path: Int,
                     who: String) raises -> _FitPlanWords:
    """THE FIT PLAN's words from the call's values at the given positions (lane driver-gaps: one body for fit and
    the steps; `at_every` < 0: the method takes no checkpoint words). When the devices value is None the call pays
    this one value-kind compare and the logical_shards one (a step on one device: two compares a call)."""
    var out = _FitPlanWords()
    var kind = seq_value_kind(call, at_devices)
    if kind == SCHEMA_VALUE_NONE:
        if not seq_value_none(call, at_shards):
            raise Error("ValueError: Sequential." + who + ": logical_shards applies with devices")
    elif kind == SCHEMA_VALUE_INT:
        out.devices.append(seq_value_int(call, at_devices, "devices", 0))
    elif kind == SCHEMA_VALUE_NUMBERS:
        var v = seq_value_at(call, at_devices)
        var n = len(v[].exact) if len(v[].exact) > 0 else len(v[].numbers)
        if n < 1:
            raise Error("ValueError: Sequential." + who + ": at least one physical device is required")
        if n > FIT_PLAN_MAX_DEVICES:
            raise Error("ValueError: Sequential." + who + ": at most " + String(FIT_PLAN_MAX_DEVICES) + " devices")
        for j in range(n):  # small-loop(the named devices, at most 64): admission, once a fit
            # lane core-asks (AC-4): INTEGERS (Julia's Vector{Int}) read exactly; NUMBERS (every other adapter) must be
            # integral and inside int64 (a non-integral or infinite number refused in the door's words)
            if len(v[].exact) > 0:
                out.devices.append(Int(v[].exact[j]))
                continue
            var x = v[].numbers[j]
            if not isfinite(x) or not (x > -9.2e18 and x < 9.2e18) or x != Float64(Int(x)):
                raise Error("TypeError: devices require an exact tuple or list of native integers")
            out.devices.append(Int(x))
    else:
        raise Error("TypeError: devices require an exact tuple or list of native integers")
    if len(out.devices) > 0:
        # a repeat is admitted on the thread of the verify's multi-driver check (core/device_plan.mojo THE
        # MULTI-DRIVER CHECK'S LOGICAL RANKS), as at the distributed program's own doors
        var logical = len(out.devices) > 1 and device_plan_logical() > 0
        for k in range(len(out.devices)):  # small-loop(the named devices): distinct ownership
            if out.devices[k] < 0:
                raise Error("ValueError: distributed program: negative physical device ID")
            for i in range(0 if logical else k):  # small-loop(preceding devices): reject aliasing
                if out.devices[i] == out.devices[k]:
                    raise Error("ValueError: distributed program: duplicate physical device ID")
        if not seq_value_none(call, at_shards):
            out.shards = seq_value_int(call, at_shards, "logical_shards", 1)
        else:
            out.shards = len(out.devices)
        if len(out.devices) > out.shards:
            raise Error("ValueError: distributed program requires 1 <= physical devices <= logical_shards")
    if at_every >= 0:
        if not seq_value_none(call, at_every):
            out.every = seq_value_int(call, at_every, "checkpoint_every", 1)
            if seq_value_kind(call, at_path) != SCHEMA_VALUE_TEXT:
                raise Error("ValueError: Sequential.fit: checkpoint_every needs checkpoint_path, the file each period "
                    + "replaces")
            out.path = seq_value_text(call, at_path, "checkpoint_path")
            if out.path.byte_length() == 0:
                raise Error("ValueError: path must be a non-empty path")
        elif not seq_value_none(call, at_path):
            raise Error("ValueError: Sequential.fit: checkpoint_path applies with checkpoint_every")
    return out^


def _cast_read(c: CastIn, r: Int, j: Int) -> Float32:
    """Element (r, j) of a host CastIn as float32 (an admission cast; its kind and item size)."""
    var at = c.addr + r * c.s0 + j * c.s1
    if c.kind == CAST_KIND_FLOAT:
        if c.itemsize == 4:
            return _F32P(unsafe_from_address=at)[unsafe_offset=0]
        if c.itemsize == 8:
            return Float32(_F64P(unsafe_from_address=at)[unsafe_offset=0])
        return Float32(bitcast[DType.float16](MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0]))
    if c.kind == CAST_KIND_SIGNED:
        if c.itemsize == 8:
            return Float32(_I64P(unsafe_from_address=at)[unsafe_offset=0])
        if c.itemsize == 4:
            return Float32(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
        if c.itemsize == 2:
            return Float32(MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
        return Float32(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
    if c.itemsize == 4:
        return Float32(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
    if c.itemsize == 8:
        return Float32(MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
    if c.itemsize == 2:
        return Float32(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
    return Float32(_U8P(unsafe_from_address=at)[unsafe_offset=0])


def _fit_sample(slot: _SlotP, resume: Bool, dims: List[Int], mut sample: List[Int]) raises -> Bool:
    """The sample shape of a fit's X (`seq_sample_shape`), with one rule for a resumed fit: a model with no
    input_shape and a fitted sample shape (a loaded checkpoint: "the file's sample shape", `_load_checkpoint_into`)
    given a MATRIX X of its fitted feature count takes that sample shape, as a model built with input_shape takes its
    own (Sequential.load(...).fit(X_flat, y, resume=True) was refused 'takes inputs of the shape the model
    was fitted on'). Once per fit: a few compares and the sample's copy."""
    if (resume and slot[].ranked and not slot[].desc.has_shape and len(dims) == 2 and len(slot[].sample) > 0
            and dims[1] == slot[].n_features):
        sample.clear()
        for k in range(len(slot[].sample)):  # small-loop(the sample's rank)
            sample.append(slot[].sample[k])
        return True
    return seq_sample_shape(slot[].desc, dims, sample)


def _fit_own(slot: _SlotP, resume: Bool, warm: Bool, keeps: Bool, mut params: List[Float32],
             mut moment: List[Float32], mut variance: List[Float32], mut third: List[Float32],
             mut fit_state: List[Int64]):
    """The slot's own buffers a returned fit continued in place (`resume`: all of them; `warm`: load_state_dict's
    weights) into the fit's names, no copy, for `_fitted` (lane w703d: after the entry, so any refusal before it, or
    its own, leaves them in the slot). Once per fit."""
    if resume or warm:
        swap(params, slot[].params)
    if resume:
        swap(moment, slot[].moment)
        swap(variance, slot[].variance)
        swap(fit_state, slot[].fit_state)
        if keeps and len(third) == 0:  # (else the slot held none of this size and the fit wrote its new one)
            swap(third, slot[].third)


def _fitted(slot: _SlotP, var params: List[Float32], var moment: List[Float32], var variance: List[Float32],
            var third: List[Float32], var fit_state: List[Int64], var curve: List[Float32], n_iter: Int, d: Int,
            n_out: Int, var sample: List[Int], ranked: Bool, loss: Int, target: Int, batch: Int, shuffle: Bool,
            y_1d: Bool) raises:
    """The fitted fields a fit writes (the door's PACK, :342-370)."""
    slot[].params = params^
    slot[].moment = moment^
    slot[].variance = variance^
    slot[].third = third^
    slot[].fit_state = fit_state^
    slot[].curve = curve^
    slot[].has_params = True
    slot[].n_iter = n_iter
    slot[].sample = sample^
    slot[].ranked = ranked
    slot[].n_features = d
    slot[].n_outputs = n_out
    slot[].fit_loss = loss
    slot[].target = target
    slot[].batch = batch
    slot[].shuffle = shuffle
    slot[].y_1d = y_1d
    slot[].imported = False
    # the resident block of the old weights is never read again: a new token names the new ones (the door's
    # sequential_resident_drop)
    slot[].token = seq_resident_token()
    slot[].fitted = True


def _fit_source(slot: _SlotP, call: _CallP, w: _F64P, lengths_a: SeqArray, tlen_a: SeqArray, vcount: Int,
                plan_words: _FitPlanWords) raises:
    """Sequential.fit(source=) (the door's `sequential_fit_source`, :461-695): one MODEL_FIT call carrying the
    address of the source NN1's BatchSource member keeps (FIT_SOURCE_MARK), validation at the end of every pass.
    Lane driver-gaps: `devices` / `logical_shards` (plan_words, read once by `_fit`) end the options with the fit
    plan's words (FIT_PLAN_MARK, the last mark), as the array fit's."""
    if len(slot[].desc.layers) == 0:
        raise Error("ValueError: add at least one layer before fit")
    if len(slot[].compiled) == 0:
        raise Error("ValueError: call configure before fit")
    if call[].x.data != 0 or call[].y.given():
        raise Error("TypeError: Sequential.fit(source=) takes no X or y: the source holds the records and their "
            + "targets")
    if w[unsafe_offset=_FW_BATCH_GIVEN] != 0.0 or w[unsafe_offset=_FW_SHUFFLE_GIVEN] != 0.0:
        raise Error("TypeError: Sequential.fit(source=) takes no batch_size or shuffle: they are the source's "
            + "(BatchSource(path, batch_size, shuffle=...))")
    if lengths_a.given() or tlen_a.given():
        raise Error("TypeError: Sequential.fit(source=) takes no lengths or target_lengths: the lengths are the "
            + "source's record lengths")
    var restore_best = w[unsafe_offset=_FW_RESTORE_BEST] != 0.0
    if restore_best and vcount == 0:
        raise Error("ValueError: restore_best_weights requires validation_data")
    var resume = w[unsafe_offset=_FW_RESUME] != 0.0
    if resume and len(slot[].fit_state) == 0:
        raise Error("ValueError: resume=True continues an earlier fit: call fit (or Sequential.load of a model "
                    + "saved with its optimizer state) first")
    var epochs = Int(w[unsafe_offset=_FW_EPOCHS])
    if epochs < 1:
        raise Error("ValueError: epochs must be >= 1")
    var max_steps = 0
    if w[unsafe_offset=_FW_STEPS_GIVEN] != 0.0:
        max_steps = Int(w[unsafe_offset=_FW_STEPS])
        if max_steps < 1:
            raise Error("ValueError: Sequential.fit steps must be a positive integer or None")
    var handle = Int(w[unsafe_offset=_FW_SOURCE + 3]) | (Int(w[unsafe_offset=_FW_SOURCE + 4]) << 32)
    var held = session_batch_source_open(handle, "Sequential.fit(source=)")
    var src = BatchSourcePtr(unsafe_from_address=held[1])
    # the door's spec check: inputs=('steps',), target='targets' (autograd/batch_source.mojo BS_FIELD_*)
    if len(src[].spec.inputs) != 1 or src[].spec.target == 0:
        raise Error("ValueError: Sequential.fit(source=) reads a BatchSource opened with inputs=('steps',) and "
            + "target='targets'")
    var n = src[].n
    var width = src[].width
    var longest = src[].max_len
    var dims: List[Int] = [n]
    if longest > 1:
        dims.append(longest)
    dims.append(width)
    var d = longest * width
    if resume and d != slot[].n_features:
        raise Error("ValueError: the source's records have a different feature count from the fitted model")
    var sample = List[Int]()
    var ranked = seq_sample_shape(slot[].desc, dims, sample)
    if resume and (ranked != slot[].ranked or sample != slot[].sample):
        raise Error("ValueError: resume=True takes records of the shape the model was fitted on")
    var warm = not resume and slot[].imported
    if warm and (d != slot[].n_features or ranked != slot[].ranked or sample != slot[].sample):
        raise Error("ValueError: the source's record shape differs from the imported weights' sample shape")
    _program(slot, 0 if ranked else d, sample, ranked)
    var n_params = slot[].prog_params
    if warm:
        _params_held(len(slot[].params), n_params)
    var n_out = slot[].prog_outputs
    ref c = slot[].compiled
    var loss = Int(c[SEQ_C_LOSS])
    var target = 0
    var n_classes = 0
    if loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_NLL or loss == SEQ_LOSS_MULTI_MARGIN:
        target = 1
        n_classes = n_out
    elif loss == SEQ_LOSS_BCE_WITH_LOGITS:
        target = 2
        n_classes = 2
    var keeps = nn_opt_keeps_third(Int(c[SEQ_C_OPT]), Int(c[SEQ_C_FLAGS]))
    var params = List[Float32]()
    var moment = List[Float32]()
    var variance = List[Float32]()
    var fit_state = List[Int64]()
    var third = List[Float32]()
    var curve: List[Float32]
    var previous = 0
    if resume:
        # in place, in the slot until the entry has returned (`_fit_own`, lane w703d: as `_fit`)
        if keeps and len(slot[].third) != n_params:
            third = List[Float32](length=n_params, fill=0.0)
        curve = List[Float32](length=slot[].n_iter + epochs, fill=0.0)
        if len(slot[].curve) > 0:
            previous = Int(slot[].curve.unsafe_ptr())
    else:
        if not warm:
            params = List[Float32](length=n_params, fill=0.0)
        moment = List[Float32](length=n_params, fill=0.0)
        variance = List[Float32](length=n_params, fill=0.0)
        fit_state = List[Int64](length=FIT_STATE_WORDS, fill=0)
        if keeps:
            third = List[Float32](length=n_params, fill=0.0)
        curve = List[Float32](length=epochs, fill=0.0)
    var params_at = Int(slot[].params.unsafe_ptr()) if resume or warm else Int(params.unsafe_ptr())
    var moment_at = Int(slot[].moment.unsafe_ptr()) if resume else Int(moment.unsafe_ptr())
    var variance_at = Int(slot[].variance.unsafe_ptr()) if resume else Int(variance.unsafe_ptr())
    var state_at = Int(slot[].fit_state.unsafe_ptr()) if resume else Int(fit_state.unsafe_ptr())
    var third_at = Int(slot[].third.unsafe_ptr()) if resume and len(third) == 0 else Int(third.unsafe_ptr())
    var seed_lo = Int(w[unsafe_offset=_FW_SEED])
    var seed_hi = Int(w[unsafe_offset=_FW_SEED + 1])
    var ip: List[Int] = [n, loss + 256 * Int(c[SEQ_C_REDUCTION]), target, Int(c[SEQ_C_OPT]), Int(c[SEQ_C_FLAGS]),
                         Int(c[SEQ_C_SCHED]), Int(c[SEQ_C_STEP_SIZE]), src[].spec.batch, epochs,
                         1 if src[].spec.shuffle else 0, seed_lo, seed_hi, Int(c[SEQ_C_NO_CHANGE]),
                         0 if resume or warm else 1, 1 if resume else 0]
    var addresses: List[Int] = [0, 0, params_at, Int(curve.unsafe_ptr()), moment_at, variance_at, state_at, previous]
    var sources: List[CastIn] = [CastIn.f32_c(0, 1, 1), CastIn.f32_c(0, 1, 1)]
    var val_curve = List[Float32]()
    var val_info = List[Int64]()
    var val_lengths = List[Float32]()
    var val_classes = List[Int64]()
    if vcount != 0:
        if vcount != 2 and vcount != 3:
            raise Error("ValueError: validation_data must be (X, y), or (X, y, lengths) for a model with recurrent "
                + "layers")
        var va = seq_array(call, _FA_VALIDATION)
        var vb = seq_array(call, _FA_VALIDATION + 1)
        if va.rank < 2 or va.rank > 8:
            raise Error("ValueError: validation X must have shape (n_samples, ...) with 2 to 8 dimensions")
        var vxd = seq_array_cast_in(va, "validation X")
        var vdims = List[Int]()
        seq_array_dims_into(va, vdims)
        var vsample = List[Int]()
        var vranked = seq_sample_shape(slot[].desc, vdims, vsample)
        if vranked != ranked or vsample != sample or vxd.cols != d:
            raise Error("ValueError: validation inputs must have the training sample shape (records padded to the "
                + "source's max_length)")
        var vrows = vxd.rows
        if (vb.rank < 1 or vb.rank > 2 or vb.dim(0) != vrows) and not (
                vb.rank > 2 and (loss == SEQ_LOSS_DICE or loss == SEQ_LOSS_DICE_CE) and vb.dim(0) == vrows):
            raise Error("ValueError: validation targets must match the validation rows")
        if target != 0 and vb.rank != 1:
            raise Error("ValueError: validation classification targets must be a vector")
        val_curve = List[Float32](length=epochs, fill=0.0)
        val_info = List[Int64](length=2, fill=0)
        sources.append(vxd)
        sources.append(seq_array_cast_in(vb, "validation y"))
        if target != 0:
            val_classes = List[Int64](length=n_classes, fill=0)
            for k in range(n_classes):  # small-loop(classes: the class labels)
                val_classes[k] = Int64(k)
            sources.append(CastIn(Int(val_classes.unsafe_ptr()), CAST_KIND_SIGNED, 8, n_classes, 1, 8, 8))
        else:
            sources.append(CastIn.f32_c(0, 1, 1))
        addresses.append(0)
        addresses.append(0)
        addresses.append(0)
        addresses.append(Int(val_curve.unsafe_ptr()))
        addresses.append(Int(val_info.unsafe_ptr()))
        if vcount == 3:
            var vl = seq_array(call, _FA_VALIDATION + 2)
            addresses.append(0)
            addresses.append(_lengths_into(vl, vrows, val_lengths, "validation lengths"))
        ip.append(1 if restore_best else 0)
    if keeps:
        addresses.append(third_at)
        ip.append(FIT_STATE3_MARK)
    var source_words = batch_source_fit_words(src, max_steps)
    for k in range(len(source_words)):  # small-loop(the source words)
        ip.append(source_words[k])
    ip.append(FIT_SOURCE_MARK)
    var position = List[Int64](length=2, fill=Int64(0))
    addresses.append(Int(position.unsafe_ptr()))
    var loop = fit_loop_words()
    addresses.append(Int(loop.unsafe_ptr()))
    ip.append(FIT_LOOP_MARK)
    if plan_words.given():
        # lane driver-gaps: THE FIT PLAN's words, the last mark (no checkpoint writer: `_fit` refused one)
        _plan_words_append(plan_words, ip)
        addresses.append(0)
    var words = List[Int]()
    model_descriptor_words_into(words, slot[].prog, ip, sources)
    var n_iter = xseq_neural_run_call(_entry(call), MODEL_FIT, addresses, words, slot[].fit_scal)
    _fit_own(slot, resume, warm, keeps, params, moment, variance, third, fit_state)
    _ = previous
    _ = third.unsafe_ptr()
    _ = loop.unsafe_ptr()
    _ = curve.unsafe_ptr()
    _ = params.unsafe_ptr()
    _ = moment.unsafe_ptr()
    _ = variance.unsafe_ptr()
    _ = fit_state.unsafe_ptr()
    _ = val_curve.unsafe_ptr()
    _ = val_lengths.unsafe_ptr()
    _ = val_classes.unsafe_ptr()
    session_batch_source_moved(held[0], Int(position[0]), Int(position[1]))
    if vcount != 0:
        slot[].epochs_run = Int(val_info[0])
        slot[].best_epoch = Int(val_info[1])
        val_curve.resize(slot[].epochs_run, Float32(0))
        slot[].val_curve = val_curve^
    else:
        slot[].epochs_run = n_iter
        slot[].best_epoch = -1
        slot[].val_curve = List[Float32]()
    if not resume:
        _bn_restart(slot, warm)  # lane w677: num_batches_tracked of the new training state (one compare a fit)
    _fitted(slot, params^, moment^, variance^, third^, fit_state^, curve^, n_iter, d, n_out, sample^, ranked, loss,
            target, src[].spec.batch, src[].spec.shuffle, target == 0 and n_out == 1)
    if n_classes > 0:
        # the source's class indices are the labels: classes_ = arange(classes)
        var labels = List[UInt8](length=8 * n_classes, fill=0)
        var lp = _I64P(unsafe_from_address=Int(labels.unsafe_ptr()))
        for k in range(n_classes):  # small-loop(classes: the class labels, PACK)
            lp[unsafe_offset=k] = Int64(k)
        slot[].classes = labels^
        slot[].class_dtype = MEMBER_I64
        slot[].class_count = n_classes
    else:
        slot[].class_count = 0
    slot[].loop = loop^
    slot[].scalars = [Float64(n_iter), Float64(d), Float64(n_out), Float64(slot[].class_count),
                      Float64(slot[].epochs_run), Float64(slot[].best_epoch)]


# ---------------------------------------------------------------- predict


def _resident_words(slot: _SlotP, mut options: List[Int], half: Bool):
    """The predict's resident weight block of the current parameters (module note): [owner, token, count, mark]."""
    if slot[].token == 0:
        try:
            slot[].token = seq_resident_token()
        except:
            return
    options.append(Int(slot))
    options.append(slot[].token)
    options.append(len(slot[].params))
    options.append(MODEL_RESIDENT_MARK if half else MODEL_RESIDENT_F32_MARK)
    slot[].named = True


def _sample_check(slot: _SlotP, dims: List[Int]) raises:
    """The door's forward checks of X's sample against the fitted model."""
    if not slot[].ranked and len(dims) != 2:
        raise Error("ValueError: X must be a 2-D array of shape (n_samples, n_features)")
    if slot[].ranked and len(dims) > 2:
        var same = len(dims) - 1 == len(slot[].sample)
        if same:
            for k in range(1, len(dims)):  # small-loop(the sample's rank)
                if dims[k] != slot[].sample[k - 1]:
                    same = False
        if not same:
            raise Error("ValueError: X samples have a different shape from the fitted model")


def _predict(slot: _SlotP, call: _CallP, proba: Bool) raises:
    """The door's `sequential_predict` / `sequential_forward` (:808-926; module note), its refusals in its order: the
    loss's (a model never fitted has none), then the fitted check, then X's."""
    var half = False
    var o = _options(call)
    if o[1] > 0:
        half = _F64P(unsafe_from_address=o[0])[unsafe_offset=0] != 0.0
    var loss = slot[].fit_loss if slot[].has_params else -1
    var classifier = _classifying(loss)
    var transform = 0
    var width = slot[].n_outputs
    var labels = False
    if proba:
        if loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_NLL:
            transform = 1
        elif loss == SEQ_LOSS_BCE_WITH_LOGITS:
            transform = 3
            width = 2
        else:
            raise Error("ValueError: predict_proba needs a model fitted with cross_entropy, nll or bce_with_logits")
    elif classifier:
        transform = 5 if loss == SEQ_LOSS_BCE_WITH_LOGITS else 4
        width = 1
        labels = True
    if not slot[].has_params:
        raise _not_fitted(slot)
    ref x = call[].x
    _dims_into(x, slot[].s_dims)
    _sample_check(slot, slot[].s_dims)
    if x.cols != slot[].n_features:
        raise Error("ValueError: X has a different feature count from the fitted model")
    var n = x.rows
    ref dst = call[].dst
    if dst.rows != n or (dst.cols != width and not (labels and dst.cols == 1)):
        raise Error("ValueError: the Sequential output buffer holds " + String(width) + " values per row of X")
    _fitted_program(slot)
    var lengths = List[Float32]()
    var lengths_at = _lengths_into(seq_array(call, 0), n, lengths, "lengths")
    _lengths_refuse_there(slot, call, lengths_at, n, "predict")
    var graph =_graph(seq_array(call, 1), seq_array(call, 2), slot[].sample, slot[].ranked)
    var sources: List[CastIn] = [_cast_in(x, "X")]
    var flag = OUT_AUTOCAST_F16 if half else 0
    var options: List[Int] = [n, 4096, transform + flag]
    var addresses: List[Int]
    if labels:
        if (dst.dtype & 255) != slot[].class_dtype and dst.data >= 0:  # (a hand-off slot: float labels, `_float_labels`)
            raise Error("TypeError: a Sequential classifier writes its labels in the dtype of classes_ (code "
                + String(slot[].class_dtype) + ")")
        addresses = [0, Int(slot[].params.unsafe_ptr()), Int(slot[].classes.unsafe_ptr()), dst.data]
        options.append(slot[].class_count)
        options.append(member_dtype_bytes(slot[].class_dtype))
    else:
        if (dst.dtype & 255) != MEMBER_F32:
            raise Error("TypeError: a Sequential member writes float32 outputs")
        addresses = [0, Int(slot[].params.unsafe_ptr()), dst.data]
    if lengths_at != 0:
        addresses.append(lengths_at)
    _resident_words(slot, options, half)
    graph.append_to(addresses, options)
    var words = List[Int]()
    model_descriptor_words_into(words, slot[].prog, options, sources)
    _ = xseq_neural_run_call(_entry(call), MODEL_PREDICT_LABELS if labels else MODEL_PREDICT, addresses, words,
                             slot[].prog_scal)
    _ = slot[].params.unsafe_ptr()
    _ = lengths.unsafe_ptr()
    _ = graph.edges.unsafe_ptr()
    _ = graph.weights.unsafe_ptr()


def _float_labels(slot: _SlotP) -> Bool:
    """Whether a fitted classifier's predict answers float labels (classes_ of float32 or float64): numbers, as OUTPUTS
    says, which the label gather leaves in a hand-off slot of float32 rows (autograd/cast_ops.mojo `gather_labels_device`,
    sequence/seq_wide.mojo `leave`). Labels of any other dtype are refused there (audit w1041a)."""
    return (slot[].has_params and _classifying(slot[].fit_loss)
            and (slot[].class_dtype == MEMBER_F32 or slot[].class_dtype == MEMBER_F64))


# ---------------------------------------------------------------- the steps (bindings/sequential_step_pack.mojo)


def _step_name(part: Int, stacked: Bool) -> String:
    if stacked:
        return "train_steps"
    if part == STEP_PART_GRADS:
        return "loss_and_grads"
    if part == STEP_PART_APPLY:
        return "apply_gradients"
    if part == STEP_PART_EVAL:
        return "evaluate"
    return "train_step"


def _asks_input_grad(slot: _SlotP, call: _CallP, part: Int, xa: SeqArray) raises -> Bool:
    """Whether loss_and_grads is asked for its input's gradient (lane w914), refused in words where the input has none in
    X's own layout. Once per call of loss_and_grads; one compare for every other step method."""
    if part != STEP_PART_GRADS or not seq_value_truthy(call, _SV_INPUT_GRAD):
        return False
    if len(slot[].desc.layers) > 0 and slot[].desc.layers[0].code == SEQ_EMBEDDING:
        raise Error("ValueError: Sequential.loss_and_grads: input_grad=True: the model's first layer is an embedding, whose "
            + "input is places in a table, which have no gradient")
    if _time_major_x(slot, xa.rank >= 3):
        raise Error("ValueError: Sequential.loss_and_grads: input_grad=True takes a batch-first X; this model's sequence "
            + "layers have batch_first=False")
    return True


def _input_grad_field(xa: SeqArray, dtype: Int, params: Int, mut grads: List[UInt8]) -> ResultArray:
    """The words after the `params` bytes of the parameters' gradient, taken off its end as the field `input_grad` of X's
    shape (lane w914). Once per call that asks."""
    var n = len(grads) - params
    var words = List[UInt8](length=n, fill=0)
    if n > 0:
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(words.unsafe_ptr())),
                      src=_U8P(unsafe_from_address=Int(grads.unsafe_ptr()) + params), count=n)
    _ = len(words)  # (written through its address above)
    grads.resize(params, UInt8(0))
    var dims = List[Int]()
    for k in range(xa.rank):  # small-loop(X's rank, at most 8)
        dims.append(xa.dim(k))
    return seq_result_shaped(String("input_grad"), dtype, dims, words^)


def _step(slot: _SlotP, call: _CallP, part: Int, stacked: Bool) raises:
    """`train_step(X, y, seed, lengths, target_lengths)` -> the batch loss; `train_steps` -> the losses;
    `loss_and_grads` -> (loss, gradient); `apply_gradients(grads)` -> the model; `evaluate(X, y, lengths,
    target_lengths)` -> the loss. One entry call each (the door's `sequential_step`, :248-565, in its order and
    words). Every list it fills is the slot's kept one (module note, Care)."""
    var who = _step_name(part, stacked)
    if len(slot[].desc.layers) == 0:
        raise Error("ValueError: add at least one layer before " + who)
    if len(slot[].compiled) == 0:
        raise Error("ValueError: call configure before " + who)
    var apply = part == STEP_PART_APPLY
    var evaluate = part == STEP_PART_EVAL
    var has_params = slot[].has_params
    if apply and not has_params:
        raise Error("ValueError: call fit, train_step or load_state_dict before apply_gradients")
    if evaluate and not has_params:
        raise Error("ValueError: call fit, train_step or load_state_dict before evaluate")
    ref c = slot[].compiled
    var opt = Int(c[SEQ_C_OPT])
    var flags = Int(c[SEQ_C_FLAGS])
    var entry = _entry(call)
    # the batch: X's rows (train_steps: steps * batch_size rows stacked on a leading axis)
    var steps = 1
    var batch = 0
    var n = 1
    var d: Int
    ref src = slot[].s_src
    src.clear()
    src.append(CastIn.f32_c(0, 1, 1))
    src.append(CastIn.f32_c(0, 1, 1))
    var xa = seq_array(call, 0)
    var ya = seq_array(call, 1)
    var la = seq_array(call, 2)
    var ta = seq_array(call, 3)
    var ranked = slot[].ranked
    if apply:
        d = slot[].n_features
        slot[].s_sample.clear()
        for k in range(len(slot[].sample)):  # small-loop(the sample's rank)
            slot[].s_sample.append(slot[].sample[k])
    else:
        if not xa.given():
            raise Error("TypeError: Sequential." + who + "() missing 1 required positional argument: 'X'")
        if stacked:
            if xa.rank < 3:
                raise Error("ValueError: Sequential.train_steps: X must have shape (steps, batch_size, n_features) or "
                    + "(steps, batch_size, ...)")
            if xa.column_major:
                raise Error("ValueError: X of 3 or more dimensions must be C-contiguous")
            if slot[].desc.time_major():
                # lane w640b: a stacked (steps, length, batch, ...) X has no one row stride: one call per step
                raise Error("ValueError: Sequential.train_steps takes batch-first steps (steps, batch_size, ...); this "
                    + "model's sequence layers have batch_first=False: call train_step once per (length, batch, ...) "
                    + "batch, or build the layers with batch_first=True")
            steps = xa.dim(0)
            batch = xa.dim(1)
            if steps < 1 or batch < 1:
                raise Error("ValueError: Sequential.train_steps: X must hold at least one batch of at least one row")
            var kind_size = seq_cast_kind(xa.dtype)
            n = steps * batch
            var cols = xa.count() // n if n > 0 else 0
            src[0] = CastIn(xa.data, kind_size[0], kind_size[1], n, cols, cols * kind_size[1], kind_size[1])
            slot[].s_dims.clear()
            slot[].s_dims.append(n)
            for k in range(2, xa.rank):  # small-loop(the input's sample rank)
                slot[].s_dims.append(xa.dim(k))
            for arr_index in range(1, 4):  # small-loop(the three stacked companions: y, lengths, target_lengths)
                var other = seq_array(call, arr_index)
                if other.given() and (other.rank < 2 or other.dim(0) != steps or other.dim(1) != batch):
                    var names: List[String] = [String("y"), String("lengths"), String("target_lengths")]
                    raise Error("ValueError: Sequential.train_steps: " + names[arr_index - 1] + " must have shape "
                        + "(steps, batch_size, ...) with X's steps (" + String(steps) + ") and batch_size ("
                        + String(batch) + ")")
        else:
            if xa.rank < 2 or xa.rank > 8:
                raise Error("ValueError: X must have shape (n_samples, ...) with 2 to 8 dimensions")
            # lane w640b: a batch_first=False model's (length, batch, ...) X read transposed by its cast
            var xt_extents = List[Int64]()
            var xt = _x_block(slot, xa, xt_extents)
            src[0] = seq_array_cast_in(xt, "X")
            n = src[0].rows
            seq_array_dims_into(xt, slot[].s_dims)
            _ = len(xt_extents)  # (read through xt's extents until here)
        d = src[0].cols
        ranked = seq_sample_shape(slot[].desc, slot[].s_dims, slot[].s_sample)
        if has_params and (d != slot[].n_features or ranked != slot[].ranked or slot[].s_sample != slot[].sample):
            raise Error("ValueError: X has a different feature count or sample shape from the model's parameters")
    _program(slot, 0 if ranked else d, slot[].s_sample, ranked)
    var n_params = slot[].prog_params
    var n_out = slot[].prog_outputs
    if batch == 0:
        batch = n  # one batch of every row (train_steps set it from X's second axis)
    # lane driver-gaps: train_step / train_steps on devices (THE FIT PLAN of a step): two value-kind compares a call
    # without devices; the other step methods take none
    var plan_words = _FitPlanWords()
    if part == STEP_PART_STEP:
        plan_words = _plan_words_read(call, _SV_DEVICES, _SV_SHARDS, -1, -1, who)
    # the training session (module note): continued when it stands for this parameter count, else settled first
    # (lane driver-gaps: and for this plan: a session opened on other devices or shards, or on one device, is
    # settled before a step that names another, so the kept replicas never hold parameters it did not step)
    if slot[].session_token != 0 and (slot[].session_shards != plan_words.shards
                                      or slot[].session_devices != plan_words.devices):
        _session_end(slot, entry, True)
    var continuing = False
    var token = 0
    if slot[].session_token != 0 and not (len(slot[].fit_state) == FIT_STATE_WORDS and slot[].fit_state[FS_VALID] == 1):
        # lane w605: a session a bound optimizer opened on a model with no training state (never fitted or stepped
        # by train_step) holds no optimizer state of the model's own: it settles, and this step opens the model's
        # session with its training state as before (one download, once; one compare a step otherwise)
        _session_end(slot, entry, True)
    if slot[].session_token != 0:
        if slot[].session_count == n_params:
            continuing = True
            token = slot[].session_token
        else:
            _session_end(slot, entry, True)
    # the held training state: continued when it is this model's and this optimizer's
    var resume = False
    if has_params and len(slot[].fit_state) == FIT_STATE_WORDS:
        ref held = slot[].fit_state
        resume = held[FS_VALID] == 1 and Int(held[FS_OPT]) == opt and Int(held[FS_NPARAMS]) == n_params
    if evaluate:
        resume = False  # the scratch state below; the held one is not passed
    var warm = has_params and not resume
    if has_params and len(slot[].params) != n_params and not continuing:
        raise Error("ValueError: params_ does not hold this model's " + String(n_params) + " parameters")
    var keeps = nn_opt_keeps_third(opt, flags)
    # the buffers: the slot's own when the state continues (written in place), new ones otherwise
    var params = List[Float32]()
    var moment = List[Float32]()
    var variance = List[Float32]()
    var fit_state = List[Int64]()
    var third = List[Float32]()
    var own = resume  # the call writes the slot's buffers in place
    if not resume:
        if not has_params:
            params = List[Float32](length=n_params, fill=0.0)
        moment = List[Float32](length=n_params, fill=0.0)
        variance = List[Float32](length=n_params, fill=0.0)
        fit_state = List[Int64](length=FIT_STATE_WORDS, fill=0)
        if keeps:
            third = List[Float32](length=n_params, fill=0.0)
    elif keeps and len(slot[].third) != n_params:
        slot[].third = List[Float32](length=n_params, fill=0.0)
    var params_at = Int(slot[].params.unsafe_ptr()) if (own or (warm and not evaluate)) else Int(params.unsafe_ptr())
    if evaluate and has_params:
        params_at = Int(slot[].params.unsafe_ptr())  # read in place: its words are written back unchanged
    var moment_at = Int(slot[].moment.unsafe_ptr()) if own else Int(moment.unsafe_ptr())
    var variance_at = Int(slot[].variance.unsafe_ptr()) if own else Int(variance.unsafe_ptr())
    var state_at = Int(slot[].fit_state.unsafe_ptr()) if own else Int(fit_state.unsafe_ptr())
    var third_at = 0
    if keeps:
        third_at = Int(slot[].third.unsafe_ptr()) if own else Int(third.unsafe_ptr())
    # the seed (an exact int in [0, 2**64))
    var seed = 0
    if not apply:
        if seq_value_kind(call, 0) != SCHEMA_VALUE_NONE:
            seed = seq_value_int(call, 0, "seed", 0)
    # the targets: a classification loss's class indices as one float32 copy (checked by the entry,
    # autograd/model.mojo model_step_class_targets), every other loss's as fit admits them
    var loss = Int(c[SEQ_C_LOSS])
    var target = 0
    if loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_NLL or loss == SEQ_LOSS_MULTI_MARGIN:
        target = 1
    elif loss == SEQ_LOSS_BCE_WITH_LOGITS:
        target = 2
    var lengths_at = 0
    var tlen_at = 0
    if not apply:
        if not ya.given():
            raise Error("TypeError: Sequential." + who + "() missing 1 required positional argument: 'y'")
        if target != 0:
            var rank_ok = (ya.rank == 2) if stacked else (ya.rank == 1)
            if not rank_ok or ya.count() != n:
                raise Error("ValueError: y must hold one class index per input sample")
            seq_array_f32_into(ya, slot[].s_y, "y")
            src[1] = CastIn.f32_c(Int(slot[].s_y.unsafe_ptr()), n, 1)
        elif loss == SEQ_LOSS_CTC:
            seq_array_f32_into(ya, slot[].s_y, "y")
            var cols = ya.count() // n if n > 0 else 0
            src[1] = CastIn.f32_c(Int(slot[].s_y.unsafe_ptr()), n, cols)
        else:
            var rows = n
            var cols = ya.count() // n if n > 0 else 0
            var yrank = ya.rank - 1 if stacked else ya.rank
            if loss != SEQ_LOSS_TOKEN_CROSS_ENTROPY:
                if yrank < 1 or (yrank > 2 and not (loss == SEQ_LOSS_DICE or loss == SEQ_LOSS_DICE_CE)):
                    raise Error("ValueError: y must hold one target row per input sample")
                if cols != n_out:
                    raise Error("ValueError: y has " + String(cols) + " outputs but the model has " + String(n_out))
            var kind_size = seq_cast_kind(ya.dtype)
            if ya.column_major and ya.rank == 2 and not stacked:
                src[1] = seq_array_cast_in(ya, "y")
            else:
                src[1] = CastIn(ya.data, kind_size[0], kind_size[1], rows, cols, cols * kind_size[1], kind_size[1])
        if la.given():
            if la.count() != n:
                raise Error("ValueError: lengths must be a vector of one length per sample (" + String(n) + ")")
            seq_array_f32_into(la, slot[].s_len, "lengths")
            lengths_at = Int(slot[].s_len.unsafe_ptr())
        if ta.given():
            if ta.count() != n:
                raise Error("ValueError: target_lengths must be a vector of one length per sample (" + String(n)
                    + ")")
            seq_array_f32_into(ta, slot[].s_tlen, "target_lengths")
            tlen_at = Int(slot[].s_tlen.unsafe_ptr())
    # the gradient: loss_and_grads' output, or apply_gradients' input (one value a parameter, params_ order)
    # lane w914: loss_and_grads(input_grad=True). Asked inside the branch loss_and_grads already takes, and the step's
    # word set there (lane w927), so train_step, train_steps, apply_gradients and evaluate run what they ran before
    var asks = False
    var step_part = part
    var grads_at = 0
    # loss_and_grads writes its gradient straight into the RESULT field's bytes (no second copy)
    var grads_out = List[UInt8]()
    if part == STEP_PART_GRADS:
        asks = _asks_input_grad(slot, call, part, xa)
        if asks:
            step_part = STEP_PART_GRADS_X
        grads_out = List[UInt8](length=4 * (n_params + (n * d if asks else 0)), fill=0)
        grads_at = Int(grads_out.unsafe_ptr())
    elif apply:
        var ga = seq_array(call, 0)
        if not ga.given() or ga.rank != 1 or ga.dim(0) != n_params:
            raise Error("ValueError: apply_gradients takes a vector of " + String(n_params)
                + " gradient values, one a parameter in params_ order")
        if ga.dtype == MEMBER_F32:
            grads_at = ga.data  # read in place
        else:
            seq_array_f32_into(ga, slot[].s_grads, "grads")
            grads_at = Int(slot[].s_grads.unsafe_ptr())
    # one loss word a batch
    slot[].s_loss.resize(steps, Float32(0))
    var loss_at = Int(slot[].s_loss.unsafe_ptr())
    # the fit's 15 integer words with batch `batch`, one epoch, no shuffle
    ref ip = slot[].s_ip
    ip.clear()
    ip.append(n)
    ip.append(loss + 256 * Int(c[SEQ_C_REDUCTION]))
    ip.append(target)
    ip.append(opt)
    ip.append(flags)
    ip.append(Int(c[SEQ_C_SCHED]))
    ip.append(Int(c[SEQ_C_STEP_SIZE]))
    ip.append(batch)
    ip.append(1)
    ip.append(0)
    ip.append(seed & 0xFFFFFFFF)
    ip.append((seed >> 32) & 0xFFFFFFFF)
    ip.append(Int(c[SEQ_C_NO_CHANGE]))
    ip.append(0 if resume or warm else 1)
    ip.append(1 if resume else 0)
    ref addresses = slot[].s_addr
    addresses.clear()
    addresses.append(0)
    addresses.append(0)
    addresses.append(params_at)
    addresses.append(loss_at)
    addresses.append(moment_at)
    addresses.append(variance_at)
    addresses.append(state_at)
    addresses.append(loss_at)
    if lengths_at != 0 or tlen_at != 0:
        addresses.append(lengths_at)
    if tlen_at != 0:
        addresses.append(tlen_at)
    addresses.append(0 if apply else loss_at)
    addresses.append(grads_at if (part == STEP_PART_GRADS or apply) else 0)
    # the session words: every step names the slot's session, opening one (a new token) unless it continues the
    # held one; evaluate names only a held one
    if not continuing and not evaluate:
        token = seq_resident_token()
    if token > 0:
        ip.append(Int(slot))
        ip.append(token)
        ip.append(n_params)
        ip.append(1 if continuing else 0)
        ip.append(FIT_SESSION_MARK)
    ip.append(step_part)
    ip.append(FIT_STEP_MARK)
    if keeps:
        addresses.append(third_at)
        ip.append(FIT_STATE3_MARK)
    if plan_words.given():
        # lane driver-gaps: THE FIT PLAN's words, the last mark (into the kept lists: nothing allocated after the
        # first call), no checkpoint writer
        _plan_words_append(plan_words, ip)
        addresses.append(0)
    model_descriptor_words_into(slot[].s_words, slot[].prog, ip, src)
    var answer = xseq_neural_run_call(entry, MODEL_FIT, addresses, slot[].s_words, slot[].fit_scal)
    var opened = token > 0 and not continuing and not evaluate and answer == 1
    # every buffer the entry read or wrote is named after the call
    _ = params.unsafe_ptr()
    _ = moment.unsafe_ptr()
    _ = variance.unsafe_ptr()
    _ = fit_state.unsafe_ptr()
    _ = third.unsafe_ptr()
    _ = grads_out.unsafe_ptr()
    if evaluate:
        call[].value = Float64(slot[].s_loss[0])
        return
    if not continuing:
        # PACK: the fields fit writes (a step on a held session writes none)
        if not resume:
            if not has_params:
                slot[].params = params^
            # (warm: params_ was trained in place)
            slot[].moment = moment^
            slot[].variance = variance^
            _bn_restart(slot, has_params)  # lane w677: num_batches_tracked of the new training state
            slot[].fit_state = fit_state^
            slot[].third = third^
            # a new training state: its curve and epoch count start empty (a step ends no epoch)
            slot[].n_iter = 0
            slot[].curve = List[Float32]()
        slot[].has_params = True
        slot[].token = seq_resident_token()  # params_ was written: the predict's resident blocks go
        slot[].n_features = d
        slot[].sample = slot[].s_sample.copy()
        slot[].ranked = ranked
        slot[].n_outputs = n_out
        slot[].fit_loss = loss
        slot[].target = target
        slot[].imported = False
        slot[].fitted = True
        if not resume:
            slot[].batch = batch
            slot[].shuffle = False
        if target != 0:
            # the class indices are positions in classes_: kept when it has the model's class count, else 0 .. C - 1
            var count = n_out if target == 1 else 2
            if slot[].class_count != count:
                var labels = List[UInt8](length=8 * count, fill=0)
                var lp = _I64P(unsafe_from_address=Int(labels.unsafe_ptr()))
                for k in range(count):  # small-loop(classes: the class labels, PACK)
                    lp[unsafe_offset=k] = Int64(k)
                slot[].classes = labels^
                slot[].class_dtype = MEMBER_I64
                slot[].class_count = count
            slot[].y_1d = False
        slot[].scalars = [Float64(slot[].n_iter), Float64(d), Float64(n_out), Float64(slot[].class_count),
                          Float64(slot[].epochs_run), Float64(slot[].best_epoch)]
        if opened:
            slot[].session_token = token
            slot[].session_count = n_params
            slot[].session_devices = plan_words.devices.copy()  # lane driver-gaps
            slot[].session_shards = plan_words.shards
    # lane w677a: num_batches_tracked counts training forwards (`_tracked`): loss_and_grads ran one that the batch
    # counter does not count, apply_gradients counted a step that ran none (one Int write per such call)
    if part == STEP_PART_GRADS:
        slot[].bn_shift += 1
    elif apply:
        slot[].bn_shift -= 1
    if apply:
        return
    if stacked:
        var bytes = List[UInt8](length=4 * steps, fill=0)
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(bytes.unsafe_ptr())),
                      src=_U8P(unsafe_from_address=loss_at), count=4 * steps)
        seq_result_append(call, ResultArray(String("losses"), MEMBER_F32, 1, steps, 0, bytes^))
        return
    call[].value = Float64(slot[].s_loss[0])
    if part == STEP_PART_GRADS:
        if asks:
            var field = _input_grad_field(xa, MEMBER_F32, 4 * n_params, grads_out)
            seq_result_append(call, ResultArray(String("grads"), MEMBER_F32, 1, n_params, 0, grads_out^))
            seq_result_append(call, field^)
            return
        seq_result_append(call, ResultArray(String("grads"), MEMBER_F32, 1, n_params, 0, grads_out^))


# ---------------------------------------------------------------- forward (training mode), next_tokens


def _forward_bare(slot: _SlotP) raises -> Bool:
    """forward's admission: False for a model with parameters of its own (one Bool test), True for one whose layers
    hold none (lane w716a: torch's nn.Sequential(nn.ReLU()) runs as it is made) or that has no layers (lane w721:
    torch's nn.Sequential() answers its input), and a model whose parameters no fit, step or load has made yet is
    refused."""
    if slot[].has_params:
        return False
    if not _no_tensors(slot):
        raise Error("ValueError: call fit, train_step or load_state_dict before forward")
    return True


def _bare_program(slot: _SlotP, cols: Int) raises:
    """The program of a model without parameters for the X whose dims are in slot.s_dims (`cols` values a sample):
    sized by each X, as torch's is, or by input_shape when the model was given one. A model without layers runs the
    program of one flatten (lane w721: each sample one vector, forward's output form), which its description holds
    only while the program is built (the kept program is never a bare one: `_program`). Once per forward of such a
    model."""
    var empty = len(slot[].desc.layers) == 0
    if empty:
        _ = seq_simple(slot[].desc, SEQ_FLATTEN, 0, 0, 0.0)
    try:
        var ranked = seq_sample_shape(slot[].desc, slot[].s_dims, slot[].s_sample)
        _program(slot, 0 if ranked else cols, slot[].s_sample, ranked, True)
    except error:
        if empty:
            slot[].desc.layers.clear()
        raise error^
    if empty:
        slot[].desc.layers.clear()
    _params_held(0, slot[].prog_params)  # (the layers' names and sizes agree: nothing is read as a parameter)


def _forward_program(slot: _SlotP, bare: Bool, rank: Int, cols: Int) raises:
    """The program forward and backward run for an X of `rank` axes and `cols` values a sample, whose dims are in slot.s_dims
    (moved out of `_forward_train` unchanged, lane w1106i: the two admit the same X). Once per call."""
    if bare:
        _bare_program(slot, cols)
        return
    if not slot[].ranked and rank != 2:
        raise Error("ValueError: X must be a 2-D array of shape (n_samples, n_features)")
    if slot[].ranked and rank > 2:
        var same = rank - 1 == len(slot[].sample)
        if same:
            for k in range(1, rank):  # small-loop(the sample's rank)
                if slot[].s_dims[k] != slot[].sample[k - 1]:
                    same = False
        if not same:
            raise Error("ValueError: X samples have a different shape from the model")
    if cols != slot[].n_features:
        raise Error("ValueError: X has a different feature count from the model")
    _fitted_program(slot)


def _backward(slot: _SlotP, call: _CallP) raises:
    """`backward(X, grad_out, of)` (lane w1106i): the gradient with respect to X of the sum of grad_out times the answer of the
    method `of` on X, as that method runs it now: forward's in the model's mode (in training mode the dropout masks and batch
    statistics forward itself uses at this step), predict's and predict_proba's in inference mode. A predicted class has none.
    One entry call (autograd/model.mojo `model_backward_input`); RESULT field `input_grad`, X's shape."""
    var of = seq_value_text(call, 0, "of")
    var loss = slot[].fit_loss if slot[].has_params else -1
    var transform = 0
    if of == "predict_proba":
        if loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_NLL:
            transform = 1
        elif loss == SEQ_LOSS_BCE_WITH_LOGITS:
            transform = 3
        else:
            raise Error("ValueError: predict_proba needs a model fitted with cross_entropy, nll or bce_with_logits")
    elif of == "predict":
        if _classifying(loss):
            raise Error("ValueError: Sequential.backward: a classifier's predict answers a label, which has no gradient: "
                + "of='predict_proba' or 'forward'")
    elif of != "forward":
        raise Error("ValueError: of must be 'forward', 'predict' or 'predict_proba'; got '" + of + "'")
    var bare = _forward_bare(slot)
    var xa = seq_array(call, 0)
    if xa.rank < 2 or xa.rank > 8:
        raise Error("ValueError: X must have shape (n_samples, ...) with 2 to 8 dimensions")
    if len(slot[].desc.layers) > 0 and slot[].desc.layers[0].code == SEQ_EMBEDDING:
        raise Error("ValueError: Sequential.backward: the model's first layer is an embedding, whose input is places in a "
            + "table, which have no gradient")
    if _time_major_x(slot, xa.rank >= 3):
        raise Error("ValueError: Sequential.backward takes a batch-first X; this model's sequence layers have "
            + "batch_first=False")
    var x = seq_array_cast_in(xa, "X")
    seq_array_dims_into(xa, slot[].s_dims)
    _forward_program(slot, bare, xa.rank, x.cols)
    var width = 2 if transform == 3 else slot[].prog_outputs
    var ga = seq_array(call, 1)
    if not ga.given() or ga.rank < 1 or ga.dim(0) != x.rows or ga.count() != x.rows * width:
        raise Error("ValueError: grad_out must hold " + String(width) + " values per row of X, as " + of + " answers")
    var grad = List[Float32]()
    var grad_at = ga.data  # float32 in C order is read in place
    if ga.dtype != MEMBER_F32 or ga.column_major:
        seq_array_f32_into(ga, grad, "grad_out")
        grad_at = Int(grad.unsafe_ptr())
    var train = 1 if of == "forward" and slot[].training else 0
    # the training forward's dropout key: the held training state's seed and step counter, as `_forward_train` reads them
    var options: List[Int] = [x.rows, transform, train, 0, 0, 0, MODEL_BACKWARD_MARK]
    if len(slot[].fit_state) == FIT_STATE_WORDS and slot[].fit_state[FS_VALID] == 1:
        options[3] = Int(slot[].fit_state[FS_SEED_LO])
        options[4] = Int(slot[].fit_state[FS_SEED_HI])
        options[5] = Int(slot[].fit_state[FS_STEP])
    var answer = List[UInt8](length=4 * x.rows * x.cols, fill=0)
    var addresses: List[Int] = [0, Int(slot[].params.unsafe_ptr()), Int(answer.unsafe_ptr()), grad_at]
    if bare:
        addresses[1] = addresses[2]  # no parameter is read (their count is 0); the entry refuses an address of 0
    var sources: List[CastIn] = [x]
    var words = List[Int]()
    model_descriptor_words_into(words, slot[].prog, options, sources)
    _ = xseq_neural_run_call(_entry(call), MODEL_PREDICT, addresses, words, slot[].prog_scal)
    _ = grad.unsafe_ptr()
    _ = slot[].params.unsafe_ptr()
    var shape = List[Int]()
    for k in range(xa.rank):  # small-loop(X's rank, at most 8)
        shape.append(xa.dim(k))
    seq_result_append(call, seq_result_shaped(String("input_grad"), MEMBER_F32, shape, answer^))


def _forward_train(slot: _SlotP, call: _CallP) raises:
    """`forward(X, lengths)`: the training-mode output on X's rows as one batch (the door's `sequential_forward_train`,
    :568-638); the RESULT field `output` (n_samples, n_outputs) float32, written by the entry in place."""
    var bare = _forward_bare(slot)
    var xg = seq_array(call, 0)
    if xg.rank < 2 or xg.rank > 8:
        raise Error("ValueError: X must have shape (n_samples, ...) with 2 to 8 dimensions")
    # lane w640b: a batch_first=False model's (length, batch, ...) X read transposed by its cast (`_x_block`)
    var xa_extents = List[Int64]()
    var xa = _x_block(slot, xg, xa_extents)
    var x = seq_array_cast_in(xa, "X")
    seq_array_dims_into(xa, slot[].s_dims)
    var rank = xa.rank
    _ = len(xa_extents)  # (xa's extents read until here)
    _forward_program(slot, bare, rank, x.cols)
    var rows = x.rows
    var n_out = slot[].prog_outputs
    # dropout's key: the held training state's seed and step counter
    var seed_lo = 0
    var seed_hi = 0
    var step = 0
    if len(slot[].fit_state) == FIT_STATE_WORDS and slot[].fit_state[FS_VALID] == 1:
        seed_lo = Int(slot[].fit_state[FS_SEED_LO])
        seed_hi = Int(slot[].fit_state[FS_SEED_HI])
        step = Int(slot[].fit_state[FS_STEP])
    var lengths = List[Float32]()
    var lengths_at = _lengths_into(seq_array(call, 1), rows, lengths, "lengths")
    var out = List[UInt8](length=4 * rows * n_out, fill=0)
    var addresses: List[Int] = [0, Int(slot[].params.unsafe_ptr()), Int(out.unsafe_ptr())]
    if bare:
        addresses[1] = addresses[2]  # no parameter is read (their count is 0); the entry refuses an address of 0
    if lengths_at != 0:
        addresses.append(lengths_at)
    var options: List[Int] = [rows, seed_lo, seed_hi, step, MODEL_TRAIN_FORWARD_MARK]
    if not slot[].training:
        # lane w640 (S6): eval() mode: the inference forward, as predict's raw outputs (one Bool test a call)
        options = [rows, 4096, 0]
    var sources: List[CastIn] = [x]
    var words = List[Int]()
    model_descriptor_words_into(words, slot[].prog, options, sources)
    _ = xseq_neural_run_call(_entry(call), MODEL_PREDICT, addresses, words, slot[].prog_scal)
    _ = lengths.unsafe_ptr()
    _ = slot[].params.unsafe_ptr()
    var shape: List[Int] = [rows, n_out]
    seq_result_append(call, seq_result_shaped(String("output"), MEMBER_F32, shape, out^))


def _next_tokens(slot: _SlotP, call: _CallP) raises:
    """`next_tokens(X, lengths)`: the (n_samples,) int32 greedy next token of each row of a model ending in lm_head
    (the door's `sequential_next_tokens`, :444-501): only the ids leave the executor. RESULT field `tokens`."""
    if not slot[].has_params:
        raise Error("ValueError: call fit, train_step or load_state_dict before next_tokens")
    var refusal = String("ValueError: next_tokens needs a language model: input_shape (length,) token ids and a "
        + "final lm_head")
    var count = len(slot[].desc.layers)
    if not slot[].ranked or len(slot[].sample) != 1 or count < 1:
        raise Error(refusal)
    if slot[].desc.layers[count - 1].code != SEQ_LM_HEAD:
        raise Error(refusal)
    var length = slot[].sample[0]
    var xa = seq_array(call, 0)
    if xa.rank != 2:
        raise Error("ValueError: X must be (n_samples, " + String(length) + ") token ids")
    var x = seq_array_cast_in(xa, "X")
    if x.cols != length:
        raise Error("ValueError: X must be (n_samples, " + String(length) + ") token ids")
    var rows = x.rows
    var positions = List[Float32]()
    var positions_at = _lengths_into(seq_array(call, 1), rows, positions, "lengths")
    if positions_at != 0:
        for r in range(rows):  # admission: the caller's row lengths (host, before any launch), as the door
            var v = positions[r]
            if not (v >= Float32(1)) or v > Float32(length) or Float32(Int(v)) != v:
                raise Error("ValueError: lengths must be whole numbers from 1 to " + String(length))
    _fitted_program(slot)
    var out = List[UInt8](length=4 * rows, fill=0)
    var addresses: List[Int] = [0, Int(slot[].params.unsafe_ptr()), Int(out.unsafe_ptr())]
    if positions_at != 0:
        addresses.append(positions_at)
    var options: List[Int] = [rows, 4096, OUT_NEXT_TOKEN]
    _resident_words(slot, options, False)
    var sources: List[CastIn] = [x]
    var words = List[Int]()
    model_descriptor_words_into(words, slot[].prog, options, sources)
    _ = xseq_neural_run_call(_entry(call), MODEL_PREDICT, addresses, words, slot[].prog_scal)
    _ = positions.unsafe_ptr()
    _ = slot[].params.unsafe_ptr()
    seq_result_append(call, ResultArray(String("tokens"), MEMBER_I32, 1, rows, 0, out^))


def _predict_labels(slot: _SlotP, call: _CallP) raises:
    """`predict_labels(X, dtype)`: the (n_samples, *spatial) int32 label map of a segmentation model (input_shape
    (channels, *spatial), a final 1-D, 2-D or 3-D convolution whose output keeps the spatial shape): at every pixel
    the channel of the largest logit, the lowest channel on ties (lane core-formats; the old
    mojolearn.adapters.medimage.predict_labels, one call of the door's `sequential_predict_seg_labels_dtype`,
    bindings/sequential_execution_pack.mojo:930-1025, in its order: dtype, the fitted check, the model's form, X).
    One native predict with OUT_SEG_ARGMAX (autograd/model.mojo): the logits stay on the executor and only the labels
    come down. RESULT field `labels`. Once per call; the predict is predict's own."""
    var dtype = seq_value_text(call, 0, "dtype")
    var half = False
    if dtype == "float16" or dtype == "half":
        half = True
    elif dtype != "float32":
        raise Error("ValueError: dtype must be 'float32' or 'float16'; got '" + dtype + "'")
    if not slot[].has_params:
        raise _not_fitted(slot)
    var refusal = String("ValueError: predict_labels needs a segmentation model: input_shape (channels, *spatial) and "
        + "a final convolution whose output keeps the input's spatial shape")
    var count = len(slot[].desc.layers)
    if not slot[].ranked or len(slot[].sample) < 2 or count < 1:
        raise Error(refusal)
    var code = slot[].desc.layers[count - 1].code
    if code != SEQ_CONV2D and code != SEQ_CONV1D and code != SEQ_CONV3D:
        raise Error(refusal)
    # the final convolution's out_channels (its record's a0) over the pixels of the sample
    var channels = slot[].desc.layers[count - 1].a0
    var spatial = List[Int]()
    var pixels = 1
    for k in range(1, len(slot[].sample)):  # driver-loop: over the sample's spatial axes (model structure)
        spatial.append(slot[].sample[k])
        pixels *= slot[].sample[k]
    if slot[].n_outputs != channels * pixels:
        raise Error(refusal)
    var xa = seq_array(call, 0)
    var dims = List[Int]()
    seq_array_dims_into(xa, dims)
    _sample_check(slot, dims)
    var x = seq_array_cast_in(xa, "X")
    if x.cols != slot[].n_features:
        raise Error("ValueError: X has a different feature count from the fitted model")
    var rows = x.rows
    _fitted_program(slot)
    var out = List[UInt8](length=max(4 * rows * pixels, 4), fill=0)
    var addresses: List[Int] = [0, Int(slot[].params.unsafe_ptr()), Int(out.unsafe_ptr())]
    var options: List[Int] = [rows, 4096, OUT_SEG_ARGMAX + (OUT_AUTOCAST_F16 if half else 0)]
    _resident_words(slot, options, half)
    var sources: List[CastIn] = [x]
    var words = List[Int]()
    model_descriptor_words_into(words, slot[].prog, options, sources)
    _ = xseq_neural_run_call(_entry(call), MODEL_PREDICT, addresses, words, slot[].prog_scal)
    _ = slot[].params.unsafe_ptr()
    var shape: List[Int] = [rows]
    for k in range(len(spatial)):  # small-loop(the sample's spatial axes)
        shape.append(spatial[k])
    seq_result_append(call, seq_result_shaped(String("labels"), MEMBER_I32, shape, out^))


# ---------------------------------------------------------------- weights (bindings/sequential_weights_pack.mojo)


# THE STATE DICT (lane w677, docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md S6): the keys, order and shapes PyTorch's
# nn.Sequential gives the same modules (torch/nn/modules/module.py state_dict: a module's parameters, then its
# persistent buffers, then its submodules, in registration order). A tensor's key is its record's module index
# (SeqLayer.module: PyTorch's Sequential index; or its `names=` rename), the record's path inside the module
# (SeqLayer.path: ".self_attn", ".layers.0.linear1", ...), the tensor's own name (block_param_names; a linear, layer
# norm or convolution's weight and bias) and a recurrent record's "_l<k>" / "_l<k>_reverse" (SeqLayer.suffix; layer 0
# when it has none). The order is the records' but where PyTorch registers otherwise: in a transformer layer
# self_attn, multihead_attn, linear1, linear2, norm1, norm2, norm3 (`_path_rank`); in a MultiheadAttention
# in_proj_weight (q_proj_weight, k_proj_weight, v_proj_weight when kdim is not embed_dim), in_proj_bias,
# out_proj.weight, out_proj.bias, the biases absent without bias (`_torch_slots`); a normalization's
# num_batches_tracked after its running_var (an int64 scalar: `_tracked`). The plan is made once per call from the
# description (a driver loop over the records, a few compares each); nothing a fit, step or predict reads.

comptime _SLOT_TRACKED = -1
comptime _PART_WHOLE = -1
comptime _ORDER_INDEX_MASK = (1 << 36) - 1


struct _Key(Copyable, Movable):
    """One state_dict entry: the record `layer`, its tensor `slot` (params_ order, the export's and the import's
    (layer, slot); _SLOT_TRACKED a normalization's num_batches_tracked), `part` 0 / 1 / 2 the q / k / v projection of
    a cross attention's in_proj (_PART_WHOLE otherwise), its key, its PyTorch shape and `at` the params_ offset of the
    slot's first word (the export keeps every tensor at its params_ offset)."""
    var layer: Int
    var slot: Int
    var part: Int
    var name: String
    var dims: List[Int]
    var at: Int

    def __init__(out self, layer: Int, slot: Int, part: Int, var name: String, var dims: List[Int], at: Int):
        self.layer = layer
        self.slot = slot
        self.part = part
        self.name = name^
        self.dims = dims^
        self.at = at

    def size(self) -> Int:
        var n = 1
        for k in range(len(self.dims)):  # small-loop(the tensor's rank)
            n *= self.dims[k]
        return n


def _path_rank(path: String) -> Int:
    """The place PyTorch registers a transformer layer's submodule in (torch/nn/modules/transformer.py
    TransformerEncoderLayer / TransformerDecoderLayer __init__: self_attn, multihead_attn, linear1, linear2, norm1,
    norm2, norm3), from the last part of a record's path; 0 for every other record (its own place)."""
    var dot = path.rfind(".")
    if dot < 0:
        return 0
    var last = String(path[byte = dot + 1 :])  # (lane w677a: the byte= slice the compiled tree uses)
    if last == "self_attn":
        return 1
    if last == "multihead_attn":
        return 2
    if last == "linear1":
        return 3
    if last == "linear2":
        return 4
    if last == "norm1":
        return 5
    if last == "norm2":
        return 6
    if last == "norm3":
        return 7
    return 0


def _cross_split(spec: ModelSpec, i: Int) -> Bool:
    """Whether record i is a MultiheadAttention whose kdim is not its embed_dim: PyTorch keeps q_proj_weight,
    k_proj_weight and v_proj_weight apart then (its _qkv_same_embed_dim False), where params_ holds one in_proj."""
    return spec.kinds[i] == LAYER_NN_MHA and nn_mha_kdim(spec.xargs, i) != spec.in_shape[i].d[1]


def _torch_slots(spec: ModelSpec, i: Int, n: Int) -> List[Int]:
    """Record i's tensor slots in PyTorch's order: a MultiheadAttention's in_proj, in_proj_bias, out_proj.weight,
    out_proj.bias (params_ holds in_proj, out_proj.weight, then the biases), without its biases when bias=False (PyTorch
    registers none; params_ keeps them at zero); every other record's in params_ order."""
    var order = List[Int](capacity=n)
    if spec.kinds[i] == LAYER_NN_MHA and n == 4:
        order.append(0)
        if (spec.xargs[SPEC2_ARGS * i + 1] & NN_MHA_BIAS) != 0:
            order.append(2)
            order.append(1)
            order.append(3)
        else:
            order.append(1)
        return order^
    if spec.kinds[i] == LAYER_NN_MHA:
        # lane w1369: add_bias_kv's bias_k and bias_v, parameters of the module itself, before its out_proj submodule's
        var with_bias = (spec.xargs[SPEC2_ARGS * i + 1] & NN_MHA_BIAS) != 0
        order.append(0)
        if with_bias:
            order.append(2)
        order.append(4)
        order.append(5)
        order.append(1)
        if with_bias:
            order.append(3)
        return order^
    for s in range(n):  # small-loop(at most WI_MAX_SLOTS tensors of a record)
        order.append(s)
    return order^


def _record_suffix(layer: SeqLayer, code: Int) -> String:
    """What follows a record's tensor names: a stacked recurrent record's own "_l<k>" / "_l<k>_reverse", layer 0's for
    a recurrent record without one (a one-layer LSTM, GRU or RNN), "" for every other record."""
    if layer.suffix.byte_length() > 0:
        return layer.suffix.copy()
    if code == LAYER_RECURRENT or code == LAYER_PROJECTED_LSTM:
        return String("_l0_reverse") if layer.args[2] == 1 else String("_l0")
    return String("")


def _checkpoint_names(slot: _SlotP, mut ck: Checkpoint) raises -> Bool:
    """A saved checkpoint's tensor names made the model's state_dict keys (lane w677, S6), so a model read back from
    the file keeps its modules' names (`_restore_names`): every params_ slot in the layout's order (the records', each
    record's slots), a MultiheadAttention's whole in_proj and zero biases under their own names. True when written;
    the builder's `l<i>` names are kept (False) when the description and the layout disagree in count (lane w677a:
    the records are read by the program's layer index, so a count that differs is refused before any is read, not
    read past the description's end). Once per save."""
    var spec = parse_model(slot[].prog, model_float_words(slot[].prog_scal))
    if spec.n_layers() != len(slot[].desc.layers):
        return False
    var names = List[String]()
    for i in range(spec.n_layers()):  # driver-loop: over the records (model structure, once per save)
        var n = _slots(spec, i)
        if n == 0:
            continue
        ref layer = slot[].desc.layers[i]
        var tensor = _layer_tensor_names(layer)
        if len(tensor) != n:
            return False
        var stem = String(layer.module) + layer.path
        var suffix = _record_suffix(layer, spec.kinds[i])
        for s in range(n):  # small-loop(at most WI_MAX_SLOTS tensors of a record)
            names.append(stem + tensor[s] + suffix)
    if len(names) != len(ck.names):
        return False
    ck.names = names^
    return True


def _restore_names(mut desc: SeqDesc, names: List[String], modules: List[Int]):
    """The records' module, path and suffix of a loaded checkpoint (lane w677; audit w677a: STORED, never guessed):
    every record's module index from the file's modules record (record version 6, `_checkpoint`), records without
    tensors included (a bidirectional or stacked recurrent layer's branch and concat, a container's joins: the
    neighbours' names guessed them before, and a trailing concat took the next module's index, so the next layer added
    after the load was named one too high); each record with tensors its path and suffix from its first tensor's
    state_dict key, which is that module index, the path, the tensor's name and the suffix (`_checkpoint_names`). A
    file without the modules record (written by no Sequential save) leaves every record its own module, as
    seq_append made them. Once per load."""
    var n = len(desc.layers)
    if len(modules) != n:
        return
    for i in range(n):  # driver-loop: over the records (model structure, once per load)
        desc.layers[i].module = modules[i]
    var j = 0
    for i in range(n):  # driver-loop: over the records (model structure, once per load)
        var tensor = _layer_tensor_names(desc.layers[i])
        if len(tensor) == 0:
            continue
        if j >= len(names):
            return
        var held = names[j].copy()
        j += len(tensor)
        var stem = String(modules[i])
        if not held.startswith(stem):
            continue  # the builder's `l<i>` name: no path, no suffix
        var rest = String(held[byte = stem.byte_length() :])
        var at = rest.find(tensor[0])
        if at < 0 or (at > 0 and not rest.startswith(".")):
            continue
        desc.layers[i].path = String(rest[byte = 0 : at])
        desc.layers[i].suffix = String(rest[byte = at + tensor[0].byte_length() :])


def _order_word(group: Int, rank: Int, index: Int) -> Int:
    """The sort word of a plan entry: its group's first place, its rank in the group, its place in the records."""
    return (group << 40) | (rank << 36) | index


def _key_plan(slot: _SlotP, spec: ModelSpec, lead: String, renamed: Dict[Int, String]) raises -> List[_Key]:
    """The state_dict entries in PyTorch's order (module note above): `lead` in front of every key (named_parameters'
    "prefix."; load_state_dict's prefix), `renamed` load_state_dict's names= ({module index: name}). A driver loop over
    the records and their few tensors, then an insertion sort that is linear but for a transformer layer's records."""
    var keys = List[_Key]()
    var order = List[Int]()
    var groups = Dict[String, Int]()
    for i in range(spec.n_layers()):  # driver-loop: over the records (model structure, once per call)
        var n = _slots(spec, i)
        if n == 0:
            continue
        ref layer = slot[].desc.layers[i]
        var names = _layer_tensor_names(layer)
        if len(names) != n:
            raise Error("RuntimeError: mojolearn core: Sequential layer " + String(i) + " names " + String(len(names))
                + " tensors and holds " + String(n))
        var head = renamed[layer.module] if layer.module in renamed else String(layer.module)
        var stem = lead + head + layer.path
        var suffix = _record_suffix(layer, spec.kinds[i])
        var rank = _path_rank(layer.path)
        var group = stem.copy()
        if rank > 0:
            group = String(stem[byte = 0 : stem.rfind(".")])
        var place = len(groups)
        if group in groups:
            place = groups[group]
        else:
            groups[group] = place
        var slots = _torch_slots(spec, i, n)
        for q in range(len(slots)):  # small-loop(at most WI_MAX_SLOTS tensors of a record)
            var s = slots[q]
            var at = _slot_offset(spec, i, s)
            if s == 0 and _cross_split(spec, i):
                var e = spec.in_shape[i].d[1]
                var kd = nn_mha_kdim(spec.xargs, i)
                var parts: List[String] = [".q_proj_weight", ".k_proj_weight", ".v_proj_weight"]
                for part in range(3):  # small-loop(the three projections)
                    var cols = e if part == 0 else kd
                    var dims: List[Int] = [e, cols]
                    keys.append(_Key(i, s, part, stem + parts[part], dims^, at))
                    order.append(_order_word(place, rank, len(keys) - 1))
                continue
            keys.append(_Key(i, s, _PART_WHOLE, stem + names[s] + suffix, _expected(spec, i, s, WI_LAYOUT_TORCH), at))
            order.append(_order_word(place, rank, len(keys) - 1))
            if names[s].endswith("running_var"):
                # PyTorch's _NormBase buffer after running_var (track_running_stats=True: Sequential's batch norms
                # always, its instance norms when they track)
                var stats = String(names[s][byte = 0 : names[s].byte_length() - 11])
                keys.append(_Key(i, _SLOT_TRACKED, _PART_WHOLE, stem + stats + "num_batches_tracked", List[Int](), 0))
                order.append(_order_word(place, rank, len(keys) - 1))
    for k in range(1, len(order)):  # driver-loop: over the entries (an insertion sort, once per call)
        var word = order[k]
        var j = k - 1
        while j >= 0 and order[j] > word:  # small-loop(the entries a transformer layer's order moves past)
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = word
    var sorted = List[_Key](capacity=len(keys))
    for k in range(len(order)):  # driver-loop: over the entries
        sorted.append(keys[order[k] & _ORDER_INDEX_MASK].copy())
    return sorted^


def _is_buffer(key: _Key) -> Bool:
    """A normalization's running statistics or batch count: PyTorch's buffers, which parameters() and
    named_parameters() leave out (state_dict holds them)."""
    return (key.slot == _SLOT_TRACKED or key.name.endswith("running_mean") or key.name.endswith("running_var"))


def _trained_batches(slot: _SlotP) -> Int:
    """The training batches of the held training state (FS_STEP counts batches, autograd/model.mojo: a fit's and a
    step's, accumulation or not), 0 with none."""
    if len(slot[].fit_state) == FIT_STATE_WORDS and slot[].fit_state[FS_VALID] == 1:
        return Int(slot[].fit_state[FS_STEP])
    return 0


def _tracked(slot: _SlotP, layer: Int) -> Int:
    """num_batches_tracked of record `layer` as PyTorch counts it (+1 per training-mode forward of the module,
    torch/nn/modules/batchnorm.py _BatchNorm.forward): the count a load_state_dict or a checkpoint gave it (or carried
    from an earlier training state, `_bn_restart`), plus the batches the held training state trained (FS_STEP: one per
    batch of a fit, train_step or train_steps, gradient accumulation or not: autograd/model.mojo's `step += 1` after
    each batch's forward and backward), plus `bn_shift` (lane w677a: a loss_and_grads is a training forward that
    FS_STEP does not count, an apply_gradients a step FS_STEP counts with no forward). One counter for the model: a
    Sequential's every batch norm sees every training forward. Read once per state_dict entry (a call, not a loop of
    the fit)."""
    var base = slot[].bn_base[layer] if layer < len(slot[].bn_base) else 0
    return base + _trained_batches(slot) + slot[].bn_shift


def _bn_restart(slot: _SlotP, kept: Bool):
    """A fit or step that starts a new training state (no resume): with the parameters re-initialised (`kept` False)
    every count starts at 0; with them kept (load_state_dict's weights, a step after a fit) the counts so far are kept
    in bn_base. Once per such call: a loop over the records only when there is a count to keep."""
    var shift = slot[].bn_shift
    slot[].bn_shift = 0
    if not kept:
        slot[].bn_base.clear()
        return
    var old = _trained_batches(slot) + shift
    if old == 0:
        return
    var n = len(slot[].desc.layers)
    if len(slot[].bn_base) != n:
        slot[].bn_base = List[Int](length=n, fill=0)
    for k in range(n):  # driver-loop: over the records (model structure), once per new training state
        slot[].bn_base[k] += old


def _part_word(e: Int, kd: Int, part: Int, o: Int, j: Int) -> Int:
    """The params_ word (from the slot's first) of element (o, j) of a cross attention's PyTorch projection `part`:
    q_proj_weight (E, E) is the transpose of params_' Wq (E in, E out), k_proj_weight and v_proj_weight (E, kdim) the
    transposes of the two column blocks of params_' [Wk | Wv] (kdim, 2E) (autograd/nn_attention.mojo
    nn_attention_param_sizes; the export copies this slot as params_ holds it)."""
    if part == 0:
        return j * e + o
    return e * e + j * (2 * e) + (o if part == 1 else e + o)


def _part_words(spec: ModelSpec, key: _Key) -> List[Int]:
    """The params_ words (from the slot's first) of a projection's elements in PyTorch's row-major order. Once per
    projection of a state_dict or load_state_dict call (a host PACK over its E x kdim words)."""
    var e = spec.in_shape[key.layer].d[1]
    var kd = nn_mha_kdim(spec.xargs, key.layer)
    var cols = key.dims[1]
    var picks = List[Int](capacity=e * cols)
    for o in range(e):  # PACK: a projection's words in PyTorch's order (once a call)
        for j in range(cols):  # PACK: (as above)
            picks.append(_part_word(e, kd, key.part, o, j))
    return picks^


def _layer_tensor_names(layer: SeqLayer) -> List[String]:
    """The tensor suffixes of one layer (the door's `sequential_parameter_layers`): a linear / layer_norm / conv
    layer's ".weight" and, with a bias, ".bias"; a block layer's own names; none for a layer without parameters."""
    var out = List[String]()
    var code = layer.code
    if code == SEQ_LINEAR or code == SEQ_LAYER_NORM or code == SEQ_CONV2D or code == SEQ_CONV1D:
        out.append(String(".weight"))
        var bias = layer.a0 == 0 if code == SEQ_LAYER_NORM else (layer.a1 == 1 if code == SEQ_LINEAR else
                                                                 layer.args[4] == 1)
        if bias:
            out.append(String(".bias"))
    elif is_block(code):
        out = block_param_names(code, layer.args, 0)
    return out^


def _state_dict(slot: _SlotP, call: _CallP) raises:
    """state_dict / parameters / named_parameters (the door's `sequential_export_weights`): one MODEL_EXPORT_PARAMS
    transfer of params_ into PyTorch's layouts, then one RESULT field an entry of the plan (`_key_plan`: PyTorch's
    keys, order and shapes; lane w677), a normalization's num_batches_tracked an int64 scalar.
    parameters(recurse) / named_parameters(prefix, recurse, remove_duplicate): torch's arguments (`_params_form`)."""
    var form = _params_form(call)
    if form[0]:
        return  # recurse=False: a Sequential holds no parameter of its own (torch yields none)
    if _no_tensors(slot):
        return  # lane w716a: no entries, as torch's state_dict() of nn.Sequential(nn.ReLU()) and of nn.Sequential()
    # lane w677 (S6): before a fit the parameters a fit with the default seed starts from (`_state_program`)
    var initial = _state_program(slot, "state_dict")
    var spec = parse_model(slot[].prog, model_float_words(slot[].prog_scal))
    var lead = String("") if form[1].byte_length() == 0 else form[1] + "."
    var plan = _key_plan(slot, spec, lead, Dict[Int, String]())
    var exported = List[Float32](length=max(spec.n_params, 1), fill=0.0)
    _export_all(slot, call, Int(exported.unsafe_ptr()), initial)
    # lane w600a (S1, every language): parameters() / named_parameters() note their copies' key (the tensors' bytes in
    # order), so an optimizer handed those copies as arrays is refused in words (sequence/param_copy_registry.mojo);
    # state_dict() notes nothing. Lane w677: they yield PyTorch's parameters only (no running statistics, no
    # num_batches_tracked: buffers)
    var params_only = call[].block == _Q_PARAMETERS or call[].block == _Q_NAMED_PARAMETERS
    var key = param_copy_key_start()
    var count = 0
    for t in range(len(plan)):  # driver-loop: over the model's state_dict entries
        ref entry = plan[t]
        if params_only and _is_buffer(entry):
            continue
        if entry.slot == _SLOT_TRACKED:
            seq_result_append(call, _tracked_field(entry.name.copy(), _tracked(slot, entry.layer)))
            continue
        var bytes = _entry_words(spec, entry, Int(exported.unsafe_ptr()), 4)
        if params_only:
            key = param_copy_key_add(key, Int(bytes.unsafe_ptr()), 4 * entry.size())
            count += 1
        seq_result_append(call, seq_result_shaped(entry.name.copy(), MEMBER_F32, entry.dims, bytes^))
    if params_only:
        param_copy_note(key, count, Int(slot))  # forgotten when this model is freed (`_sequential_member` FREE)
    _ = exported.unsafe_ptr()


def _declared_width(slot: _SlotP, first: Int) -> Int:
    """The input width layer `first` declares (nn.Linear(784, 128)'s in_features, nn.LayerNorm(784)'s
    normalized_shape), `first` the model's sizing layer (`seq_width_layer`; -1: none, the width alone sizes nothing);
    0 when it declares none. One rule for state_dict before a fit and load_state_dict (lane w677a: each carried its
    own copy of the shape loop). Once per call, over the declared sizes (a few)."""
    var width = 0
    for k in range(len(slot[].desc.declared) if first >= 0 else 0):  # small-loop(the declared sizes still to check)
        ref want = slot[].desc.declared[k]
        if want.layer == first and (want.code == SEQ_DECL_SIZE_IN_FEATURES or want.code == SEQ_DECL_SIZE_NORMALIZED):
            width = want.size
    return width


def _width_sample(slot: _SlotP, width: Int, mut sample: List[Int]) -> Bool:
    """The sample shape and form a matrix X of `width` columns gives the model (`seq_sample_shape`'s rule, so the kept
    program is the one its fit and predict build): (width,) ranked when a layer asks for the ranked form, else the
    matrix form with none. Once per state_dict / load_state_dict of a model without parameters."""
    if not seq_needs_shape(slot[].desc):
        return False
    sample.append(width)
    return True


def _state_program(slot: _SlotP, what: String) raises -> Bool:
    """The kept program state_dict / load_state_dict read the tensors of; True when the model has no parameters yet.
    THE ONE RULE (lane w677, S6; audit w677a): a model's parameters before a fit are a function of its description,
    its input size and the fit's seed, nothing stored: state_dict() before a fit answers the parameters `fit(X, y)`
    with its default seed (seed=0) starts from, computed on request by the fit's own body (autograd/model.mojo
    model_init_params, through MODEL_EXPORT_PARAMS' initial form, `_export_all`), on the program the fit builds for
    that input size (`_program` with input_shape, or the first layer's declared width for a matrix X: fit's own
    (width, sample, ranked), `_fit` / `_fit_sample`), so the two are the same bits on every column; a float64 /
    float16 model's are those float32 words converted once, as its fit starts from them (seq_wide.mojo
    _init_params). A fit with another seed draws its own (PyTorch draws at construction from its global generator; our
    fit takes the seed). Nothing is kept, so a fit that follows pays nothing and initialises once, and each
    state_dict() before a fit pays one initialisation (only callers who ask). The model has no parameters of its own
    until a fit, a step or a load gives them. Built for the fitted inputs, else for input_shape, else for the size
    the first sized layer declares when no layer needs more of the sample's shape (`seq_width_layer`,
    `_declared_width`); otherwise refused in words,
    as PyTorch's Lazy modules (whose sizes come from the input) hold no tensor before their first forward. Once per
    call."""
    if slot[].has_params:
        _fitted_program(slot)
        return False
    if slot[].desc.has_shape:
        _program(slot, 0, slot[].desc.shape, True)
        return True
    var width = _declared_width(slot, seq_width_layer(slot[].desc))
    if width == 0:
        raise Error("ValueError: " + what + ": the model's parameters are made when its input size is known: give "
            + "Sequential input_shape=, or the first layer's in_features (nn.Linear(in_features, out_features)), or "
            + "fit it or call load_state_dict first (its layers take their sizes from the input, as PyTorch's Lazy "
            + "modules do)")
    var sample = List[Int]()
    var ranked = _width_sample(slot, width, sample)
    _program(slot, 0 if ranked else width, sample, ranked)
    return True


def _export_all(slot: _SlotP, call: _CallP, dst: Int, initial: Bool) raises:
    """Every tensor into `dst` (the program's n_params float32 words) in PyTorch's layouts, each at its params_ offset:
    the model's parameters, or (`initial`) the ones a fit with seed 0 starts from (MODEL_EXPORT_PARAMS' initial form,
    sequence/model_file_dispatch.mojo). One export call (a second only when the shape words were too few)."""
    var shapes = List[Int](length=4 * len(slot[].desc.layers) * _EXPORT_SHAPE_WORDS + 8, fill=0)
    var count = _export_once(slot, call, dst, shapes, initial)
    if count < 0:
        shapes = List[Int](length=-count, fill=0)
        count = _export_once(slot, call, dst, shapes, initial)
        if count < 0:
            raise Error("RuntimeError: Sequential state_dict shape result is still too small")


def _entry_words(spec: ModelSpec, entry: _Key, words: Int, item: Int) -> List[UInt8]:
    """The bytes of one state_dict entry (`item` bytes a word) from an export laid out as params_ (`words`: the
    float32 export, or the wide model's own words through `_wide_entry`): the slot's words as they are, or a cross
    attention's projection gathered into PyTorch's order (`_part_words`). Once per entry of a call."""
    var size = entry.size()
    var bytes = List[UInt8](length=max(item * size, 1), fill=0)
    if entry.part == _PART_WHOLE:
        if size > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(bytes.unsafe_ptr())),
                          src=_U8P(unsafe_from_address=words + item * entry.at), count=item * size)
        return bytes^
    var picks = _part_words(spec, entry)
    for j in range(len(picks)):  # PACK: a projection's words in PyTorch's order (once a call)
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(bytes.unsafe_ptr()) + item * j),
                      src=_U8P(unsafe_from_address=words + item * (entry.at + picks[j])), count=item)
    return bytes^


def _tracked_field(var name: String, value: Int) -> ResultArray:
    """num_batches_tracked as PyTorch holds it: an int64 scalar (a rank-0 RESULT field)."""
    var data = List[UInt8](length=8, fill=0)
    _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = Int64(value)
    var none = List[Int]()
    return seq_result_shaped(name^, MEMBER_I64, none, data^)


def _params_form(call: _CallP) raises -> Tuple[Bool, String]:
    """torch's arguments of parameters(recurse=True) and named_parameters(prefix='', recurse=True,
    remove_duplicate=True) (lane w600, S1; torch/nn/modules/module.py:2670, :2699): (True: recurse=False, which for a
    Sequential yields nothing, every parameter being a layer's; the prefix put with a '.' before every name).
    remove_duplicate is accepted: a Sequential shares no tensor between layers. state_dict (no values) answers
    (False, ""). Once per call."""
    var query = call[].block
    if query != _Q_PARAMETERS and query != _Q_NAMED_PARAMETERS:
        return (False, String(""))
    var recurse_at = 0 if query == _Q_PARAMETERS else 1
    var no_recurse = not seq_value_none(call, recurse_at) and not seq_value_truthy(call, recurse_at)
    var prefix = String("")
    if query == _Q_NAMED_PARAMETERS and not seq_value_none(call, 0):
        prefix = seq_value_text(call, 0, "prefix")
    return (no_recurse, prefix^)


def _export_once(slot: _SlotP, call: _CallP, dst: Int, mut shapes: List[Int], initial: Bool) raises -> Int:
    """One MODEL_EXPORT_PARAMS call; `initial` (lane w677): its initial form, the seed-0 parameters (no params_)."""
    var ints: List[Int] = [len(slot[].prog), len(shapes)]
    for k in range(len(slot[].prog)):  # driver-loop: over the description words (model structure)
        ints.append(slot[].prog[k])
    var addresses: List[Int] = [Int(slot[].params.unsafe_ptr()), dst, Int(shapes.unsafe_ptr())]
    if initial:
        addresses[0] = 0
        ints.append(0)  # the seed's low and high words: fit's default seed 0
        ints.append(0)
    var count = xseq_neural_run_call(_entry(call), MODEL_EXPORT_PARAMS, addresses, ints, slot[].prog_scal)
    _ = len(shapes)
    _ = slot[].params.unsafe_ptr()
    return count


def _params_live(slot: _SlotP, call: _CallP) raises:
    """A standalone optimizer's view of THIS model's own parameter storage (lane w600 S1, rewritten by w600a: the
    module note of sequence/module_params_words.mojo; `opt = Adam(model.parameters()); opt.step(grads)` updates this
    model). Reached only by training/module_live_params.mojo's TRANSFORM call (query LIVE_QUERY, no schema row), after
    the member's settle (`_sequential_member`: a training session's parameters are in params_ first, as for every
    method that is not a step). The optimizer's own call holds this state's lock for the whole step (the C root's
    `_call_locks`: an optimizer's calls lock the states it holds), so params_ does not move between the VIEW, the step
    that writes it in place and the DONE.
      LAYOUT (once, at bind): params_' address and length, the layout key, and per tensor its offset, rank, dims and
             PyTorch layout blocks (`wi_torch_blocks`), the dims in the model's own layout (`_expected(...,
             WI_LAYOUT_NATIVE)` and `_slot_offset`, what the compiled fit's Adafactor and LAMB read: the same storage, the same tensor boundaries), in state_dict order.
      VIEW   (per step): params_' address and length and the layout key. NOTHING IS COPIED: the step writes params_
             in place, exactly the storage `fit`, `train_step` and `apply_gradients` update.
      DONE   (per step, after the write): the resident weight token renewed, so the next predict uploads the new
             weights (as load_state_dict and apply_gradients do). Nothing else of the model changes.
    Per step: two member calls, one compare of a few description words for the key (a driver loop over the
    description, never over parameters), no allocation, no transfer. A float64 or float16 model is refused in words:
    the standalone optimizers step float32 storage only, as for arrays (the compiled fit trains those dtypes)."""
    var o = _options(call)
    if o[1] < LIVE_WORDS_VIEW:
        raise Error("RuntimeError: mojolearn core: the live parameter call packed " + String(o[1]) + " words, not "
            + String(LIVE_WORDS_VIEW))
    var w = _F64P(unsafe_from_address=o[0])
    var op = Int(w[unsafe_offset=LIVE_W_OP])
    var answer = _I64P(unsafe_from_address=Int(w[unsafe_offset=LIVE_W_ANSWER]))
    if op == LIVE_OP_SETTLE:
        # lane w605: params_to_host(): the training session's parameters into params_ (one download; nothing when
        # the model holds no session)
        _settle(slot, _entry(call))
        return
    if op == LIVE_OP_LAYOUT or op == LIVE_OP_VIEW or op == LIVE_OP_DONE:
        # these read or renew params_ itself: a held training session settles first (as every method but the steps)
        _settle(slot, _entry(call))
        if slot[].w_session != 0:
            _wide_settle(slot)
    if op == LIVE_OP_DONE:
        slot[].token = seq_resident_token()
        return
    if op == LIVE_OP_STEP and _live_phase(w, o[1]) == LIVE_PHASE_RELEASE:
        # lane w605a: the optimizer's block released in this model's library whatever the model has become since
        # (another dtype, no parameters, other layers): nothing of the model is read, checked or settled
        _live_entry(slot, call, op, w, answer, Int64(0))
        return
    if slot[].wide != MEMBER_F32:
        raise Error("TypeError: an optimizer given model.parameters() steps a float32 Sequential's parameters in "
            + "place; this model is " + wide_dtype_name(slot[].wide) + ": train it with configure and fit or "
            + "train_step, which run in " + wide_dtype_name(slot[].wide) + ", or call .to(dtype='float32') first")
    if not slot[].has_params:
        if op == LIVE_OP_OPEN or op == LIVE_OP_STEP:
            # lane w605: an optimizer bound to this model's tensors steps it; it has none now (re-created by
            # compile without parameters): the words of a changed model (training/module_live_params.mojo)
            raise Error("RuntimeError: Sequential: the model an optimizer was bound to has no parameters now; make "
                + "a new optimizer over model.parameters()")
        # no parameters yet (a model not fitted, stepped or loaded): the optimizer binds at its first step and refuses
        # that step in its own words if the model still has none (training/module_live_params.mojo)
        answer[unsafe_offset=LIVE_A_PARAMS] = Int64(0)
        answer[unsafe_offset=LIVE_A_COUNT] = Int64(0)
        answer[unsafe_offset=LIVE_A_KEY] = Int64(0)
        answer[unsafe_offset=LIVE_A_TENSORS] = Int64(0)
        return
    # (the fitted program without `_fitted_program`'s count check: a step on a changed model is refused by its key, in
    # `_live_entry`'s words; a bind is checked at LAYOUT below)
    _program(slot, 0 if slot[].ranked else slot[].n_features, slot[].sample, slot[].ranked)
    # the layout key: the description words the parameter layout is built from (layers, widths, the input width)
    var h = UInt64(1469598103934665603)
    for k in range(len(slot[].prog)):  # driver-loop: over the description words (model structure)
        h = (h ^ UInt64(slot[].prog[k] & 0x7FFFFFFFFFFFFFFF)) * UInt64(1099511628211)
    answer[unsafe_offset=LIVE_A_PARAMS] = Int64(Int(slot[].params.unsafe_ptr()))
    answer[unsafe_offset=LIVE_A_COUNT] = Int64(len(slot[].params))
    answer[unsafe_offset=LIVE_A_KEY] = (h >> 1).cast[DType.int64]()
    if op == LIVE_OP_VIEW:
        return
    if op == LIVE_OP_OPEN or op == LIVE_OP_STEP:
        if o[1] < LIVE_WORDS:
            raise Error("RuntimeError: mojolearn core: the live step call packed " + String(o[1]) + " words, not "
                + String(LIVE_WORDS))
        _live_entry(slot, call, op, w, answer, answer[unsafe_offset=LIVE_A_KEY])
        return
    if op != LIVE_OP_LAYOUT:
        raise Error("RuntimeError: mojolearn core: unknown live parameter operation " + String(op))
    _params_held(len(slot[].params), slot[].prog_params)  # lane w703e: every offset below lies in params_ (once a bind)
    var spec = parse_model(slot[].prog, model_float_words(slot[].prog_scal))
    var capacity = Int(w[unsafe_offset=LIVE_W_CAPACITY])
    var sh = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(w[unsafe_offset=LIVE_W_SHAPES]))
    var needed = 0
    var tensors = 0
    # lane w677a: the tensors parameters() yields, in its order (state_dict's plan, `_key_plan`, without the buffers):
    # every params_ slot before, so the optimizer also stepped a batch norm's running statistics (a weight decay moved
    # them) and a parameter group's tensor count (torch's `len(list(m.parameters()))`, which parameters() no longer
    # counts the buffers in) named other tensors; a MultiheadAttention without bias registers no bias (PyTorch), and
    # one with kdim keeps its in_proj ONE tensor here (its three PyTorch projections are not contiguous in params_)
    var plan = _key_plan(slot, spec, String(""), Dict[Int, String]())
    for t in range(len(plan)):  # driver-loop: over the model's parameters (model structure, once per bind)
        ref entry = plan[t]
        if _is_buffer(entry) or (entry.part != _PART_WHOLE and entry.part != 0):
            continue
        var dims = _expected(spec, entry.layer, entry.slot, WI_LAYOUT_NATIVE)
        # lane w703a: how PyTorch lays the tensor out (THE LAYOUT WORD of sequence/module_params_words.mojo), from the
        # layer's kind: the optimizer's state_dict answers and takes its buffers so, a square weight like any other
        var blocks = wi_torch_blocks(spec, entry.layer, entry.slot)
        var words = LIVE_SHAPE_HEAD + len(dims) + len(blocks)
        if needed + words <= capacity:
            sh[unsafe_offset=needed] = _slot_offset(spec, entry.layer, entry.slot)
            sh[unsafe_offset=needed + 1] = len(dims)
            sh[unsafe_offset=needed + 2] = len(blocks) // LIVE_BLOCK_WORDS
            for k in range(len(dims)):  # small-loop(the tensor's rank)
                sh[unsafe_offset=needed + LIVE_SHAPE_HEAD + k] = dims[k]
            for k in range(len(blocks)):  # small-loop(at most two layout blocks)
                sh[unsafe_offset=needed + LIVE_SHAPE_HEAD + len(dims) + k] = blocks[k]
        needed += words
        tensors += 1
    answer[unsafe_offset=LIVE_A_TENSORS] = Int64(tensors) if needed <= capacity else Int64(-needed)


def _live_entry(slot: _SlotP, call: _CallP, op: Int, w: _F64P, answer: _I64P, key: Int64) raises:
    """lane w605 (sequence/module_params_words.mojo THE STEP IN THE MODEL'S OWN LIBRARY): LIVE_OP_OPEN / LIVE_OP_STEP
    forwarded to this model's entry (MODEL_LIVE_STEP: sequence/model_live_device.mojo on a GPU column, the session
    opened or continued there; sequence/model_live_host.mojo on the CPU column, params_ in place), with the session's
    words as a train_step sends them: the held session continued (a planned one, or one of another parameter count,
    settled first: a step on one device), else a new token. A STEP is refused when this model's float count or layout
    key is not the one its optimizer was bound under. Per call: the kept address and word lists refilled in place (no
    allocation after the first call), one model-entry call, no transfer here."""
    var n = len(slot[].params)
    var entry = _entry(call)
    var req = 0
    var req_n = 0
    # lane w605a: only OPEN and the STEP phase touch the model's session (open, continue, or settle one of another
    # plan or count first); a state read or write, a gradient's move and the block's release read the block only, so
    # they never settle the model (a state_dict after steps downloads the optimizer's state, not the parameters)
    var phase = _live_phase(w, LIVE_WORDS) if op == LIVE_OP_STEP else -1
    var stepping = op == LIVE_OP_OPEN or phase == LIVE_PHASE_STEP
    if op == LIVE_OP_STEP:
        req = Int(w[unsafe_offset=LIVE_W_REQUEST])
        req_n = Int(w[unsafe_offset=LIVE_W_REQUEST_COUNT])
        if req == 0 or req_n < LS_HEAD + LS_M_KEY + 1:
            raise Error("RuntimeError: mojolearn core: the live step call names no request")
        var rq = _I64P(unsafe_from_address=req)
        if phase == LIVE_PHASE_RELEASE:
            n = Int(rq[unsafe_offset=LS_HEAD + LS_M_N])  # the model entry checks the request's first model by its own count
        elif Int(rq[unsafe_offset=LS_HEAD + LS_M_N]) != n or rq[unsafe_offset=LS_HEAD + LS_M_KEY] != key:
            raise Error("RuntimeError: Sequential: the parameters of the model an optimizer was bound to are no "
                + "longer its tensors (" + String(n) + " values now, " + String(Int(rq[unsafe_offset=LS_HEAD + LS_M_N]))
                + " then: its layers or its input width changed); make a new optimizer over model.parameters()")
    if stepping and slot[].session_token != 0 and (len(slot[].session_devices) > 0 or slot[].session_shards != 0
                                                   or slot[].session_count != n):
        _session_end(slot, entry, True)
    var continuing = slot[].session_token != 0
    var token = slot[].session_token if continuing else seq_resident_token()
    if op == LIVE_OP_STEP:
        # the request's first model is this one: its owner word and session token, written into the optimizer's
        # request (its scratch, refilled every call)
        var rq = _I64P(unsafe_from_address=req)
        rq[unsafe_offset=LS_HEAD + LS_M_OWNER] = Int64(Int(slot))
        rq[unsafe_offset=LS_HEAD + LS_M_TOKEN] = Int64(token)
    var n_ok = len(slot[].moment) == n and len(slot[].variance) == n
    ref addresses = slot[].s_addr
    addresses.clear()
    addresses.append(Int(w[unsafe_offset=LIVE_W_ANSWER]))
    addresses.append(Int(slot[].params.unsafe_ptr()))
    addresses.append(Int(slot[].moment.unsafe_ptr()) if n_ok else 0)
    addresses.append(Int(slot[].variance.unsafe_ptr()) if n_ok else 0)
    addresses.append(Int(slot[].third.unsafe_ptr()) if len(slot[].third) == n else 0)
    addresses.append(req)
    addresses.append(req_n)
    addresses.append(Int(w[unsafe_offset=LIVE_W_FLOATS]) if op == LIVE_OP_STEP else 0)
    addresses.append(Int(w[unsafe_offset=LIVE_W_FLOATS_COUNT]) if op == LIVE_OP_STEP else 0)
    ref ip = slot[].s_ip
    ip.clear()
    ip.append(op)
    ip.append(Int(slot))
    ip.append(token)
    ip.append(n)
    ip.append(1 if continuing else 0)
    var held = xseq_neural_run_call(entry, MODEL_LIVE_STEP, addresses, ip, List[Float64]())
    _ = slot[].params.unsafe_ptr()
    _ = slot[].moment.unsafe_ptr()
    _ = slot[].variance.unsafe_ptr()
    _ = slot[].third.unsafe_ptr()
    if held == 1 and not continuing:
        # the session (a GPU column's) holds this model's parameters from now: params_ is stale until it settles
        slot[].session_token = token
        slot[].session_count = n
        slot[].session_devices.clear()
        slot[].session_shards = 0
    elif held == 0 and op == LIVE_OP_STEP and Int(_I64P(unsafe_from_address=req)[unsafe_offset=LS_PHASE]) == LIVE_PHASE_STEP:
        slot[].token = seq_resident_token()  # the CPU column wrote params_ in place: the predict's kept blocks go
    answer[unsafe_offset=LIVE_A_OWNER] = Int64(Int(slot))
    answer[unsafe_offset=LIVE_A_TOKEN] = Int64(slot[].session_token)


def _live_phase(w: _F64P, words: Int) -> Int:
    """lane w605a: the LS_PHASE of a LIVE_OP_STEP call's request (-1 when the call packed no request)."""
    if words < LIVE_WORDS or Int(w[unsafe_offset=LIVE_W_REQUEST]) == 0 or Int(w[unsafe_offset=LIVE_W_REQUEST_COUNT]) <= LS_PHASE:
        return -1
    return Int(_I64P(unsafe_from_address=Int(w[unsafe_offset=LIVE_W_REQUEST]))[unsafe_offset=LS_PHASE])


def _npy_of(dtype: Int) raises -> Tuple[Int, Int]:
    """(the import record's dtype number, item size) of a weight's MEMBER dtype (float16, bfloat16, float32,
    float64; autograd/weight_import.mojo [5])."""
    if dtype == MEMBER_F32:
        return (_NPY_FLOAT32, 4)
    if dtype == MEMBER_F64:
        return (_NPY_FLOAT64, 8)
    if dtype == SEQ_DTYPE_F16:
        return (_NPY_HALF, 2)
    if dtype == SEQ_DTYPE_BF16:
        return (_WI_BF16, 2)
    raise Error("TypeError: a weight must be a float16, bfloat16, float32 or float64 array")


def _record_into(mut records: List[Int], layer: Int, which: Int, addr: Int, npy: Int, item: Int, dims: List[Int]):
    """One import record (autograd/weight_import.mojo: target, slot, layout TORCH, address, offset 0, dtype, item
    size, rank, dims, stride unit C, strides)."""
    _record_layout(records, layer, which, WI_LAYOUT_TORCH, addr, npy, item, dims)


def _record_layout(mut records: List[Int], layer: Int, which: Int, layout: Int, addr: Int, npy: Int, item: Int,
                   dims: List[Int]):
    """`_record_into` with the record's layout word (lane w677: WI_LAYOUT_NATIVE for a cross attention's in_proj the
    load assembles in params_' own layout)."""
    records.append(layer)
    records.append(which)
    records.append(layout)
    records.append(addr)
    records.append(0)
    records.append(npy)
    records.append(item)
    records.append(len(dims))
    for k in range(len(dims)):  # small-loop(the weight's rank)
        records.append(dims[k])
    records.append(0)
    for _ in range(len(dims)):  # small-loop(the weight's rank)
        records.append(0)


def _load_names(call: _CallP, mut prefix: String, mut renamed: Dict[Int, String]) raises:
    """load_state_dict's VALUES [_LV_PREFIX] prefix and [_LV_NAMES] names (a module's keys start with prefix + its
    name, else its index: lane w677, the module index state_dict names it by), their words and refusals (lane
    audit-wide moved them here from `_load_state_dict`, so a float64 / float16 model's exact load,
    `_wide_load_state_dict`, names its tensors the same way). Once a load."""
    if not seq_value_none(call, _LV_PREFIX):
        prefix = seq_value_text(call, _LV_PREFIX, "prefix")
    # names: {name: layer index} (a C dict maps texts to numbers)
    if not seq_value_none(call, _LV_NAMES):
        if seq_value_kind(call, _LV_NAMES) != SCHEMA_VALUE_DICT:
            raise Error("TypeError: names must be a dict of layer index to name")
        var v = seq_value_at(call, _LV_NAMES)
        if len(v[].texts) == len(v[].keys) and len(v[].keys) > 0 and v[].texts[0].byte_length() > 0:
            # leftovers3 (nn2a2 doubt): Python's form {layer index: name}: the C DICT's keys are the indices' decimal
            # texts and its values the names (ABI 13 text values)
            for j in range(len(v[].keys)):  # small-loop(the renamed layers)
                try:
                    renamed[Int(atol(v[].keys[j]))] = v[].texts[j].copy()
                except:
                    raise Error("TypeError: names must be a dict of layer index to name")
        else:
            # the inverted form {name: layer index} (a C dict of numbers)
            for j in range(len(v[].keys)):  # small-loop(the renamed layers)
                renamed[Int(v[].numbers[j])] = v[].keys[j].copy()


#: load_state_dict's VALUES (core/schema/nn_sequential.json, lane w677: PyTorch's (state_dict, strict, assign), then
#: Mojolearn's keyword-only source, names, prefix)
comptime _LV_STATE = 0
comptime _LV_STRICT = 1
comptime _LV_ASSIGN = 2
comptime _LV_SOURCE = 3
comptime _LV_NAMES = 4
comptime _LV_PREFIX = 5


struct _Loaded(Movable):
    """What a load read (the wide model's exact load re-places its tensors from it): the plan in PyTorch's order and,
    per entry, the mapping's array that gave it (-1: none)."""
    var plan: List[_Key]
    var given: List[Int]

    def __init__(out self, var plan: List[_Key], var given: List[Int]):
        self.plan = plan^
        self.given = given^


def _quoted_keys(keys: List[String]) -> String:
    """PyTorch's list of keys in its load_state_dict error: each in double quotes, ', ' between
    (torch/nn/modules/module.py load_state_dict)."""
    var text = String("")
    for k in range(len(keys)):  # driver-loop: over the keys of a refusal (once per refused load)
        if k > 0:
            text += ", "
        text += "\"" + keys[k] + "\""
    return text^


def _text_list_field(var name: String, items: List[String]) -> ResultArray:
    """A TEXT RESULT field of `items`, each NUL-ended (a list of str: formats/single_cell_data.mojo `_text_field`)."""
    var total = 0
    for i in range(len(items)):  # driver-loop: over the keys (once per load)
        total += items[i].byte_length() + 1
    var bytes = List[UInt8](capacity=max(total, 1))
    for i in range(len(items)):  # driver-loop: over the keys
        var view = items[i].as_bytes()
        for k in range(len(view)):  # small-loop(one key's bytes)
            bytes.append(view[k])
        bytes.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 1, len(items), 0, bytes^)


def _source_count(dtype: Int, data: Int, name: String) raises -> Int:
    """num_batches_tracked from the mapping's array or the file's tensor (`dtype` its MEMBER code: the safetensors
    reader's ST_* words are the same codes) at `data`: PyTorch copies the value into its int64 buffer (a float value
    truncated, as Tensor.copy_ does). Its one value: the shape was checked with the other tensors' (a 0-d array, or 1-d
    of one value as PyTorch's load takes it; lane w677a). A file's int64 is read as stored (was not read)."""
    if dtype == MEMBER_I64:
        return Int(_I64P(unsafe_from_address=data)[unsafe_offset=0])
    if dtype == MEMBER_I32:
        return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=data)[unsafe_offset=0])
    if dtype == MEMBER_F64:
        return Int(_F64P(unsafe_from_address=data)[unsafe_offset=0])
    if dtype == MEMBER_F32:
        return Int(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=data)[unsafe_offset=0])
    raise Error("TypeError: " + name + " must be an integer or float array")


def _unexpected_text(keys: List[String]) -> String:
    """PyTorch's message of the keys a strict load does not expect (a refused load only)."""
    return "Unexpected key(s) in state_dict: " + _quoted_keys(keys) + ". "


def _load_refusal(errors: List[String]) -> Error:
    """PyTorch's refusal of a state_dict, one line a message (a refused load only)."""
    var text = String("RuntimeError: Error(s) in loading state_dict for Sequential:")
    for k in range(len(errors)):  # driver-loop: over the refusal's messages
        text += "\n\t" + errors[k]
    return Error(text^)


def _load_state_dict(slot: _SlotP, call: _CallP) raises -> _Loaded:
    """load_state_dict(state_dict, strict=True, assign=False, *, source, names, prefix) as PyTorch's
    (torch/nn/modules/module.py load_state_dict; lane w677, S6): the plan's keys (`_key_plan`, state_dict's names)
    matched against the source's in one pass each way (a name table built once); with `strict` a missing or an
    unexpected key, and with either a size mismatch, refused in PyTorch's words (shapes as tuples); every tensor
    checked before any is written (PyTorch copies the others first, then raises); a tensor the source does not give
    keeps the model's value (its parameters, or before a fit the initial ones, `_export_all`), a num_batches_tracked
    it does not give its count (PyTorch's load of a mapping without version metadata, batchnorm.py
    _load_from_state_dict); the tensors converted into the model's float32 (float64 rounded once, float16 and
    bfloat16 exactly); assign=True is `_load_to`'s, which places them in their own dtype. Answers (missing_keys,
    unexpected_keys) as two lists of str. The safetensors file is read by the core's reader
    (transformer/safetensors_core.mojo; float16 and bfloat16 widened exactly, a num_batches_tracked's int64 read as
    stored: lane w677a). After the load: the predict's device-resident weights are renewed (`slot[].token`: the next
    predict or forward uploads the loaded words, on every device), a held training session was settled first
    (`_settle`), and the training state starts anew (fit_state dropped: the configured optimizer's moments and step
    count start at the next fit or step; PyTorch's load_state_dict leaves the optimizer, a separate object, as it
    was: load its state with the optimizer's own load_state_dict; a standalone optimizer bound to parameters() keeps
    its own state and steps the loaded words). Once per call."""
    var path_given = seq_value_kind(call, _LV_STATE) == SCHEMA_VALUE_TEXT
    var kind = String("safetensors") if path_given else String("torch")
    if not seq_value_none(call, _LV_SOURCE):
        kind = seq_value_text(call, _LV_SOURCE, "source")
    if kind != "torch" and kind != "safetensors":
        raise Error("ValueError: source must be 'torch' or 'safetensors'")
    if (kind == "safetensors") != path_given:
        raise Error("TypeError: safetensors takes a path; torch takes a mapping of names to tensors")
    var prefix = String("")
    var renamed = Dict[Int, String]()
    _load_names(call, prefix, renamed)
    var strict = seq_value_truthy(call, _LV_STRICT) if not seq_value_none(call, _LV_STRICT) else True
    # the source's names, once
    var held = List[String]()
    var by_name = Dict[String, Int]()
    var ck = StCheckpoint()
    if path_given:
        ck = st_checkpoint_open(seq_value_text(call, _LV_STATE, "state_dict"))
        st_checkpoint_index(ck)
        for k in range(len(ck.names)):  # driver-loop: over the file's tensor names (once per load)
            held.append(ck.names[k].copy())
            by_name[ck.names[k]] = k
    else:
        for k in range(call[].array_count):  # driver-loop: over the mapping's tensors (once per load)
            var name = seq_array_key(call, k)
            held.append(name.copy())
            by_name[name] = k
    if _no_tensors(slot):
        # lane w716a: nothing to load, as torch: an empty mapping loads, every key given is an unexpected one; the
        # model keeps no state of it (forward sizes such a model by each X)
        if path_given:
            st_checkpoint_close(ck)
        if strict and len(held) > 0:
            var errors: List[String] = [_unexpected_text(held)]
            raise _load_refusal(errors)
        seq_result_append(call, _text_list_field(String("missing_keys"), List[String]()))
        seq_result_append(call, _text_list_field(String("unexpected_keys"), held))
        return _Loaded(List[_Key](), List[Int]())
    # the sample shape and width the weights are sized for (the door :154-174): the fitted ones, input_shape, or the
    # first tensor's (a linear's (out_features, in_features), a layer norm's (width,))
    var sample = List[Int]()
    var ranked = False
    var width = 0
    if slot[].has_params and slot[].n_features > 0:
        sample = slot[].sample.copy()
        ranked = slot[].ranked
        width = slot[].n_features
    else:
        var first = seq_width_layer(slot[].desc)
        var declared = _declared_width(slot, first)
        if slot[].desc.has_shape:
            sample = slot[].desc.shape.copy()
            ranked = True
        elif first < 0:
            raise Error("ValueError: load_state_dict: set input_shape on a model whose layers take their sizes from the "
                + "sample's shape (reshape, permute, flatten, convolution, pooling, attention)")
        elif declared > 0:
            # lane w677a: the first layer's declared in_features sizes the model as it sizes state_dict() before a fit
            # (`_state_program`), so a mapping without that tensor is answered in PyTorch's words (a missing key), not
            # refused for lacking the tensor that would have sized it
            width = declared
        else:
            ref layer = slot[].desc.layers[first]
            var head = renamed[layer.module] if layer.module in renamed else String(layer.module)
            var name = prefix + head + layer.path + _layer_tensor_names(layer)[0]
            if not (name in by_name):
                raise Error("ValueError: load_state_dict: the source has no tensor '" + name + "', which sizes the "
                    + "model (give input_shape= to load without it)")
            var dims = List[Int]()
            if path_given:
                var sizing = st_checkpoint_read(ck, name, String("widen"))
                for j in range(len(sizing.shape)):  # small-loop(the weight's rank)
                    dims.append(sizing.shape[j])
            else:
                seq_array_dims_into(seq_array(call, by_name[name]), dims)
            var linear = layer.code == SEQ_LINEAR
            if len(dims) != (2 if linear else 1):
                raise Error("ValueError: load_state_dict: '" + name + "' has the wrong shape for layer "
                    + String(first) + (" (linear): expected (out_features, in_features)" if linear
                    else " (layer_norm): expected (width,)"))
            width = dims[1] if linear else dims[0]
        if not ranked:
            ranked = _width_sample(slot, width, sample)
    _program(slot, 0 if ranked else width, sample, ranked)
    _settle(slot, _entry(call))
    var spec = parse_model(slot[].prog, model_float_words(slot[].prog_scal))
    var plan = _key_plan(slot, spec, prefix, renamed)
    # ONE PASS each way over the names (PyTorch's missing and unexpected keys)
    var want = Dict[String, Int]()
    for t in range(len(plan)):  # driver-loop: over the plan's entries (once per load)
        want[plan[t].name] = t
    var given = List[Int](length=len(plan), fill=-1)
    var unexpected = List[String]()
    for k in range(len(held)):  # driver-loop: over the source's names (once per load)
        if held[k] in want:
            given[want[held[k]]] = k
        else:
            unexpected.append(held[k].copy())
    var missing = List[String]()
    var sizes = List[String]()
    var tensors = List[StTensor]()
    var tensor_of = List[Int](length=len(plan), fill=-1)
    for t in range(len(plan)):  # driver-loop: over the plan's entries (once per load)
        ref entry = plan[t]
        if given[t] < 0:
            if entry.slot != _SLOT_TRACKED:
                missing.append(entry.name.copy())
            continue
        var dims = List[Int]()
        if path_given:
            # (lane w677a: a file's num_batches_tracked is read too, the reader's int64 as stored; a weight that is
            # not floating was read as float32 words before)
            tensors.append(st_checkpoint_read(ck, entry.name, String("widen")))
            tensor_of[t] = len(tensors) - 1
            ref ft = tensors[len(tensors) - 1]
            for j in range(len(ft.shape)):  # small-loop(the weight's rank)
                dims.append(ft.shape[j])
            if entry.slot != _SLOT_TRACKED and ft.dtype != ST_F32:
                raise Error("TypeError: a weight must be a float16, bfloat16 or float32 tensor: " + entry.name)
        else:
            var a = seq_array(call, given[t])
            if a.column_major:
                raise Error("TypeError: a weight must be C-contiguous: " + entry.name)
            seq_array_dims_into(a, dims)
        if entry.slot == _SLOT_TRACKED:
            # PyTorch's 0-d buffer takes a 0-d tensor or a one-element 1-d one (torch/nn/modules/module.py
            # _load_from_state_dict, "loading 1-dim tensor from 0.3.*"); any other shape is a size mismatch, listed
            # with the others (lane w677a: it was a refusal of its own, raised after the other checks)
            if not (len(dims) == 0 or (len(dims) == 1 and dims[0] == 1)):
                sizes.append("size mismatch for " + entry.name + ": copying a param with shape " + wi_shape_str(dims)
                    + " from checkpoint, the shape in current model is " + wi_shape_str(entry.dims) + ".")
            continue
        if dims != entry.dims:
            sizes.append("size mismatch for " + entry.name + ": copying a param with shape " + wi_shape_str(dims)
                + " from checkpoint, the shape in current model is " + wi_shape_str(entry.dims) + ".")
    if path_given:
        st_checkpoint_close(ck)
    # PyTorch's order of the messages: the missing keys, the unexpected keys (strict only), then the size mismatches
    var errors = List[String]()
    if strict and len(missing) > 0:
        errors.append("Missing key(s) in state_dict: " + _quoted_keys(missing) + ". ")
    if strict and len(unexpected) > 0:
        errors.append(_unexpected_text(unexpected))
    for k in range(len(sizes)):  # driver-loop: over the size mismatches (a refused load only)
        errors.append(sizes[k].copy())
    if len(errors) > 0:
        raise _load_refusal(errors)
    # every params_ slot gets one record: the source's tensor, else the model's value from `base` (a slot the plan
    # has no key for too: a MultiheadAttention's zero biases without bias)
    var covered = List[Bool](length=WI_MAX_SLOTS * spec.n_layers(), fill=False)
    var need_base = len(missing) > 0
    for t in range(len(plan)):  # driver-loop: over the plan's entries
        if plan[t].slot >= 0:
            covered[WI_MAX_SLOTS * plan[t].layer + plan[t].slot] = True
    for i in range(spec.n_layers()):  # driver-loop: over the records (model structure)
        for s in range(_slots(spec, i)):  # small-loop(at most WI_MAX_SLOTS tensors of a record)
            need_base = need_base or not covered[WI_MAX_SLOTS * i + s]
    var base = List[Float32]()
    if need_base:
        if slot[].has_params:
            _params_held(len(slot[].params), spec.n_params)  # (the model's own values are read below)
        base = List[Float32](length=max(spec.n_params, 1), fill=0.0)
        _export_all(slot, call, Int(base.unsafe_ptr()), not slot[].has_params)
    var records = List[Int]()
    var names = List[String]()
    var flats = List[List[Float32]]()  # the cross attentions' in_proj in params_' layout (kept past the import)
    var counts_given = List[Int](length=len(slot[].desc.layers), fill=0)
    var counts_set = List[Bool](length=len(slot[].desc.layers), fill=False)
    for t in range(len(plan)):  # driver-loop: over the plan's entries (once per load)
        ref entry = plan[t]
        if entry.slot == _SLOT_TRACKED:
            if given[t] >= 0:
                if path_given:
                    ref ft = tensors[tensor_of[t]]
                    counts_given[entry.layer] = _source_count(ft.dtype, Int(ft.data.unsafe_ptr()), entry.name)
                else:
                    var a = seq_array(call, given[t])
                    counts_given[entry.layer] = _source_count(a.dtype, a.data, entry.name)
                counts_set[entry.layer] = True
            continue
        if entry.part != _PART_WHOLE:
            if entry.part != 0:
                continue  # the three projections are assembled once, at the first (below)
            # the in_proj in params_' layout: the model's words, then each given projection placed in PyTorch's order
            var native = _expected(spec, entry.layer, 0, WI_LAYOUT_NATIVE)
            var n = 1
            for k in range(len(native)):  # small-loop(the slot's rank)
                n *= native[k]
            var flat = List[Float32](length=max(n, 1), fill=0.0)
            if need_base:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(flat.unsafe_ptr())),
                              src=_U8P(unsafe_from_address=Int(base.unsafe_ptr()) + 4 * entry.at), count=4 * n)
            for q in range(t, min(t + 3, len(plan))):  # small-loop(the three projections, adjacent in the plan)
                ref part = plan[q]
                if part.layer != entry.layer or part.part == _PART_WHOLE or given[q] < 0:
                    continue
                var values = List[Float32]()
                if path_given:
                    ref ft = tensors[tensor_of[q]]
                    values = List[Float32](length=part.size(), fill=0.0)
                    unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(values.unsafe_ptr())),
                                  src=_U8P(unsafe_from_address=Int(ft.data.unsafe_ptr())), count=4 * part.size())
                else:
                    seq_array_f32_into(seq_array(call, given[q]), values, part.name)
                var picks = _part_words(spec, part)
                for j in range(len(picks)):  # PACK: a projection's words into params_' layout (once a load)
                    flat[picks[j]] = values[j]
            _record_layout(records, entry.layer, 0, WI_LAYOUT_NATIVE, Int(flat.unsafe_ptr()), _NPY_FLOAT32, 4, native)
            names.append(entry.name.copy())
            flats.append(flat^)
            continue
        if given[t] < 0:
            _record_into(records, entry.layer, entry.slot, Int(base.unsafe_ptr()) + 4 * entry.at, _NPY_FLOAT32, 4,
                         entry.dims)
        elif path_given:
            _record_into(records, entry.layer, entry.slot, Int(tensors[tensor_of[t]].data.unsafe_ptr()),
                         _NPY_FLOAT32, 4, entry.dims)
        else:
            var a = seq_array(call, given[t])
            var npy = _npy_of(a.dtype)
            _record_into(records, entry.layer, entry.slot, a.data, npy[0], npy[1], entry.dims)
        names.append(entry.name.copy())
    for i in range(spec.n_layers()):  # driver-loop: over the records (model structure)
        for s in range(_slots(spec, i)):  # small-loop(at most WI_MAX_SLOTS tensors of a record)
            if not covered[WI_MAX_SLOTS * i + s]:
                _record_into(records, i, s, Int(base.unsafe_ptr()) + 4 * _slot_offset(spec, i, s), _NPY_FLOAT32, 4,
                             _expected(spec, i, s, WI_LAYOUT_TORCH))
                names.append(String(i) + "." + String(s))
    # num_batches_tracked: the source's, else the count so far (read before the training state is dropped below)
    var bn = List[Int](length=len(slot[].desc.layers), fill=0)
    for t in range(len(plan)):  # driver-loop: over the plan's entries
        if plan[t].slot == _SLOT_TRACKED:
            var layer = plan[t].layer
            bn[layer] = counts_given[layer] if counts_set[layer] else _tracked(slot, layer)
    var params = List[Float32](length=slot[].prog_params, fill=0.0)
    var text = List[UInt8]()
    var ints: List[Int] = [len(slot[].prog), len(records), len(names)]
    for k in range(len(slot[].prog)):  # driver-loop: over the description words (model structure)
        ints.append(slot[].prog[k])
    for k in range(len(records)):  # driver-loop: over the import records (metadata words)
        ints.append(records[k])
    for k in range(len(names)):  # driver-loop: over the tensor names
        var bytes = names[k].as_bytes()
        for i in range(len(bytes)):  # small-loop(the bytes of one tensor name)
            text.append(bytes[i])
        ints.append(len(bytes))
    if len(text) == 0:
        text.append(0)
    var counts = List[Int](length=3, fill=0)
    var addresses: List[Int] = [Int(params.unsafe_ptr()), Int(text.unsafe_ptr()), Int(counts.unsafe_ptr())]
    _ = xseq_neural_run_call(_entry(call), MODEL_IMPORT_PARAMS, addresses, ints, slot[].prog_scal)
    _ = tensors^  # the read tensors' bytes are read by the transfer above
    _ = flats^  # (and the assembled projections')
    _ = base.unsafe_ptr()  # (and the model's own values')
    _ = len(text)
    slot[].params = params^
    slot[].has_params = True
    slot[].n_features = counts[2]
    slot[].n_outputs = counts[1]
    slot[].sample = sample^
    slot[].ranked = ranked
    slot[].n_iter = 0
    slot[].curve = List[Float32]()
    slot[].fit_state = List[Int64]()
    slot[].bn_base = bn^
    slot[].bn_shift = 0  # (folded into bn above, `_tracked`)
    slot[].imported = True
    slot[].fitted = True
    slot[].token = seq_resident_token()
    slot[].scalars = [0.0, Float64(slot[].n_features), Float64(slot[].n_outputs), Float64(slot[].class_count), 0.0,
                      -1.0]
    # PyTorch's answer, (missing_keys, unexpected_keys): two lists of str
    seq_result_append(call, _text_list_field(String("missing_keys"), missing))
    seq_result_append(call, _text_list_field(String("unexpected_keys"), unexpected))
    return _Loaded(plan^, given^)


def _lm_piece(local: Int) -> Int:
    """The transformer_block piece of registry tensor `local` of a block (norm1_w 0, w_q 1, w_k 2, w_v 3, w_o 4,
    norm2_w 5, w_gate 6, w_up 7, w_down 8 -> pieces 0, 2, 3, 4, 5, 1, 6, 7, 8)."""
    if local == 0:
        return 0
    if local == 5:
        return 1
    if local >= 1 and local <= 4:
        return local + 1
    return local


def _load_registry(slot: _SlotP, call: _CallP) raises:
    """LanguageModel(parameters=) through C (leftovers3, nn2a2 doubt; the door's `sequential_language_model_parameters`,
    bindings/sequential_language_model_unpack.mojo :379-439, in its order and words): the registry's tensors
    (LanguageModelTrainer.parameter_registry: embed, block{i}.norm1_w .. w_down, lm_head, each in (out, in) layout)
    copied once into params_ through the registry map (the block's packed layout: autograd/block_step_ops.mojo), the
    fields load_state_dict sets set. The C form is the call's array block: ONE array keyed "parameters" (the flat
    registry vector) or one array per registry name (the dict). Once per model, before any fit."""
    ref dims = slot[].lm_dims
    if len(dims) != SEQ_LM_DIMS:
        raise Error("TypeError: load_registry sets the parameters of a model LanguageModel made")
    var length = dims[1]
    var dm = dims[2]
    var kd = dims[4] * dims[5]
    var ff = dims[6]
    var n = dims[7]
    var v = dims[8]
    var ints: List[Int] = [1, dm, dims[3], dims[4], dims[5], ff, length, 0]
    var sizes = block_weight_sizes(OPS_ATTN_STEP, ints)
    var at = block_offsets(sizes, block_guard(OPS_ATTN_STEP))
    var region = at[len(at) - 1]
    var block_shapes: List[List[Int]] = [[dm], [dm, dm], [kd, dm], [kd, dm], [dm, dm], [dm], [ff, dm], [ff, dm],
                                         [dm, ff]]
    var block_names: List[String] = ["norm1_w", "w_q", "w_k", "w_v", "w_o", "norm2_w", "w_gate", "w_up", "w_down"]
    var offsets: List[Int] = [0]
    var counts: List[Int] = [v * dm]
    var shapes: List[List[Int]] = [[v, dm]]
    var names: List[String] = ["embed"]
    var total = v * dm
    for layer in range(n):  # driver-loop: over the decoder layers (model structure)
        var base = v * dm + layer * region
        for local in range(9):  # small-loop(the nine tensors of one block)
            var piece = _lm_piece(local)
            var count = block_shapes[local][0] * (block_shapes[local][1] if len(block_shapes[local]) > 1 else 1)
            if sizes[piece] != count:
                raise Error("LanguageModel: block piece " + String(piece) + " holds " + String(sizes[piece])
                            + " values, the registry's " + block_names[local] + " " + String(count))
            offsets.append(base + at[piece])
            counts.append(count)
            shapes.append(block_shapes[local].copy())
            names.append(String("block") + String(layer) + "." + block_names[local])
            total += count
    offsets.append(v * dm + n * region)
    counts.append(v * dm)
    shapes.append([v, dm])
    names.append(String("lm_head"))
    total += v * dm
    var sample: List[Int] = [length]
    _program(slot, 0, sample, True)
    var n_params = slot[].prog_params
    if n_params != 2 * v * dm + n * region:
        raise Error("LanguageModel: the model holds " + String(n_params) + " parameters where the registry map lays "
                    + String(2 * v * dm + n * region) + "; the transformer_block layout changed")
    var params = List[Float32](length=n_params, fill=0.0)
    var dst = Int(params.unsafe_ptr())
    var tensors = len(names)
    var flat = call[].array_count == 1 and seq_array_key(call, 0) == "parameters"
    if flat:
        var a = seq_array(call, 0)
        var got = List[Int]()
        seq_array_dims_into(a, got)
        if len(got) != 1 or got[0] != total:
            raise Error("parameters must be one flat vector of " + String(total)
                        + " values (the registry's order) or a dict of the registry's tensors")
        var values = List[Float32]()
        seq_array_f32_into(a, values, "parameters")
        var src = Int(values.unsafe_ptr())
        var pos = 0
        for j in range(tensors):  # driver-loop: over the registry tensors (model structure)
            unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst + 4 * offsets[j]),
                          src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src + 4 * pos),
                          count=counts[j])
            pos += counts[j]
        _ = len(values)  # read through src above
    else:
        if call[].array_count != tensors:
            raise Error("parameters must name exactly the " + String(tensors) + " registry tensors (embed, "
                        + "block{i}.norm1_w .. block{i}.w_down, lm_head)")
        for j in range(tensors):  # driver-loop: over the registry tensors (model structure)
            var k = -1
            for i in range(call[].array_count):  # small-loop(the given tensors' names, once per tensor)
                if seq_array_key(call, i) == names[j]:
                    k = i
            if k < 0:
                raise Error("parameters is missing " + names[j])
            var a = seq_array(call, k)
            var got = List[Int]()
            seq_array_dims_into(a, got)
            if got != shapes[j]:
                raise Error("parameters[" + names[j] + "] has the wrong shape")
            var values = List[Float32]()
            seq_array_f32_into(a, values, names[j])
            unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst + 4 * offsets[j]),
                          src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                          count=counts[j])
            _ = len(values)  # read through the pointer above
    slot[].params = params^
    slot[].has_params = True
    slot[].n_features = length
    slot[].n_outputs = slot[].prog_outputs
    slot[].sample = sample^
    slot[].ranked = True
    slot[].n_iter = 0
    slot[].curve = List[Float32]()
    slot[].fit_state = List[Int64]()
    slot[].imported = True
    slot[].fitted = True
    slot[].token = seq_resident_token()
    slot[].scalars = [0.0, Float64(slot[].n_features), Float64(slot[].n_outputs), Float64(slot[].class_count), 0.0,
                      -1.0]


# TOMBSTONE (lane w677, 2026-12-23): `_check_names` / `_repr_names`, the door's refusals of a missing tensor ("the
# source has no tensor ..."; strict=False did not skip one) and of an unused one ("the model does not use ..."), are
# replaced by PyTorch's missing / unexpected keys and words in `_load_state_dict`; recoverable at ffc918914d.


# ---------------------------------------------------------------- the containers (the door :1261-1424, :1812-1862)


def _nested(handle: Int, what: String) raises -> SeqDesc:
    """The description of the Sequential a C handle names, copied (the door's `_model_layers`; a container reads it at
    the call and keeps nothing): its layers, and (lane w640b, w640's doubt) the declared input sizes it could not
    check yet and its sequence layers' layout, which `_emit` carries into the container's model (were dropped)."""
    if handle == 0:
        raise Error("TypeError: " + what + " must be a Sequential")
    var entry = member_state_find(handle)
    if entry[].family != _FAMILY_NN_SEQUENTIAL:
        raise Error("TypeError: " + what + " must be a Sequential")
    var other = _SlotP(unsafe_from_address=_STORE.lookup(entry[].state))
    return other[].desc.copy()


def _remap(r: Int, base: Int, entry: Int) -> Int:
    if r == -1:
        return entry
    return r + base


def _emit(mut d: SeqDesc, sub: SeqDesc, entry: Int, path: String) raises -> Int:
    """Copy the sub-model layers onto the model reading `entry` (-1 the model input) as their input (the door's
    `_emit`); the last copied layer's index, `entry` when `sub` is empty. Lane w640b: the sub-model's declared sizes
    still to check move with its layers (their indexes shifted, checked when the program is built,
    `seq_check_declared`), and its sequence layers' layout is noted on the model (one layout per model,
    `seq_note_layout`). Once per container call."""
    var base = len(d.layers)
    var count = len(sub.layers)
    for k in range(len(sub.declared)):  # driver-loop: over the sub-model's pending declared sizes (model structure)
        ref want = sub.declared[k]
        d.declared.append(SeqDeclared(want.layer + base, want.size, want.code, want.name.copy()))
    if sub.layout != SEQ_LAYOUT_NONE:
        seq_note_layout(d, sub.layout == SEQ_LAYOUT_TIME, sub.layout_by)
    # lane w677 (S6): the sub-model's records keep their names under `path` (the container's part: ".layers.0",
    # ".norm", ".body", ...): a sub-model of one module stands for that module (PyTorch's TransformerEncoder holds
    # the layer itself: "layers.0.self_attn.in_proj_weight"), a longer one keeps its own indices (".body.0.weight")
    var single = count > 0 and sub.layers[count - 1].module == sub.layers[0].module
    for k in range(count):  # driver-loop: over a container's sub-model layers (description only)
        var layer = sub.layers[k].copy()
        layer.path = path + layer.path if single else path + "." + String(layer.module) + layer.path
        var code = layer.code
        if code == SEQ_RESIDUAL or code == SEQ_BRANCH or code == SEQ_MULTIPLY:
            var r = _remap(layer.a0, base, entry)
            layer.a0 = r
            layer.args[0] = r
        elif code == SEQ_CONCAT:
            for j in range(6):  # small-loop(the six concat source slots)
                if layer.args[j] != -2:
                    layer.args[j] = _remap(layer.args[j], base, entry)
            layer.a0 = layer.args[0]
            layer.a1 = layer.args[1]
        elif code == SEQ_MHA:
            if layer.args[2] >= -1:
                layer.args[2] = _remap(layer.args[2], base, entry)
        elif code == SEQ_LM_HEAD and layer.args[2] == 1:
            var tied = _remap(layer.args[1], base, entry)
            layer.args[1] = tied
            layer.a1 = tied
        d.layers.append(layer^)
    return entry if count == 0 else base + count - 1


def _code(mut d: SeqDesc, code: Int, a: Int) -> Int:
    """Append (code, a, 0, 0.0, (a, 0, 0, 0, 0, 0)) (the door's `_append_code`)."""
    var args: List[Int] = [a, 0, 0, 0, 0, 0]
    return seq_append(d, code, a, 0, 0.0, args)


def _first_handle(call: _CallP, k: Int) -> Int:
    var handles = seq_value_handles(call, k)
    return handles[0] if len(handles) > 0 else 0


def _container(slot: _SlotP, call: _CallP, query: Int) raises:
    """residual_block, parallel, gated, transformer_encoder, transformer_decoder (module note), in the door's order
    and words. The nested states are BORROWED (read during the call only). Lane w677 (S6): the container is one
    module of the model (state_dict's index); its parts' records keep their names under the part's path: ".body",
    ".shortcut" (residual_block), ".branches.<k>" (parallel), ".gate", ".up" (gated), and PyTorch's TransformerEncoder
    / TransformerDecoder's ".layers.<j>" and ".norm"."""
    var start = len(slot[].desc.layers)
    if query == _Q_RESIDUAL_BLOCK:
        var body = _nested(_first_handle(call, 0), "body")
        if len(body.layers) == 0:
            raise Error("ValueError: body must hold at least one layer")
        var shortcut = SeqDesc()
        var has_shortcut = not seq_value_none(call, 1)
        if has_shortcut:
            shortcut = _nested(_first_handle(call, 1), "shortcut")
        var entry = len(slot[].desc.layers) - 1
        var body_end = _emit(slot[].desc, body, entry, String(".body"))
        if not has_shortcut:
            _ = _code(slot[].desc, SEQ_RESIDUAL, entry)
        else:
            _ = _code(slot[].desc, SEQ_BRANCH, entry)
            _ = _emit(slot[].desc, shortcut, entry, String(".shortcut"))
            _ = _code(slot[].desc, SEQ_RESIDUAL, body_end)
    elif query == _Q_PARALLEL:
        var handles = seq_value_handles(call, 0)
        if len(handles) < 1 or len(handles) > 6:
            raise Error("ValueError: parallel takes 1 to 6 branches")
        var parts = List[SeqDesc]()
        for k in range(len(handles)):  # small-loop(at most six branches: admission before any copy)
            parts.append(_nested(handles[k], "each branch"))
        var entry = len(slot[].desc.layers) - 1
        var ends = List[Int]()
        for k in range(len(parts)):  # small-loop(at most six branches)
            if len(parts[k].layers) == 0:
                ends.append(entry)
                continue
            if k > 0:
                _ = _code(slot[].desc, SEQ_BRANCH, entry)
            ends.append(_emit(slot[].desc, parts[k], entry, ".branches." + String(k)))
        while len(ends) < 6:  # small-loop(the unused concat source slots)
            ends.append(-2)
        _ = seq_append(slot[].desc, SEQ_CONCAT, ends[0], ends[1], 0.0, ends)
    elif query == _Q_GATED:
        var gate = _nested(_first_handle(call, 0), "gate")
        var up = _nested(_first_handle(call, 1), "up")
        if len(gate.layers) == 0:
            raise Error("ValueError: gate must hold at least one layer")
        var entry = len(slot[].desc.layers) - 1
        var gate_end = _emit(slot[].desc, gate, entry, String(".gate"))
        _ = _code(slot[].desc, SEQ_BRANCH, entry)
        _ = _emit(slot[].desc, up, entry, String(".up"))
        _ = _code(slot[].desc, SEQ_MULTIPLY, gate_end)
    else:
        var decoder = query == _Q_DECODER
        var template = _nested(_first_handle(call, 0), "decoder_layer" if decoder else "encoder_layer")
        if len(template.layers) == 0:
            raise Error("ValueError: the layer must hold at least one layer")
        var n = seq_value_int(call, 1, "num_layers", 1)
        var memory = 0
        var norm_at = 2
        if decoder:
            norm_at = 3
            if seq_value_none(call, 2):
                memory = -1
            else:
                memory = seq_value_int(call, 2, "memory", -1)
            var unset = 0
            for k in range(len(template.layers)):  # driver-loop: over the decoder layer's description (admission)
                if template.layers[k].code == SEQ_MHA:
                    var src = template.layers[k].args[2]
                    if src == SEQ_MHA_MEMORY_UNSET:
                        unset += 1
                    elif src != SEQ_MHA_SELF:
                        raise Error("ValueError: decoder_layer must be built without memory (transformer_decoder "
                            + "sets it)")
            if unset == 0:
                raise Error("ValueError: decoder_layer must hold a transformer_decoder_layer")
        var norm = SeqDesc()
        var has_norm = not seq_value_none(call, norm_at)
        if has_norm:
            norm = _nested(_first_handle(call, norm_at), "norm")
        var entry = len(slot[].desc.layers) - 1
        for j in range(n):  # driver-loop: over num_layers copies of the layer (description only)
            var base = len(slot[].desc.layers)
            entry = _emit(slot[].desc, template, entry, ".layers." + String(j))
            if decoder:
                for k in range(base, len(slot[].desc.layers)):  # driver-loop: over the copy's layers
                    if slot[].desc.layers[k].code == SEQ_MHA and slot[].desc.layers[k].args[2] == SEQ_MHA_MEMORY_UNSET:
                        slot[].desc.layers[k].args[2] = memory
        if has_norm:
            _ = _emit(slot[].desc, norm, entry, String(".norm"))
    seq_module_close(slot[].desc, start)
    _changed(slot)


# ---------------------------------------------------------------- checkpoints (bindings/sequential_checkpoint_door.mojo)


def _save_words(slot: _SlotP, export: Bool, target: Int, batch: Int, shuffle: Bool, n_features: Int,
                n_outputs: Int, y_1d: Bool, n_iter: Int, class_count: Int, mut ip: List[Int],
                mut fp: List[Float64]):
    """The checkpoint builder's option and float words (the door's `sequential_save` words, :117-221): the compile
    words, the fitted shape, the epochs run and the class count. One body for save with and without the optimizer
    state (`_checkpoint`, from the fitted fields) and a fit's periodic checkpoint (lane dist-train, `_fit`, from the
    fit's own words)."""
    ref c = slot[].compiled
    ip = [1 if export else 0, Int(c[SEQ_C_LOSS]) + 256 * Int(c[SEQ_C_REDUCTION]), target, Int(c[SEQ_C_OPT]),
          Int(c[SEQ_C_FLAGS]), Int(c[SEQ_C_SCHED]), Int(c[SEQ_C_STEP_SIZE]), Int(c[SEQ_C_NO_CHANGE]), batch,
          1 if shuffle else 0, n_features, n_outputs, 1 if y_1d else 0, n_iter, class_count]
    fp = [c[SEQ_C_LR], c[SEQ_C_F1], c[SEQ_C_F2], c[SEQ_C_EPS], c[SEQ_C_WD], c[SEQ_C_F7], c[SEQ_C_TOL],
          c[SEQ_C_GAMMA], c[SEQ_C_SCALAR]]
    for k in range(len(slot[].prog_scal)):  # driver-loop: over the layers' scalars (model structure)
        fp.append(slot[].prog_scal[k])
    for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
        fp.append(c[SEQ_C_SCHED_ARGS + k])
    if c[SEQ_C_TRAIN] != 0.0:
        fp.append(Float64(NN_TRAIN_MARK))
        for k in range(NN_TRAIN_WORDS - 1):  # small-loop(3: the training words)
            fp.append(c[SEQ_C_TRAIN + 1 + k])
    if c[SEQ_C_LOSS_WORDS] != 0.0:
        fp.append(Float64(NN_LOSS_MARK))
        for k in range(NN_LOSS_WORDS - 1):  # small-loop(3: the loss words)
            fp.append(c[SEQ_C_LOSS_WORDS + 1 + k])
    var amp_at = seq_compile_amp_at(c)  # lane mixed-precision: saved where the fit reads them
    if amp_at >= 0:
        for k in range(NN_AMP_WORDS):  # small-loop(7: the mixed-precision words)
            fp.append(c[amp_at + k])
    # lane w600a (S2): compile's per-class weights, saved where the fit reads them (the restore reads them back)
    var cw_start = SEQ_COMPILE_WORDS + (NN_AMP_WORDS if amp_at >= 0 else 0)
    # (lane w854: then the milestones past the eighth, SEQ_MS_MARK's block)
    for k in range(cw_start, seq_compile_tail_end(c)):  # small-loop(the two blocks' words, once per save)
        fp.append(c[k])
    for k in range(len(slot[].groups)):  # driver-loop: over a loaded model's group words
        fp.append(slot[].groups[k])


def _checkpoint(slot: _SlotP, export: Bool) raises -> Checkpoint:
    """The MLCKPT01 Sequential checkpoint of the state (the door's `sequential_save` words, :117-221), built by the
    core's one builder. `export`: the inference form (no optimizer state)."""
    if slot[].wide != MEMBER_F32:
        return _wide_checkpoint(slot, export)  # lane seq-dtypes: one Int compare a save
    if not slot[].has_params or len(slot[].compiled) < SEQ_COMPILE_WORDS:
        raise Error("ValueError: call fit before saving the model")
    if not export and len(slot[].fit_state) != FIT_STATE_WORDS:
        raise Error("ValueError: this model holds no training state (it was loaded from a file saved with "
                    + "optimizer=False); use save(path, optimizer=False)")
    _fitted_program(slot)
    ref c = slot[].compiled
    var ip = List[Int]()
    var fp = List[Float64]()
    _save_words(slot, export, slot[].target, slot[].batch, slot[].shuffle, slot[].n_features, slot[].n_outputs,
                slot[].y_1d, 0 if export else slot[].n_iter, slot[].class_count, ip, fp)
    var addrs: List[Int] = [Int(slot[].params.unsafe_ptr()), 0, 0, 0, 0]
    if not export:
        addrs[1] = Int(slot[].moment.unsafe_ptr())
        addrs[2] = Int(slot[].variance.unsafe_ptr())
        addrs[3] = Int(slot[].fit_state.unsafe_ptr())
        addrs[4] = Int(slot[].curve.unsafe_ptr())
        if nn_opt_keeps_third(Int(c[SEQ_C_OPT]), Int(c[SEQ_C_FLAGS])):
            if len(slot[].third) != len(slot[].params):
                raise Error("ValueError: this model's optimizer state has no optimizer_w_ (centered RMSprop's momentum, "
                    + "amsgrad's running maximum); fit it again "
                    + "before saving")
            addrs.append(Int(slot[].third.unsafe_ptr()))
    var classes = List[Int]()
    if slot[].class_count > 0:
        var item = member_dtype_bytes(slot[].class_dtype)
        classes = [Int(slot[].classes.unsafe_ptr()), _npy_num(slot[].class_dtype), item, slot[].class_count, 1, item,
                   item]
    var ck = model_checkpoint_build(slot[].prog, addrs, ip, fp, classes)
    _ = slot[].params.unsafe_ptr()
    # lane w677: the tensors under the model's state_dict keys; w677a (record version 6): with them every record's
    # module index and num_batches_tracked, stored (a load read the tensor-less records' modules off their neighbours'
    # names before, and dropped a loaded count); neither when the records are not the program's layers. Once per save
    if not _checkpoint_names(slot, ck):
        return ck^
    var n = len(slot[].desc.layers)
    var modules = List[Int](capacity=n)
    var tracked = List[Int](capacity=n)
    for k in range(n):  # driver-loop: over the records (model structure, once per save)
        modules.append(slot[].desc.layers[k].module)
        tracked.append(_tracked(slot, k))
    model_checkpoint_modules_append(ck, modules, tracked)
    return ck^


def sequential_model_bytes(route: DeviceRoute, state: Int) raises -> List[UInt8]:
    """mojolearn_model_save of a Sequential state (core/archive_member_entry.mojo): the MLCKPT01 file's bytes, the
    full checkpoint when the state holds a training state, else the inference form (a model loaded from a file saved
    with optimizer=False). The file Sequential.save writes for the same model (optimizer=True when the state holds a
    training state, else optimizer=False), byte for byte."""
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(state))
    _settle(slot, _entry_of(route))
    if slot[].w_session != 0:
        _wide_settle(slot)  # lane audit-wide: a wide model's session settles as the float32 one does
    var ck = _checkpoint(slot, len(slot[].fit_state) != FIT_STATE_WORDS)
    var bytes = List[UInt8]()
    _ = checkpoint_body(ck, bytes)
    return bytes^


def _probe_report(
    slot: _SlotP, entry: XseqNeuralEntry, path: String, sha256: String, nbytes: Int, execution_device: String,
    seed: Int, rows_asked: Int, id_range_asked: Int, graph_nodes_asked: Int, graph_edges_asked: Int,
    given: VerifyGiven,
) raises -> String:
    """THE PROBE, ONE BODY (lane custom-evidence): the model's verification report, run once on this column. The save
    (`_save_path`: the sidecar, seed 0) and the verifier (`sequential_file_report`, through core/model_verify_entry.mojo)
    both call it. Seeded (`given` empty): `rows_asked` rows (-1: the expected report gave none, so 16, or 1 on the
    ring graph) of Philox stream 0 of `seed`, ids in the first layer's range (`id_range_asked`, -1: the model's own,
    model_input_id_range), on the ring graph over `graph_nodes_asked` nodes (-1: the model's sample nodes when it has
    graph layers, else none; Python's `_graph_words`) whose edge count, when given, must be the ring's. Else the one
    array of `given`. The report's text is core/model_verify_report.mojo `verify_report_text` (the save writes the
    seeded input's id range, as the door's `_sidecar` did; a verifier's report is Python's `_report`, without it)."""
    # the kept program of the fitted model (the save's `_checkpoint` built it already: one compare of the cache; a
    # loaded file's is built here once, as its predict would build it)
    _fitted_program(slot)
    var table = model_float_words(slot[].prog_scal)
    var spec = parse_model(slot[].prog, table)
    var seeded = given.count() == 0
    if not seeded:
        given.refuse_count(1)
    var graph_nodes = 0
    if graph_nodes_asked >= 0:
        graph_nodes = graph_nodes_asked
    elif model_reads_graph(spec):
        if not slot[].ranked or len(slot[].sample) != 2:
            raise Error("ValueError: a model with graph layers has samples of shape (nodes, channels)")
        graph_nodes = slot[].sample[0]
    var rows: Int
    var cols = slot[].n_features
    var x = List[Float32]()
    var src: CastIn
    var input_json: String
    var id_range = 0
    if seeded:
        id_range = id_range_asked if id_range_asked >= 0 else model_input_id_range(spec)
        rows = rows_asked if rows_asked >= 0 else (1 if graph_nodes > 0 else _PROBE_ROWS)
        x = List[Float32](length=rows * cols, fill=0.0)
        _ = verify_fill(Int(x.unsafe_ptr()), len(x), seed, 0, id_range)
        src = CastIn.f32_c(Int(x.unsafe_ptr()), rows, cols)
        var dims: List[Int] = [rows, cols]
        input_json = verify_array_entry(String("X"), dims, String("float32"),
                                        id_range if execution_device.byte_length() == 0 else 0,
                                        verify_digest(Int(x.unsafe_ptr()), 4 * len(x)))
    else:
        ref shape = given.shapes[0]
        rows = shape[0] if len(shape) > 0 else 1
        var count = 1
        for k in range(len(shape)):  # small-loop(the input's rank)
            count *= shape[k]
        if rows <= 0 or count // rows != cols:
            raise Error("ValueError: X has " + String(count // max(rows, 1)) + " features per sample, but this model "
                        + "takes " + String(cols))
        src = CastIn(given.addresses[0], given.kinds[0], given.itemsizes[0], rows, cols, cols * given.itemsizes[0],
                     given.itemsizes[0])
        src.check("X")
        input_json = verify_array_entry(given.names[0], shape, given.dtypes[0], 0,
                                        verify_digest(given.addresses[0], given.nbytes[0]))
    var g = _Graph()
    var graph_json = String("")
    if graph_nodes > 0:
        var edges = verify_ring_edges(graph_nodes)
        if graph_edges_asked >= 0 and graph_edges_asked != edges:
            raise Error("ValueError: the probe ring over " + String(graph_nodes) + " nodes has " + String(edges)
                        + " edges; the report says " + String(graph_edges_asked))
        g.edges = List[Int32](length=2 * edges if edges > 0 else 2, fill=Int32(0))
        _ = verify_ring_graph(Int(g.edges.unsafe_ptr()), graph_nodes)
        g.nodes = graph_nodes
        g.count = edges
        g.given = True
        graph_json = (",\"graph\":{\"kind\":" + _quote(String(VERIFY_GRAPH_RING)) + ",\"nodes\":" + String(graph_nodes)
                      + ",\"edges\":" + String(edges) + "}")
    var n_out = slot[].n_outputs
    var out_dims: List[Int] = [rows, n_out]
    var output_json: String
    if slot[].wide != MEMBER_F32:
        # lane seq-dtypes: a float64 / float16 model's probe is its own predict; the digest is over its output words
        # (one Int compare a probe for every model)
        var wout = List[UInt8](length=rows * n_out * wide_item(slot[].wide), fill=0)
        seq_wide_predict(slot[].wide, seq_wide_plan(spec, slot[].prog_scal, slot[].wide), slot[].w_params, src,
                         WIDE_OUT_RAW, List[UInt8](), 0, Int(wout.unsafe_ptr()), List[Int32]())
        output_json = verify_array_entry(String("output"), out_dims, String(""), 0,
                                         verify_digest(Int(wout.unsafe_ptr()), len(wout)))
        _ = wout.unsafe_ptr()
    else:
        var out = List[Float32](length=rows * n_out, fill=0.0)
        var options: List[Int] = [rows, 4096, 0]
        _resident_words(slot, options, False)
        var addresses: List[Int] = [0, Int(slot[].params.unsafe_ptr()), Int(out.unsafe_ptr())]
        g.append_to(addresses, options)
        var sources: List[CastIn] = [src]
        var words = List[Int]()
        model_descriptor_words_into(words, slot[].prog, options, sources)
        _ = xseq_neural_run_call(entry, MODEL_PREDICT, addresses, words, slot[].prog_scal)
        _ = g.edges.unsafe_ptr()
        output_json = verify_array_entry(String("output"), out_dims, String(""), 0,
                                         verify_digest(Int(out.unsafe_ptr()), 4 * len(out)))
        _ = out.unsafe_ptr()
    _ = x.unsafe_ptr()
    var info = verify_model_info(path)
    var parts = path.split("/")
    var vendor = String("cpu") if TARGET_COLUMN == COLUMN_CPU else String(COMPILED_VENDOR)
    var mode = "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast"
    # the platform word: the C library's provenance (as NN1's program save writes it); the bytes and the replay are
    # the same
    return verify_report_text(package_version(), mode, vendor, String("mojolearn-core C library"),
                              execution_device, String(parts[len(parts) - 1]), info[0], sha256, nbytes, info[1],
                              String("seeded") if seeded else String("file"), seed, graph_json, input_json,
                              output_json)


def _save_optimizer(call: _CallP) -> Bool:
    """save's `optimizer` (value 1, keyword-only; the schema's kind texts refuse every kind but a bool): True when
    not given (its default). Once per save (lane w685)."""
    if seq_value_none(call, 1):
        return True
    return seq_value_truthy(call, 1)


def _save_path(slot: _SlotP, call: _CallP) raises:
    """save(path, *, optimizer=True): the file, replaced whole (training/checkpoint.mojo's atomic writer), and
    beside it `<path>.verify.json`, this install's report (the door's `_sidecar`, :53-114): the seeded probe's
    input and output digests (`_probe_report`, seed 0). optimizer=False writes the inference form (`export`: no
    optimizer state), the form the removed export(path) wrote (lane w685: one name, the choice a parameter read
    once here; the body below is the one it was)."""
    var path = seq_value_text(call, 0, "path")
    var export = not _save_optimizer(call)
    var ck = _checkpoint(slot, export)
    var sha = save_checkpoint_sha256(path, ck)
    # the probe: 16 seeded rows (ids in the first layer's range), or one sample on the seeded ring graph
    var report = _probe_report(slot, _entry(call), path, sha[1], sha[0].bytes, String(""), 0, -1, -1, -1, -1,
                               VerifyGiven())
    with open(path + ".verify.json", "w") as stream:
        stream.write(report)


def sequential_file_report(
    route: DeviceRoute, path: String, sha256: String, nbytes: Int, execution_device: String, seed: Int,
    rows_asked: Int, id_range_asked: Int, graph_nodes_asked: Int, graph_edges_asked: Int, given: VerifyGiven,
) raises -> String:
    """verify-model of a Sequential file, saved with or without its optimizer state (core/model_verify_entry.mojo;
    Python's `Sequential.load(path)` then `_forward(X, OUT_RAW)`): the file read by the core's one reader into a
    state of its own (refusals in the reader's words, `path` in them), `_probe_report` run once on `route`'s column, the state
    released. Once per verify-model call."""
    var handle = _mint(SeqDesc())
    try:
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(handle))
        var ck = model_checkpoint_read_bytes(_read_bytes(path), path)
        _load_checkpoint_into(slot, ck, path)
        var entry = _entry_of(route)
        _settle(slot, entry)
        var report = _probe_report(slot, entry, path, sha256, nbytes, execution_device, seed, rows_asked,
                                   id_range_asked, graph_nodes_asked, graph_edges_asked, given)
        if slot[].session_token != 0:
            _session_end(slot, entry, False)
        _release_state(handle, Int(slot))
        return report^
    except problem:
        try:
            _release_state(handle, _STORE.lookup(handle))  # the refused path: the try's slot is out of scope
        except:
            pass
        raise problem^


def _load_checkpoint_into(slot: _SlotP, ck: Checkpoint, name: String) raises:
    """A read checkpoint into the slot (the door's `sequential_load_checkpoint`, :234-366): the layers, the compile
    words, the parameters, the optimizer state, the curve and the fitted fields. The model is a Sequential with no
    input_shape and the file's sample shape, as the door's."""
    var info = model_checkpoint_info_of(ck, name)
    ref ip = info.ints
    ref fp = info.floats
    if len(ip) < 17 or len(fp) < 9:
        raise Error("RuntimeError: Sequential checkpoint description is incomplete")
    var desc = SeqDesc()
    var count = len(info.layer_floats)
    var n_args = len(info.layer_args) // max(1, count)
    for k in range(count):  # driver-loop: over the checkpoint's layer records (model structure)
        var args = List[Int](length=6, fill=0)
        for j in range(min(n_args, 6)):  # small-loop(six layer argument words)
            args[j] = info.layer_args[n_args * k + j]
        _ = seq_append(desc, info.layer_ints[3 * k], info.layer_ints[3 * k + 1], info.layer_ints[3 * k + 2],
                       info.layer_floats[k], args)
    # lane w677: the modules' state_dict names (w677a: the module indices stored in the file's modules record)
    _restore_names(desc, ck.names, info.modules)
    var c = List[Float64](length=SEQ_COMPILE_WORDS, fill=0.0)
    c[SEQ_C_LOSS] = Float64(ip[0] % 256)
    c[SEQ_C_REDUCTION] = Float64(ip[0] // 256)
    c[SEQ_C_OPT] = Float64(ip[2])
    c[SEQ_C_FLAGS] = Float64(ip[3])
    c[SEQ_C_SCHED] = Float64(ip[4])
    c[SEQ_C_STEP_SIZE] = Float64(ip[5])
    c[SEQ_C_NO_CHANGE] = Float64(ip[6])
    c[SEQ_C_LR] = fp[0]
    c[SEQ_C_F1] = fp[1]
    c[SEQ_C_F2] = fp[2]
    c[SEQ_C_EPS] = fp[3]
    c[SEQ_C_WD] = fp[4]
    c[SEQ_C_F7] = fp[5]
    c[SEQ_C_TOL] = fp[6]
    c[SEQ_C_GAMMA] = fp[7]
    c[SEQ_C_SCALAR] = fp[8]
    var at = 9
    if len(fp) >= 9 + NN_SCHED_ARGS:
        for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
            c[SEQ_C_SCHED_ARGS + k] = fp[9 + k]
        at = 9 + NN_SCHED_ARGS
    if len(fp) >= at + NN_TRAIN_WORDS and fp[at] == Float64(NN_TRAIN_MARK):
        c[SEQ_C_TRAIN] = 1.0
        for k in range(NN_TRAIN_WORDS - 1):  # small-loop(3: the training words)
            c[SEQ_C_TRAIN + 1 + k] = fp[at + 1 + k]
        at += NN_TRAIN_WORDS
    if len(fp) >= at + NN_LOSS_WORDS and fp[at] == Float64(NN_LOSS_MARK):
        c[SEQ_C_LOSS_WORDS] = 1.0
        for k in range(NN_LOSS_WORDS - 1):  # small-loop(3: the loss words)
            c[SEQ_C_LOSS_WORDS + 1 + k] = fp[at + 1 + k]
        at += NN_LOSS_WORDS
    # lane mixed-precision: the mixed-precision words follow compile's words (seq_compile_amp_at), as compile stores
    if len(fp) >= at + NN_AMP_WORDS and fp[at] == Float64(NN_AMP_MARK):
        for k in range(NN_AMP_WORDS):  # small-loop(7: the mixed-precision words)
            c.append(fp[at + k])
        at += NN_AMP_WORDS
    # lane w600a (S2): the per-class weights follow, as compile stores them (an older checkpoint has none)
    var cw = seq_compile_cw_words(fp, at)
    cw += seq_compile_ms_words(fp, at + cw)  # lane w854: and the milestones past the eighth
    for k in range(cw):  # small-loop(the two blocks' words, once per load)
        c.append(fp[at + k])
    at += cw
    var groups = List[Float64]()
    for k in range(at, len(fp)):  # driver-loop: over the saved group words (once per load)
        groups.append(fp[k])
    var export = info.is_export
    var n_params = ip[16]
    var params = List[Float32](length=n_params, fill=0.0)
    var moment = List[Float32]()
    var variance = List[Float32]()
    var fit_state = List[Int64]()
    var curve = List[Float32]()
    var third = List[Float32]()
    var class_count = ip[13]
    var class_dtype = _member_of_cast(ip[14], ip[15])
    var classes = List[UInt8](length=class_count * max(ip[15], 1), fill=0)
    var addrs: List[Int] = [Int(params.unsafe_ptr()), 0, 0, 0, 0, Int(classes.unsafe_ptr()) if class_count > 0 else 0]
    if not export:
        moment = List[Float32](length=n_params, fill=0.0)
        variance = List[Float32](length=n_params, fill=0.0)
        fit_state = List[Int64](length=FIT_STATE_WORDS, fill=0)
        curve = List[Float32](length=ip[12], fill=0.0)
        addrs[1] = Int(moment.unsafe_ptr())
        addrs[2] = Int(variance.unsafe_ptr())
        addrs[3] = Int(fit_state.unsafe_ptr())
        addrs[4] = Int(curve.unsafe_ptr())
        if nn_opt_keeps_third(ip[2], ip[3]):
            third = List[Float32](length=n_params, fill=0.0)
            addrs.append(Int(third.unsafe_ptr()))
    _ = model_load_checkpoint_of(ck, name, addrs)
    _ = params.unsafe_ptr()
    _ = classes.unsafe_ptr()
    slot[].desc = desc^
    slot[].bn_base = List[Int]()  # (set from the file's counts below, once the training state is read)
    slot[].bn_shift = 0
    slot[].compiled = c^
    slot[].groups = groups^
    slot[].pg_words = List[Float64]()  # a loaded checkpoint carries its groups resolved (`groups`)
    _changed(slot)
    var sample = info.sample.copy()
    var ranked = len(sample) > 0
    _fitted(slot, params^, moment^, variance^, third^, fit_state^, curve^, 0 if export else ip[12], ip[9], ip[10],
            sample^, ranked, ip[0] % 256, ip[1], ip[7], ip[8] != 0, ip[11] != 0)
    # lane w677a: num_batches_tracked as saved (the modules record): the part the file's training state does not count
    # (`_tracked` adds that state's batches back); a file without the record counts its training state's batches only
    if len(info.tracked) == len(slot[].desc.layers):
        var trained = _trained_batches(slot)
        var base = List[Int](length=len(info.tracked), fill=0)
        for k in range(len(info.tracked)):  # driver-loop: over the records (model structure, once per load)
            base[k] = info.tracked[k] - trained
        slot[].bn_base = base^
    slot[].classes = classes^
    slot[].class_count = class_count
    slot[].class_dtype = class_dtype
    slot[].epochs_run = slot[].n_iter
    slot[].best_epoch = -1
    slot[].scalars = [Float64(slot[].n_iter), Float64(ip[9]), Float64(ip[10]), Float64(class_count),
                      Float64(slot[].n_iter), -1.0]
    # lane seq-dtypes: the file's dtype (a float64 / float16 model's record: its own words replace the float32
    # rounding just read; a float32 file makes the state a float32 model). One Int compare a load.
    slot[].wide = MEMBER_F32
    slot[].w_params = List[UInt8]()
    slot[].w_moment = List[UInt8]()
    slot[].w_variance = List[UInt8]()
    slot[].w_curve = List[Float64]()
    slot[].w_third = List[UInt8]()
    if info.wide_at > 0:
        var wide = model_checkpoint_wide_read(ck, info.wide_at, name)
        slot[].wide = wide.dtype
        # an owned field leaves its aggregate by swap (the record is dropped whole after)
        swap(slot[].w_params, wide.params)
        swap(slot[].w_moment, wide.moment)
        swap(slot[].w_variance, wide.variance)
        swap(slot[].w_curve, wide.curve)
        swap(slot[].w_third, wide.third)  # lane audit-wide: centered RMSprop's third buffer (empty when not kept)
        slot[].params = List[Float32]()
        slot[].moment = List[Float32]()
        slot[].variance = List[Float32]()
        slot[].third = List[Float32]()


def _read_bytes(path: String) raises -> List[UInt8]:
    """The file's bytes (training/checkpoint.mojo's binary read idiom), once per load."""
    var raw = List[UInt8]()
    with open(path, "r") as fh:
        var body = fh.read_bytes()
        for i in range(len(body)):  # admission: the file read on the host, once per load
            raw.append(body[i])
    return raw^


# ---------------------------------------------------------------- sliding_window_inference


def _per_axis(call: _CallP, k: Int, r: Int, name: String) raises -> List[Float64]:
    """A float or one float per spatial axis (MONAI's overlap and sigma_scale)."""
    var out = List[Float64]()
    if seq_value_kind(call, k) == SCHEMA_VALUE_NUMBERS:
        var v = seq_value_at(call, k)
        var n = len(v[].exact) if len(v[].exact) > 0 else len(v[].numbers)
        if n != r:
            raise Error("ValueError: " + name + " must be a number or one number per spatial axis (" + String(r) + ")")
        for j in range(r):  # small-loop(r: at most 3 axes)
            out.append(Float64(Int(v[].exact[j])) if len(v[].exact) > 0 else v[].numbers[j])
    else:
        var x = seq_value_float(call, k, name)
        for _ in range(r):  # small-loop(r: at most 3 axes)
            out.append(x)
    for j in range(r):  # small-loop(r: at most 3 axes)
        if not isfinite(out[j]):
            raise Error("ValueError: " + name + " must be finite")
    return out^


def _word_of(call: _CallP, k: Int, names: List[String], name: String) raises -> Int:
    if seq_value_kind(call, k) != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + name + " must be a string")
    var given = seq_value_text(call, k, name).lower()
    for j in range(len(names)):  # small-loop(at most 4 names)
        if given == names[j]:
            return j
    var listed = String("")
    for j in range(len(names)):  # small-loop(at most 4 names)
        listed += ("'" if j == 0 else ", '") + names[j] + "'"
    raise Error("ValueError: " + name + " must be one of " + listed)


def _f32_bits(v: Float64) -> Int:
    return Int(bitcast[DType.int32](Float32(v)))


def _int_items(call: _CallP, k: Int) -> List[Int]:
    """An INTEGERS value's elements, or an int as one element (empty for any other kind). A tuple of ints arrives as
    NUMBERS float64 words with `exact` empty (capi NUMBERS, ABI 5: the Python adapter's tuple form): its whole
    elements are taken; a fractional element is left out, so the caller's count check refuses it."""
    var out = List[Int]()
    var kind = seq_value_kind(call, k)
    var v = seq_value_at(call, k)
    if kind == SCHEMA_VALUE_INT:
        out.append(Int(v[].integer))
    elif kind == SCHEMA_VALUE_NUMBERS:
        if len(v[].exact) > 0:
            for j in range(len(v[].exact)):  # small-loop(at most 3 axes)
                out.append(Int(v[].exact[j]))
        else:
            for j in range(len(v[].numbers)):  # small-loop(at most 3 axes)
                var w = v[].numbers[j]
                if isfinite(w) and abs(w) < 9.0e15 and Float64(Int(w)) == w:
                    out.append(Int(w))
    return out^


def _all_int_items(call: _CallP, k: Int) -> Bool:
    """True when value k is an int or a flat list of whole numbers (the old door's `_integer` per item); once per
    call, at most a few items."""
    var kind = seq_value_kind(call, k)
    if kind == SCHEMA_VALUE_INT:
        return True
    if kind != SCHEMA_VALUE_NUMBERS:
        return False
    var v = seq_value_at(call, k)
    if v[].cols != 0:
        return False
    if len(v[].exact) > 0:
        return len(v[].exact) == len(v[].numbers) or len(v[].numbers) == 0
    for j in range(len(v[].numbers)):  # small-loop(at most 3 mirror axes)
        var w = v[].numbers[j]
        if not isfinite(w) or abs(w) >= 9.0e15 or Float64(Int(w)) != w:
            return False
    return True


def _sliding_window(slot: _SlotP, call: _CallP) raises:
    """sliding_window_inference(X, roi_size, sw_batch_size, overlap, mode, sigma_scale, padding_mode, cval,
    roi_weight_map, mirror_axes, dtype, *, progress, process_fn, buffer_steps, with_coord, sw_device, device,
    buffer_dim) (the door's `sequential_sliding_window`, its order and words). VALUES in that order without X and
    roi_weight_map (arrays [0] X, [1] roi_weight_map): [0] roi_size .. [15] buffer_dim. RESULT `output`."""
    if not slot[].has_params:
        raise Error("ValueError: call fit before sliding_window_inference")
    if not slot[].ranked or len(slot[].sample) < 2 or len(slot[].sample) > 4:
        raise Error("ValueError: sliding_window_inference needs a model built with input_shape (channels, *window), "
            + "1 to 3 spatial axes")
    var r = len(slot[].sample) - 1
    var channels = slot[].sample[0]
    var window = List[Int]()
    for k in range(r):  # small-loop(r: at most 3 axes)
        window.append(slot[].sample[k + 1])
    # (value [9], progress: MONAI's bar on the terminal. Nothing is drawn and no answer changes: the schema's "same_answer")
    if not seq_value_none(call, 10):
        raise Error("TypeError: process_fn is not supported: no Python runs inside the native call")
    if not seq_value_none(call, 11):
        raise Error("ValueError: buffer_steps is not supported: the windows are blended on the model's device")
    if seq_value_kind(call, 15) != SCHEMA_VALUE_INT:
        raise Error("TypeError: buffer_dim must be an integer")
    if seq_value_truthy(call, 12):
        raise Error("ValueError: with_coord=True is not supported: the model takes the window only")
    if not seq_value_none(call, 13) or not seq_value_none(call, 14):
        raise Error("ValueError: sw_device and device are not supported: the model runs on its own device "
            + "(Sequential(device=...) or model.to(...))")
    var given = List[Int]()
    if not seq_value_none(call, 0):
        var items = _int_items(call, 0)
        if seq_value_kind(call, 0) == SCHEMA_VALUE_INT:  # an int: every axis
            for _ in range(r):  # small-loop(r: at most 3 axes)
                given.append(items[0] if items[0] > 0 else -1)
        else:
            if len(items) != r:
                raise Error("ValueError: roi_size must give one size per spatial axis (" + String(r) + ")")
            for k in range(r):  # small-loop(r: at most 3 axes)
                given.append(items[k] if items[k] > 0 else -1)
    var batch = seq_value_int(call, 1, "sw_batch_size", 1)
    var overlap = _per_axis(call, 2, r, "overlap")
    var sigma = _per_axis(call, 4, r, "sigma_scale")
    var blend_names: List[String] = [String("constant"), String("gaussian")]
    var blend = _word_of(call, 3, blend_names, "mode")
    var pad_names: List[String] = [String("constant"), String("reflect"), String("replicate"), String("circular")]
    var pad = _word_of(call, 5, pad_names, "padding_mode")
    var cval = seq_value_float(call, 6, "cval")
    if not isfinite(Float32(cval)):
        raise Error("ValueError: cval must be a finite number")
    var half = False
    var dtype = seq_value_text(call, 8, "dtype")
    if dtype == "float16" or dtype == "half":
        half = True
    elif dtype != "float32":
        raise Error("ValueError: dtype must be 'float32' or 'float16'; got '" + dtype + "'")
    var mirror = 0
    if not seq_value_none(call, 7):
        # the old door's refusal (bindings/sequential_sliding_window_pack.mojo:166): every item an integer; once per
        # call, before `_int_items` (which reads only INT / exact INTEGERS words and would drop 1.5, "x" or (0.5,))
        if not _all_int_items(call, 7):
            raise Error("TypeError: mirror_axes must hold integers")
        var axes = _int_items(call, 7)
        for k in range(len(axes)):  # small-loop(at most 3 mirror axes)
            var a = axes[k]
            if a < 0 or a >= r:
                raise Error("ValueError: mirror_axes must be spatial axes, 0 to " + String(r - 1))
            if (mirror >> a) & 1 == 1:
                raise Error("ValueError: mirror_axes: an axis is given twice")
            mirror |= 1 << a
    var xa = seq_array(call, 0)
    var x = seq_array_cast_in(xa, "X")
    if xa.rank != r + 2 or xa.dim(1) != channels:
        raise Error("ValueError: X must be (n_volumes, " + String(channels) + ", *volume) with " + String(r)
            + " spatial axes")
    for k in range(len(given)):  # small-loop(r: at most 3 axes)
        var want = given[k] if given[k] > 0 else xa.dim(k + 2)
        if want != window[k]:
            raise Error("ValueError: roi_size must equal the model's window (its input_shape after the channels); "
                + "build the model with input_shape=(channels, *roi_size)")
    var options = List[Int](length=SWI_OPT_WORDS, fill=0)
    options[SWI_OPT_N] = xa.dim(0)
    options[SWI_OPT_BATCH] = batch
    options[SWI_OPT_RANK] = r
    for k in range(3):  # small-loop(3 axis slots)
        options[SWI_OPT_SIZE + k] = 1
        options[SWI_OPT_STEP + k] = 1
    for k in range(r):  # small-loop(r: at most 3 axes)
        if not (overlap[k] >= 0.0 and overlap[k] < 1.0):
            raise Error("ValueError: overlap must be in [0, 1)")
        if not (sigma[k] > 0.0):
            raise Error("ValueError: sigma_scale must be positive")
        options[SWI_OPT_SIZE + k] = xa.dim(k + 2)
        var step = Int(Float64(window[k]) * (1.0 - overlap[k]))
        options[SWI_OPT_STEP + k] = step if step > 0 else 1
        var s = Float64(window[k]) * sigma[k]
        options[SWI_OPT_DEN + k] = _f32_bits(-2.0 * s * s)
    for k in range(r, 3):  # small-loop(unused axis slots)
        options[SWI_OPT_DEN + k] = _f32_bits(-1.0)
    options[SWI_OPT_BLEND] = SWI_BLEND_GAUSSIAN if blend == 1 else SWI_BLEND_CONSTANT
    options[SWI_OPT_PAD] = pad
    options[SWI_OPT_CVAL] = _f32_bits(cval)
    options[SWI_OPT_MIRROR] = mirror
    options[SWI_OPT_PRECISION] = SWI_PRECISION_F16 if half else SWI_PRECISION_F32
    var pr = 1
    for k in range(r):  # small-loop(r: at most 3 axes)
        pr *= window[k]
    var weights = List[Float32]()
    var wa = seq_array(call, 1)
    if wa.given():
        if wa.count() != pr:
            raise Error("ValueError: roi_weight_map must hold one weight per window voxel (" + String(pr) + ")")
        seq_array_f32_into(wa, weights, "roi_weight_map")
        options[SWI_OPT_WEIGHTS] = 1
    options.append(SWI_MARK)
    _resident_words(slot, options, half)
    _fitted_program(slot)
    var oc = slot[].n_outputs // pr
    if oc < 1 or oc * pr != slot[].n_outputs:
        raise Error("ValueError: sliding_window_inference needs a model whose output is (channels, *window)")
    var shape: List[Int] = [xa.dim(0), oc]
    var total = xa.dim(0) * oc
    for k in range(r):  # small-loop(r: at most 3 axes)
        shape.append(xa.dim(k + 2))
        total *= xa.dim(k + 2)
    var out = List[UInt8](length=4 * total, fill=0)
    var addresses: List[Int] = [0, Int(slot[].params.unsafe_ptr()), Int(out.unsafe_ptr()),
                                Int(weights.unsafe_ptr()) if wa.given() else 0]
    var sources: List[CastIn] = [x]
    var words = List[Int]()
    model_descriptor_words_into(words, slot[].prog, options, sources)
    _ = xseq_neural_run_call(_entry(call), MODEL_PREDICT, addresses, words, slot[].prog_scal)
    _ = weights.unsafe_ptr()
    _ = slot[].params.unsafe_ptr()
    seq_result_append(call, seq_result_shaped(String("output"), MEMBER_F32, shape, out^))


# ---------------------------------------------------------------- to(device, dtype)


def _dtype_code(dtype: String) raises -> Int:
    """to()'s dtype spellings (PyTorch's dtype names, with or without `torch.`, and their aliases): the member's code
    of the model dtype."""
    if dtype == "float32" or dtype == "torch.float32" or dtype == "float" or dtype == "torch.float":
        return MEMBER_F32
    if dtype == "float64" or dtype == "torch.float64" or dtype == "double" or dtype == "torch.double":
        return WIDE_F64
    if dtype == "float16" or dtype == "torch.float16" or dtype == "half" or dtype == "torch.half":
        return WIDE_F16
    raise Error("ValueError: Sequential.to: dtype must be 'float32', 'float64' or 'float16' (or torch.float32, "
        + "torch.float64, torch.float16), got '" + dtype + "'")


def _to(slot: _SlotP, call: _CallP) raises:
    """to(device=None, dtype=None) (bindings/torch_to_unpack.mojo `torch_to_device` and the door's device rule): the
    library's own device (or None) is the model as it is, another column's is refused naming the library that serves
    it (a state belongs to the library that made it: C_LIBRARY_NN_SURFACE.md 9). dtype (lane seq-dtypes): PyTorch's
    Module.to(dtype): float32, float64 (model.double(); on the Apple GPU in software binary64, sequence/seq_wide.mojo
    W64) or float16 (model.half()); the fitted parameters are converted once (`_wide_convert`), later fits and
    predicts run in it."""
    var target = -1
    if not seq_value_none(call, 1):
        target = _dtype_code(seq_value_text(call, 1, "dtype"))
    if not seq_value_none(call, 0):
        var device = seq_value_text(call, 0, "device")
        var code = -1
        if device == "cpu":
            code = DEVICE_CPU
        elif device == "gpu" or device == "cuda" or device == "mps" or device == "hip":
            code = DEVICE_GPU
        else:
            raise Error("ValueError: device must be 'gpu', 'cpu' or None, got '" + device + "'")
        var refusal = member_route_device_refusal(code)
        if refusal.byte_length() > 0:
            raise Error(refusal)
    if target >= 0 and target != slot[].wide:
        if slot[].session_token != 0:
            _session_end(slot, _entry(call), False)  # settled by `_admit`: the device copy is the slot's already
        _wide_convert(slot, target)


def _wide_convert(slot: _SlotP, target: Int) raises:
    """The model's parameters and loss curve in dtype `target` (PyTorch's Module.to(dtype): each parameter converted
    once; the optimizer state is not the module's and is dropped, so the next fit starts a fresh optimizer and
    resume=True is refused in its own words). Once per to() call, a parallel host pass over the parameters."""
    var src_dtype = slot[].wide
    if slot[].has_params:
        var n = len(slot[].w_params) // wide_item(src_dtype) if src_dtype != MEMBER_F32 else len(slot[].params)
        var src = Int(slot[].w_params.unsafe_ptr()) if src_dtype != MEMBER_F32 else Int(slot[].params.unsafe_ptr())
        if target == MEMBER_F32:
            var params = List[Float32](length=n, fill=0.0)
            seq_wide_convert(src, src_dtype, Int(params.unsafe_ptr()), MEMBER_F32, n)
            _ = slot[].w_params.unsafe_ptr()
            slot[].params = params^
            var curve = List[Float32](capacity=len(slot[].w_curve))
            for k in range(len(slot[].w_curve)):  # driver-loop: over the epochs' curve words
                curve.append(Float32(slot[].w_curve[k]))
            slot[].curve = curve^
        else:
            var bytes = List[UInt8](length=n * wide_item(target), fill=0)
            seq_wide_convert(src, src_dtype, Int(bytes.unsafe_ptr()), target, n)
            _ = slot[].w_params.unsafe_ptr()
            _ = slot[].params.unsafe_ptr()
            if src_dtype == MEMBER_F32:
                var wc = List[Float64](capacity=len(slot[].curve))
                for k in range(min(slot[].n_iter, len(slot[].curve))):  # driver-loop: over the epochs' curve words
                    wc.append(Float64(slot[].curve[k]))
                slot[].w_curve = wc^
            slot[].w_params = bytes^
            slot[].params = List[Float32]()
        slot[].moment = List[Float32]()
        slot[].variance = List[Float32]()
        slot[].third = List[Float32]()
        slot[].fit_state = List[Int64]()
        slot[].w_moment = List[UInt8]()
        slot[].w_variance = List[UInt8]()
        slot[].w_third = List[UInt8]()
        slot[].w_grads = List[UInt8]()
        slot[].token = seq_resident_token()
    if target == MEMBER_F32:
        slot[].w_params = List[UInt8]()
        slot[].w_curve = List[Float64]()
    slot[].wide = target
    slot[].w_plan_ok = False  # lane audit-wide: the kept wide plan names its dtype
    slot[].w_cfg_ok = False


# ---------------------------------------------------------------- the admit methods' dispatch


def _admit(slot: _SlotP, call: _CallP) raises:
    """An admit method (module note): the training steps and evaluate without a settle (they find or end the
    session themselves); every other method settles first."""
    var query = call[].block
    if slot[].wide != MEMBER_F32:
        # lane seq-dtypes: a float64 / float16 model (one Int compare a call for every model)
        _wide_admit(slot, call, query)
        return
    if query == _Q_TRAIN_STEP:
        _step(slot, call, STEP_PART_STEP, False)
        return
    if query == _Q_TRAIN_STEPS:
        _step(slot, call, STEP_PART_STEP, True)
        return
    if query == _Q_LOSS_AND_GRADS:
        _step(slot, call, STEP_PART_GRADS, False)
        return
    if query == _Q_APPLY:
        _step(slot, call, STEP_PART_APPLY, False)
        return
    if query == _Q_EVALUATE:
        _step(slot, call, STEP_PART_EVAL, False)
        return
    _settle(slot, _entry(call))
    if (query == _Q_RESIDUAL_BLOCK or query == _Q_PARALLEL or query == _Q_GATED or query == _Q_ENCODER
            or query == _Q_DECODER):
        _container(slot, call, query)
    elif query == _Q_FORWARD:
        _forward_train(slot, call)
    elif query == _Q_BACKWARD:
        _backward(slot, call)
    elif query == _Q_NEXT_TOKENS:
        _next_tokens(slot, call)
    elif query == _Q_PREDICT_LABELS:
        _predict_labels(slot, call)
    elif query == _Q_STATE_DICT or query == _Q_PARAMETERS or query == _Q_NAMED_PARAMETERS:
        _state_dict(slot, call)
    elif query == _Q_LOAD_STATE_DICT:
        var target = _load_to(slot, call)
        if target == MEMBER_F32:
            _ = _load_state_dict(slot, call)
        else:
            _wide_load_state_dict(slot, call, target)
    elif query == _Q_LOAD_REGISTRY:
        _load_registry(slot, call)  # leftovers3: LanguageModel(parameters=)
    elif query == _Q_TO:
        _to(slot, call)
    elif query == _Q_SAVE:
        _save_path(slot, call)  # lane w685: save(path, optimizer=); export's arm (query 120) went with its name
    elif query == _Q_SLIDING_WINDOW:
        _sliding_window(slot, call)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: Sequential has no admit method query " + String(query))


def _wide_method_name(query: Int) -> String:
    if query == _Q_TRAIN_STEP:
        return "train_step"
    if query == _Q_TRAIN_STEPS:
        return "train_steps"
    if query == _Q_LOSS_AND_GRADS:
        return "loss_and_grads"
    if query == _Q_APPLY:
        return "apply_gradients"
    if query == _Q_EVALUATE:
        return "evaluate"
    if query == _Q_FORWARD:
        return "forward"
    if query == _Q_BACKWARD:
        return "backward"
    if query == _Q_NEXT_TOKENS:
        return "next_tokens"
    if query == _Q_PREDICT_LABELS:
        return "predict_labels"
    if query == _Q_STATE_DICT:
        return "state_dict"
    if query == _Q_PARAMETERS:
        return "parameters"
    if query == _Q_NAMED_PARAMETERS:
        return "named_parameters"
    if query == _Q_LOAD_STATE_DICT:
        return "load_state_dict"
    if query == _Q_LOAD_REGISTRY:
        return "load_registry"
    if query == _Q_SLIDING_WINDOW:
        return "sliding_window_inference"
    return "method " + String(query)


def _wide_admit(slot: _SlotP, call: _CallP, query: Int) raises:
    """The admit methods of a float64 / float16 model (lane seq-dtypes): the containers (description only), to(),
    save (with or without the optimizer state) runs as for float32; every other method runs float32 models only and
    is refused by name with the way back (its float32 body reads params_ as float32 words). lane audit-wide: the steps and evaluate use
    the wide training session; every other method settles it first (one Int compare when none is held)."""
    if (query != _Q_TRAIN_STEP and query != _Q_TRAIN_STEPS and query != _Q_LOSS_AND_GRADS and query != _Q_APPLY
            and query != _Q_EVALUATE and query != _Q_FORWARD):
        _wide_settle(slot)
    if (query == _Q_RESIDUAL_BLOCK or query == _Q_PARALLEL or query == _Q_GATED or query == _Q_ENCODER
            or query == _Q_DECODER):
        _container(slot, call, query)
    elif query == _Q_TO:
        _to(slot, call)
    elif query == _Q_SAVE:
        _save_path(slot, call)
    # lane seq-dtypes2: the training steps and the weights in the model's dtype
    elif query == _Q_TRAIN_STEP:
        _wide_step(slot, call, STEP_PART_STEP, False)
    elif query == _Q_TRAIN_STEPS:
        _wide_step(slot, call, STEP_PART_STEP, True)
    elif query == _Q_LOSS_AND_GRADS:
        _wide_step(slot, call, STEP_PART_GRADS, False)
    elif query == _Q_APPLY:
        _wide_step(slot, call, STEP_PART_APPLY, False)
    elif query == _Q_EVALUATE:
        _wide_step(slot, call, STEP_PART_EVAL, False)
    elif query == _Q_FORWARD:
        _wide_forward(slot, call)
    elif query == _Q_STATE_DICT or query == _Q_PARAMETERS or query == _Q_NAMED_PARAMETERS:
        _wide_state_dict(slot, call)
    elif query == _Q_LOAD_STATE_DICT:
        _wide_load_state_dict(slot, call, _load_to(slot, call))
    else:
        raise Error("ValueError: Sequential." + _wide_method_name(query) + " runs float32 models; this model is "
            + wide_dtype_name(slot[].wide) + " (call .to(dtype='float32') first, or use fit / predict / "
            + "predict_proba, which run in " + wide_dtype_name(slot[].wide) + ")")


# ---------------------------------------------------------------- export blocks, outputs, NEW, IMPORT


def _layers_words(slot: _SlotP):
    """The description's records as float64 rows of ten (code, a0, a1, f, args), for `layers`' C form."""
    ref layers = slot[].desc.layers
    var acc = List[Float64](capacity=10 * len(layers))
    for k in range(len(layers)):  # driver-loop: over the layers (model structure)
        ref l = layers[k]
        acc.append(Float64(l.code))
        acc.append(Float64(l.a0))
        acc.append(Float64(l.a1))
        acc.append(l.f)
        for j in range(6):  # small-loop(the six argument words)
            acc.append(Float64(l.args[j]))
    slot[].layer_words = acc^


# ---------------------------------------------------------------- THE DECLARED MODEL (lane w800)
#
# A model whose parameters nothing has made yet (no fit, step or load), or that has none (nn.Sequential(nn.ReLU())), is its
# layers and what configure was given: no model file holds it (MLCKPT01 is a trained model's), and its saved state held the
# construction's settings alone, so the layers added with the layer methods and the configuration were gone after a load
# and nothing said so. Two blocks (core/sequential_blocks.mojo): the words [version, the layer count, the shape's length,
# input_shape given, the unchecked declared sizes, the layout, the compile words' count, the parameter groups' layer lists,
# their name lists, the no_decay names, the group words' count, the module mode, the dtype, the language model dims' count],
# then those lists in that order (a layer: its ten description words and its module; a list of lists: each list's count
# before its items), then the texts (each layer's path and suffix, each declared size's layer name, the layer that set the
# layout, the groups' names, the no_decay names). Once per save or load of such a model.

comptime _DECLARED_VERSION = 1.0
comptime _DECLARED_HEAD = 14


def _declared_export(slot: _SlotP, call: _CallP) raises:
    if (call[].flags & (MEMBER_SAVED_ASK | MEMBER_SAVED_RELEASE)) != 0:
        call[].out_cols = 0 if slot[].has_params or (
            len(slot[].desc.layers) == 0 and len(slot[].compiled) == 0) else 2
        return
    if slot[].has_params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Sequential with parameters is saved as its model file")
    ref d = slot[].desc
    if call[].block == SEQ_BLOCK_DECLARED_TEXTS:
        var texts = List[String]()
        for k in range(len(d.layers)):  # driver-loop: over the layers (model structure)
            texts.append(d.layers[k].path.copy())
            texts.append(d.layers[k].suffix.copy())
        for k in range(len(d.declared)):  # small-loop(the declared sizes still to check)
            texts.append(d.declared[k].name.copy())
        texts.append(d.layout_by.copy())
        for g in range(len(slot[].pg_names)):  # small-loop(the parameter groups)
            texts.extend(slot[].pg_names[g].copy())
        texts.extend(slot[].pg_no_decay.copy())
        slot[].declared_texts = saved_texts(texts)
        call[].dst = saved_row_u8(slot[].declared_texts)
        call[].out_cols = 2
        return
    var w: List[Float64] = [_DECLARED_VERSION, Float64(len(d.layers)), Float64(len(d.shape)),
                            Float64(1.0 if d.has_shape else 0.0), Float64(len(d.declared)), Float64(d.layout),
                            Float64(len(slot[].compiled)), Float64(len(slot[].pg_layers)), Float64(len(slot[].pg_names)),
                            Float64(len(slot[].pg_no_decay)), Float64(len(slot[].pg_words)),
                            Float64(1.0 if slot[].training else 0.0), Float64(slot[].wide), Float64(len(slot[].lm_dims))]
    _layers_words(slot)
    for k in range(len(d.layers)):  # driver-loop: over the layers (model structure)
        for j in range(10):  # small-loop(one layer's description words)
            w.append(slot[].layer_words[10 * k + j])
        w.append(Float64(d.layers[k].module))
    for k in range(len(d.shape)):  # small-loop(input_shape)
        w.append(Float64(d.shape[k]))
    for k in range(len(d.declared)):  # small-loop(the declared sizes still to check)
        w.append(Float64(d.declared[k].layer))
        w.append(Float64(d.declared[k].size))
        w.append(Float64(d.declared[k].code))
    w.extend(slot[].compiled.copy())
    for g in range(len(slot[].pg_layers)):  # small-loop(the parameter groups)
        w.append(Float64(len(slot[].pg_layers[g])))
        for k in range(len(slot[].pg_layers[g])):  # small-loop(one group's layers)
            w.append(Float64(slot[].pg_layers[g][k]))
    for g in range(len(slot[].pg_names)):  # small-loop(the parameter groups)
        w.append(Float64(len(slot[].pg_names[g])))
    w.extend(slot[].pg_words.copy())
    for k in range(len(slot[].lm_dims)):  # small-loop(9 config dimensions)
        w.append(Float64(slot[].lm_dims[k]))
    swap(slot[].declared_words, w)
    call[].dst = walk_row_f64(slot[].declared_words)
    call[].out_cols = 2


struct _DeclaredReader(Movable):
    """The words and texts of a saved declared model, read in order; every count, whole number and text is checked
    against what the file holds."""
    var words: List[Float64]
    var texts: List[String]
    var at: Int
    var text_at: Int

    def __init__(out self, var words: List[Float64], var texts: List[String]):
        self.words = words^
        self.texts = texts^
        self.at = 0
        self.text_at = 0

    def real(mut self) raises -> Float64:
        if self.at >= len(self.words):
            raise saved_damaged(String(_NAME), "its words end early")
        self.at += 1
        return self.words[self.at - 1]

    def whole(mut self) raises -> Int:
        var x = self.real()
        if not (abs(x) <= 9007199254740992.0) or Float64(Int(x)) != x:
            raise saved_damaged(String(_NAME), "a layer word is not a whole number")
        return Int(x)

    def count(mut self) raises -> Int:
        """A list's length: never more than the words and texts of the file, so a number alone sizes nothing."""
        var n = self.whole()
        if n < 0 or n > len(self.words) + len(self.texts):
            raise saved_damaged(String(_NAME), "it states a list longer than its words")
        return n

    def text(mut self) raises -> String:
        if self.text_at >= len(self.texts):
            raise saved_damaged(String(_NAME), "its names end early")
        self.text_at += 1
        return self.texts[self.text_at - 1].copy()


def _declared_import(slot: _SlotP, call: _CallP) raises:
    """The two blocks of a saved declared model into a state made from its settings: the words are kept until the texts
    (the last block) arrive, then the whole is read, checked and taken at once."""
    if call[].block == SEQ_BLOCK_DECLARED:
        if (call[].flags & MEMBER_IMPORT_DONE) != 0:
            raise saved_damaged(String(_NAME), "its names are missing")
        slot[].declared_words = walk_take_f64(call[].x, String(_NAME), "layers")
        return
    if (call[].flags & MEMBER_IMPORT_DONE) == 0 or slot[].has_params:
        raise saved_damaged(String(_NAME), "its names are not its last block")
    var words = List[Float64]()
    swap(words, slot[].declared_words)
    var r = _DeclaredReader(words^, saved_take_texts(call[].x, String(_NAME), "names"))
    if r.real() != _DECLARED_VERSION:
        raise saved_damaged(String(_NAME), "its layers are of another version")
    var layers = r.count()
    var dims = r.count()
    var desc = SeqDesc()
    desc.has_shape = r.whole() != 0
    var sizes = r.count()
    desc.layout = r.whole()
    if desc.layout != SEQ_LAYOUT_NONE and desc.layout != SEQ_LAYOUT_BATCH and desc.layout != SEQ_LAYOUT_TIME:
        raise saved_damaged(String(_NAME), "its layout is none this library has")
    var compiled_count = r.count()
    var group_layers = r.count()
    var group_names = r.count()
    var no_decay = r.count()
    var group_words = r.count()
    var training = r.whole() != 0
    var wide = r.whole()
    if wide != MEMBER_F32 and wide != MEMBER_F64 and wide != SEQ_DTYPE_F16:
        raise saved_damaged(String(_NAME), "its dtype is none this library has")
    var lm = r.count()
    if compiled_count != 0 and compiled_count < SEQ_COMPILE_WORDS:
        raise saved_damaged(String(_NAME), "its configuration is incomplete")
    for k in range(layers):  # driver-loop: over the saved layers (model structure, once per load)
        var code = r.whole()
        var a0 = r.whole()
        var a1 = r.whole()
        var f = r.real()
        var args = List[Int](length=6, fill=0)
        for j in range(6):  # small-loop(six layer argument words)
            args[j] = r.whole()
        _ = seq_append(desc, code, a0, a1, f, args)
        desc.layers[k].module = r.whole()
        desc.layers[k].path = r.text()
        desc.layers[k].suffix = r.text()
    for _ in range(dims):  # small-loop(input_shape)
        desc.shape.append(r.whole())
    for _ in range(sizes):  # small-loop(the declared sizes still to check)
        var layer = r.whole()
        if layer < 0 or layer >= layers:
            raise saved_damaged(String(_NAME), "a declared size names no layer")
        var size = r.whole()
        var code = r.whole()
        desc.declared.append(SeqDeclared(layer, size, code, r.text()))
    desc.layout_by = r.text()
    var compiled = List[Float64](capacity=compiled_count)
    for _ in range(compiled_count):  # small-loop(the compile words)
        compiled.append(r.real())
    var pg_layers = List[List[Int]](capacity=group_layers)
    for _ in range(group_layers):  # small-loop(the parameter groups)
        var one = List[Int]()
        for _ in range(r.count()):  # small-loop(one group's layers)
            one.append(r.whole())
        pg_layers.append(one^)
    var pg_names = List[List[String]](capacity=group_names)
    for _ in range(group_names):  # small-loop(the parameter groups)
        var one = List[String]()
        for _ in range(r.count()):  # small-loop(one group's names)
            one.append(r.text())
        pg_names.append(one^)
    var pg_no_decay = List[String](capacity=no_decay)
    for _ in range(no_decay):  # small-loop(the no_decay names)
        pg_no_decay.append(r.text())
    var pg_words = List[Float64](capacity=group_words)
    for _ in range(group_words):  # small-loop(the groups' words)
        pg_words.append(r.real())
    var lm_dims = List[Int](capacity=lm)
    for _ in range(lm):  # small-loop(9 config dimensions)
        lm_dims.append(r.whole())
    if r.at != len(r.words) or r.text_at != len(r.texts):
        raise saved_damaged(String(_NAME), "it holds more than its layers and configuration")
    slot[].desc = desc^
    slot[].compiled = compiled^
    slot[].pg_layers = pg_layers^
    slot[].pg_names = pg_names^
    slot[].pg_no_decay = pg_no_decay^
    slot[].pg_words = pg_words^
    slot[].groups = List[Float64]()
    slot[].lm_dims = lm_dims^
    slot[].training = training
    slot[].wide = wide
    _changed(slot)


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one block (module note); the slot owns the words until its next fit, method or free."""
    var block = call[].block
    if block == SEQ_BLOCK_DECLARED or block == SEQ_BLOCK_DECLARED_TEXTS:
        _declared_export(slot, call)
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Sequential member has " + String(_BLOCKS) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == _BLOCK_LAYERS:
        if len(slot[].layer_words) == 0:
            _layers_words(slot)
        call[].dst = MemberMatrix(Int(slot[].layer_words.unsafe_ptr()), len(slot[].desc.layers), 10, MEMBER_F64)
        call[].block = block
        call[].out_cols = _BLOCKS
        return
    if not slot[].has_params:
        raise Error("NotFittedError: This Sequential instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_PARAMS:
        call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()), 1, len(slot[].params))
    elif block == _BLOCK_CURVE:
        call[].dst = MemberMatrix(Int(slot[].curve.unsafe_ptr()), 1, slot[].n_iter)
    elif block == _BLOCK_M:
        call[].dst = MemberMatrix(Int(slot[].moment.unsafe_ptr()), 1, len(slot[].moment))
    elif block == _BLOCK_V:
        call[].dst = MemberMatrix(Int(slot[].variance.unsafe_ptr()), 1, len(slot[].variance))
    elif block == _BLOCK_W:
        call[].dst = MemberMatrix(Int(slot[].third.unsafe_ptr()), 1, len(slot[].third))
    elif block == _BLOCK_VAL_CURVE:
        call[].dst = MemberMatrix(Int(slot[].val_curve.unsafe_ptr()), 1, len(slot[].val_curve))
    elif block == _BLOCK_CLASSES:
        if slot[].class_count == 0:
            raise Error("AttributeError: 'Sequential' object has no attribute 'classes_'")
        call[].dst = MemberMatrix(Int(slot[].classes.unsafe_ptr()), 1, slot[].class_count, slot[].class_dtype)
    elif block == _BLOCK_LOOP_MS:
        slot[].loop_ms = fit_loop_ms_words(slot[].loop)
        call[].dst = MemberMatrix(Int(slot[].loop_ms.unsafe_ptr()), 1, len(slot[].loop_ms), MEMBER_F64)
    elif block == _BLOCK_AMP:
        # lane mixed-precision: the scaler's state from the training state (autograd/model.mojo FS_AMP) and
        # compile's factors (the session's state settles first, as every other read of the state does)
        _settle(slot, _entry(call))
        var amp_at = seq_compile_amp_at(slot[].compiled)
        if (amp_at < 0 or slot[].compiled[amp_at + 2] != 1.0 or len(slot[].fit_state) != FIT_STATE_WORDS
                or (Int(slot[].fit_state[FS_AMP]) & AMP_PART_SCALER) == 0):  # amp-fix: the flags word
            raise Error("AttributeError: 'Sequential' object has no attribute 'grad_scaler_state_' (configure with "
                + "grad_scaler=True and fit or train_step first)")
        ref c = slot[].compiled
        ref s = slot[].fit_state
        slot[].amp_out = [Float64(bitcast[DType.float32](UInt32(s[FS_AMP + 1] & Int64(0xFFFFFFFF)))),
                          c[amp_at + 4], c[amp_at + 5], c[amp_at + 6], Float64(s[FS_AMP + 2])]
        call[].dst = MemberMatrix(Int(slot[].amp_out.unsafe_ptr()), 1, len(slot[].amp_out), MEMBER_F64)
    elif block == _BLOCK_FIT_FORM:
        # rt4r2-walk: [fit_loss, ranked, len(sample), sample...], built once per export (a few words)
        var form: List[Float64] = [Float64(slot[].fit_loss), Float64(1.0 if slot[].ranked else 0.0),
                                   Float64(len(slot[].sample))]
        for k in range(len(slot[].sample)):  # small-loop(the per-sample dims, once per export)
            form.append(Float64(slot[].sample[k]))
        slot[].fit_form = form^
        call[].dst = MemberMatrix(Int(slot[].fit_form.unsafe_ptr()), 1, len(slot[].fit_form), MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Sequential member has no block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _import(slot: _SlotP, call: _CallP) raises:
    """IMPORT of a model file's bytes (core/archive_member_entry.mojo: mojolearn_model_load of an MLCKPT01 file):
    read by the core's one reader, every refusal in its words ("mojolearn: the model bytes" in a path's place)."""
    if call[].block == SEQ_BLOCK_DECLARED or call[].block == SEQ_BLOCK_DECLARED_TEXTS:
        _declared_import(slot, call)
        return
    if call[].block != SEQ_BLOCK_CHECKPOINT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Sequential member imports only its checkpoint block")
    var n = call[].x.rows * call[].x.cols
    var raw = List[UInt8](length=n, fill=0)
    if n > 0:
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(raw.unsafe_ptr())), src=_U8P(unsafe_from_address=call[].x.data),
                      count=n)
    var name = String("the model bytes")
    var ck = model_checkpoint_read_bytes(raw^, name)
    _load_checkpoint_into(slot, ck, name)


def _outputs(slot: _SlotP, call: _CallP) raises:
    """OUTPUTS of a fitted state: predict n_outputs float32 values a row (a classifier one label in classes_'
    dtype), predict_proba the class probabilities."""
    if not slot[].has_params:
        raise _not_fitted(slot)
    var loss = slot[].fit_loss
    var asked = call[].flags & 255
    if asked == MEMBER_OP_PREDICT:
        if _classifying(loss):
            call[].out_cols = 1
            call[].out_dtype = slot[].class_dtype
        else:
            call[].out_cols = slot[].n_outputs
            call[].out_dtype = MEMBER_F32
    elif asked == MEMBER_OP_PREDICT_PROBA:
        call[].out_cols = 2 if loss == SEQ_LOSS_BCE_WITH_LOGITS else slot[].n_outputs
        call[].out_dtype = MEMBER_F32
    else:
        member_unsupported(_NAME, asked)
    call[].classes = slot[].class_count


def _capabilities() -> Int:
    # lane core10 (wave 6 item 5, TWO-STATE CALLS): GIL_FREE | STATE_LOCKED. A Sequential's calls touch its own slot (the
    # store's lock covers mint / free / lookup) and, only when the call NAMES them, another Sequential's layers (the
    # container methods, `member_state_find` of a handle given at the call: BORROWED, nothing held) or a BatchSource
    # (fit(source=)); it keeps no other state's handle (compile's param groups are copied words) and no other state
    # keeps a Sequential's. So a call naming no other state runs under this state's own core lock, and two independent
    # models train at once; a call naming one takes the process lock and both states' locks (capi `_call_locks`)
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_EXPORT | MEMBER_CAN_TRANSFORM
            | MEMBER_CAN_STEPS | MEMBER_CAN_MULTI_OUTPUT | MEMBER_X_AS_GIVEN | MEMBER_Y_AS_GIVEN | MEMBER_GIL_FREE
            | MEMBER_STATE_LOCKED)


def _new(call: _CallP) raises:
    if call[].param_count < _NEW_FIXED or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Sequential member takes at least two parameters")
    var w = _F64P(unsafe_from_address=call[].params)
    var kind = Int(w[unsafe_offset=0])
    if kind == SEQ_UNET_FORM:
        if call[].param_count != SEQ_UNET_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the UNet form takes " + String(SEQ_UNET_WORDS) + " parameters")
        var words = List[Float64](capacity=SEQ_UNET_WORDS)
        for k in range(SEQ_UNET_WORDS):  # small-loop(the UNet words)
            words.append(w[unsafe_offset=k])
        call[].state = _mint(seq_unet(words))
        return
    if kind == SEQ_FNO_FORM:
        if call[].param_count != SEQ_FNO_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the FNO form takes " + String(SEQ_FNO_WORDS) + " parameters")
        var words = List[Float64](capacity=SEQ_FNO_WORDS)
        for k in range(SEQ_FNO_WORDS):  # small-loop(the FNO words)
            words.append(w[unsafe_offset=k])
        call[].state = _mint(seq_fno(words))
        return
    if kind == SEQ_LM_FORM:
        if call[].param_count != SEQ_LM_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the LanguageModel form takes " + String(SEQ_LM_WORDS) + " parameters")
        var dims = List[Int](capacity=SEQ_LM_DIMS)
        for k in range(SEQ_LM_DIMS):  # small-loop(9 config dimensions)
            dims.append(Int(w[unsafe_offset=1 + k]))
        var compiled = List[Float64](capacity=SEQ_COMPILE_WORDS)
        for k in range(SEQ_COMPILE_WORDS):  # small-loop(the compile words)
            compiled.append(w[unsafe_offset=1 + SEQ_LM_DIMS + k])
        call[].state = _mint(seq_language_model(dims))
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        slot[].compiled = compiled^
        slot[].lm_dims = dims^  # leftovers3: load_registry's map (LanguageModel(parameters=))
        return
    if kind == SEQ_CHECKPOINT_FORM:
        # Sequential.load(path): the file read by the core's one reader
        var count = Int(w[unsafe_offset=1])
        var path = member_words_take_text(call[].params, 2, count)
        var ck = model_checkpoint_read_bytes(_read_bytes(path), path)
        call[].state = _mint(SeqDesc())
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        try:
            _load_checkpoint_into(slot, ck, path)
        except error:
            _release_state(call[].state, Int(slot))
            call[].state = 0
            raise error^
        return
    if w[unsafe_offset=0] != 0.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown Sequential member kind")
    var rank = Int(w[unsafe_offset=1])
    # lane w640 (S4): Sequential(*layers): after the input_shape's words, at SEQ_NEW_LAYERS_AT, the layer count and
    # each layer object's SEQ_FORM_SPEC words (autograd/sequential_admit.mojo `sequential_layers_hook`)
    var layers = 0
    if call[].param_count > SEQ_NEW_LAYERS_AT:
        layers = Int(w[unsafe_offset=SEQ_NEW_LAYERS_AT])
        if layers < 1 or call[].param_count != SEQ_NEW_LAYERS_AT + 1 + layers * SEQ_NEW_LAYER_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Sequential member's layers take " + String(SEQ_NEW_LAYER_WORDS)
                + " parameters each after the layer count")
    if rank < 0 or rank > 6 or (layers == 0 and call[].param_count != _NEW_FIXED + rank):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Sequential member takes 2 + (input_shape rank) parameters")
    var desc = SeqDesc()
    if rank > 0:
        desc.has_shape = True
        for k in range(rank):  # small-loop(the input_shape's dimensions)
            desc.shape.append(Int(w[unsafe_offset=_NEW_FIXED + k]))
    for i in range(layers):  # driver-loop: over the declared layers (model structure, once per construction)
        var at = SEQ_NEW_LAYERS_AT + 1 + i * SEQ_NEW_LAYER_WORDS
        var form = List[Float64](capacity=SEQ_NEW_LAYER_WORDS)
        for k in range(SEQ_NEW_LAYER_WORDS):  # small-loop(one layer's form words)
            form.append(w[unsafe_offset=at + k])
        seq_add_module(desc, form)  # lane w677: each declared layer one module (state_dict's index)
    call[].state = _mint(desc^)


# ---------------------------------------------------------------------------------------------------------------
# THE FLOAT64 AND FLOAT16 MODELS (lane seq-dtypes, 2026-12-07; sequence/seq_wide.mojo): reached only when the slot's
# dtype is not float32 (`to(dtype=)`), so the float32 bodies above are the float32 model's, unchanged.


def _wide_refuse(slot: _SlotP, what: String) -> Error:
    return Error("ValueError: Sequential(dtype='" + wide_dtype_name(slot[].wide) + "').fit: " + what
        + " is available for float32 models (call .to(dtype='float32') first)")


def _wide_plan(slot: _SlotP) raises:
    """The kept program's plan for the model's dtype into slot.w_plan (the kept program: `_program` /
    `_fitted_program` ran first), built once per program rebuild (lane audit-wide: the description was parsed and
    the plan built every call before). Callers read it in place (`ref plan = slot[].w_plan`). Per call: one Bool
    test."""
    if slot[].w_plan_ok:
        return
    var spec = parse_model(slot[].prog, model_float_words(slot[].prog_scal), True)  # (`_program` admitted it)
    slot[].w_plan = seq_wide_plan(spec, slot[].prog_scal, slot[].wide)
    # clip_grad_norm_ reads the parameter tensors, as the float32 fit's (autograd/optim.mojo, one order)
    var offsets = List[Int]()
    var names = List[String]()
    model_layout(slot[].w_plan.spec, offsets, names)
    slot[].w_plan.clip = clip_layout_table(offsets, slot[].w_plan.NP, slot[].w_plan.clip_words)
    slot[].w_plan_ok = True


def _wide_cfg(slot: _SlotP) raises -> WideConfig:
    """The kept compile words of a wide model (`_wide_config`, its refusals in its words), built once per program or
    compile change (lane audit-wide: param_groups' tensor layout, a list of strings, was built every step call);
    each call takes its own copy (it sets the call's seed, batch and held state). `_wide_plan` ran first."""
    if not slot[].w_cfg_ok:
        slot[].w_cfg = _wide_config(slot, slot[].w_plan)
        slot[].w_cfg_ok = True
    return slot[].w_cfg.copy()


def _wide_session_ensure(slot: _SlotP, n_params: Int) raises -> Int:
    """lane audit-wide: the arena of the model's training session, PINNED (seq_wide_session_unpin after the call): the
    held one, or one opened with the slot's words (params_, and the optimizer buffers it holds, zeros for those it does
    not: the session store's four ranges always hold words), so that predict / predict_proba / evaluate / a forward
    read the parameters on the column in place, as the float32 model's resident block does, instead of uploading
    them every call. 0: no session (no parameters of this size, or a full store: the call uploads as before)."""
    var owner = Int(slot)
    if slot[].w_session != 0:
        if slot[].w_session_n == n_params:
            var at = seq_wide_session_find(owner, slot[].w_session)
            if at == 0:
                slot[].w_session = 0
                slot[].w_session_n = 0
                raise seq_wide_session_lost()
            return at
        _wide_settle(slot)
    var whole = n_params * wide_item(slot[].wide)
    if not slot[].has_params or len(slot[].w_params) != whole:
        return 0
    var zeros = List[UInt8]()
    var m = Int(slot[].w_moment.unsafe_ptr())
    var v = Int(slot[].w_variance.unsafe_ptr())
    var w = Int(slot[].w_third.unsafe_ptr())
    if len(slot[].w_moment) != whole or len(slot[].w_variance) != whole or len(slot[].w_third) != whole:
        zeros = List[UInt8](length=whole, fill=0)
        if len(slot[].w_moment) != whole:
            m = Int(zeros.unsafe_ptr())
        if len(slot[].w_variance) != whole:
            v = Int(zeros.unsafe_ptr())
        if len(slot[].w_third) != whole:
            w = Int(zeros.unsafe_ptr())
    var r = seq_wide_session_open(owner, n_params, slot[].wide, Int(slot[].w_params.unsafe_ptr()), m, v, w,
                                  slot[].w_plan.clip_words)
    _ = zeros.unsafe_ptr()
    _ = slot[].w_params.unsafe_ptr()
    _ = slot[].w_moment.unsafe_ptr()
    _ = slot[].w_variance.unsafe_ptr()
    _ = slot[].w_third.unsafe_ptr()
    if r[1] != 0:
        slot[].w_session = r[0]
        slot[].w_session_n = n_params
        slot[].w_session_dirty = False
    return r[1]


def _wide_settle(slot: _SlotP) raises:
    """lane audit-wide: end the wide training session (the session store's module note), its parameters and optimizer
    buffers into the slot's w_* arrays (one download of the four ranges): every wide operation but the steps and
    evaluate settles first. One Int compare when none is held."""
    if slot[].w_session == 0:
        return
    var token = slot[].w_session
    var n = slot[].w_session_n
    var item = wide_item(slot[].wide)
    slot[].w_session = 0
    slot[].w_session_n = 0
    if not slot[].w_session_dirty:
        # nothing wrote it (predict, evaluate, a forward without batch_norm): the slot's arrays are its words
        seq_wide_session_drop(Int(slot))
        return
    slot[].w_session_dirty = False
    slot[].w_params = List[UInt8](length=n * item, fill=0)
    slot[].w_moment = List[UInt8](length=n * item, fill=0)
    slot[].w_variance = List[UInt8](length=n * item, fill=0)
    slot[].w_third = List[UInt8](length=n * item, fill=0)
    seq_wide_session_settle(Int(slot), token, n, slot[].wide, Int(slot[].w_params.unsafe_ptr()),
                            Int(slot[].w_moment.unsafe_ptr()), Int(slot[].w_variance.unsafe_ptr()),
                            Int(slot[].w_third.unsafe_ptr()))
    _ = slot[].w_params.unsafe_ptr()
    _ = slot[].w_third.unsafe_ptr()
    slot[].token = seq_resident_token()  # w_params was written: the predict's kept blocks are never read again


def _wide_fit(slot: _SlotP, call: _CallP) raises:
    """fit of a float64 / float16 model: the door's `sequential_fit` words and refusals where they apply, the options
    the wide model does not train with refused by name (`_wide_refuse`), then sequence/seq_wide.mojo `seq_wide_fit`."""
    var o = _options(call)
    if o[1] < _FIT_WORDS:
        raise Error("RuntimeError: mojolearn core: Sequential.fit packed " + String(o[1]) + " option words, not "
            + String(_FIT_WORDS))
    var w = _F64P(unsafe_from_address=o[0])
    var lengths_a = seq_array(call, _FA_LENGTHS)
    var vcount = call[].array_count - _FA_VALIDATION if call[].array_count > _FA_VALIDATION else 0
    if w[unsafe_offset=_FW_SOURCE] != 0.0:
        raise _wide_refuse(slot, "source= (a BatchSource stream, read on the host a batch at a time)")
    if len(slot[].desc.layers) == 0:
        raise Error("ValueError: add at least one layer before fit")
    if len(slot[].compiled) == 0:
        raise Error("ValueError: call configure before fit")
    # lane seq-dtypes2: `_fit`'s admissions of validation_data, restore_best_weights and resume, in its words
    if vcount != 0:
        if vcount == 3 and not lengths_a.given():
            raise Error("ValueError: validation_data=(X, y, lengths) needs the training lengths (fit(..., lengths=))")
        if vcount == 2 and lengths_a.given():
            raise Error("ValueError: with lengths, validation_data takes (X, y, lengths)")
    var restore_best = w[unsafe_offset=_FW_RESTORE_BEST] != 0.0
    if restore_best and vcount == 0:
        raise Error("ValueError: restore_best_weights requires validation_data")
    var resume = w[unsafe_offset=_FW_RESUME] != 0.0
    if resume and (len(slot[].fit_state) == 0 or len(slot[].w_params) == 0):
        raise Error("ValueError: resume=True continues an earlier fit: call fit (or Sequential.load of a model "
                    + "saved with its optimizer state) first")
    if seq_array(call, _FA_TARGET_LENGTHS).given():
        raise _wide_refuse(slot, "target_lengths (the ctc loss)")
    if seq_array(call, _FA_GRAPH).given():
        raise _wide_refuse(slot, "graph")
    if w[unsafe_offset=_FW_STEPS_GIVEN] != 0.0:
        raise _wide_refuse(slot, "steps (it bounds a source= stream)")
    # lane dist-train's fit plan (devices, logical_shards, checkpoint_every / checkpoint_path) runs float32 models
    if _fit_plan_words(call).given():
        raise _wide_refuse(slot, "devices, logical_shards and checkpoint_every (the fit plan)")
    var batch = Int(w[unsafe_offset=_FW_BATCH]) if w[unsafe_offset=_FW_BATCH_GIVEN] != 0.0 else (slot[].batch if resume else 32)
    var shuffle = (w[unsafe_offset=_FW_SHUFFLE] != 0.0) if w[unsafe_offset=_FW_SHUFFLE_GIVEN] != 0.0 else (slot[].shuffle if resume else True)
    var epochs = Int(w[unsafe_offset=_FW_EPOCHS])
    if epochs < 1 or batch < 1:
        raise Error("ValueError: epochs and batch_size must be >= 1")
    var seed_lo = Int(w[unsafe_offset=_FW_SEED])
    var seed_hi = Int(w[unsafe_offset=_FW_SEED + 1])
    ref x = call[].x
    if x.data == 0:
        raise Error("ValueError: X must have shape (n_samples, ...) with 2 to 8 dimensions")
    var xd = _cast_in(x, "X")
    var n = x.rows
    var d = x.cols
    if n < 1 or n >= 16777216:
        raise Error("model fit: the number of samples must be between 1 and 2^24 - 1")
    if resume and d != slot[].n_features:
        raise Error("ValueError: X has a different feature count from the fitted model")
    _dims_into(x, slot[].s_dims)
    var sample = List[Int]()
    var ranked = _fit_sample(slot, resume, slot[].s_dims, sample)
    if resume and (ranked != slot[].ranked or sample != slot[].sample):
        raise Error("ValueError: resume=True takes inputs of the shape the model was fitted on")
    # load_state_dict's weights (a wide model's w_params, in its dtype): the fit starts from them
    var warm = not resume and slot[].imported and len(slot[].w_params) > 0
    if warm and (d != slot[].n_features or ranked != slot[].ranked or sample != slot[].sample):
        raise Error("ValueError: X has a different feature count or sample shape from the imported weights")
    _program(slot, 0 if ranked else d, sample, ranked)
    var n_out = slot[].prog_outputs
    _wide_plan(slot)
    ref plan = slot[].w_plan
    if d != plan.D:
        raise Error("model fit: X must be (n_samples, " + String(plan.D) + ")")
    if warm:
        _params_held(len(slot[].w_params) // wide_item(slot[].wide), plan.NP)
    var cfg = _wide_cfg(slot)
    var loss = cfg.loss
    var opt = cfg.opt
    cfg.restore_best = restore_best
    cfg.batch = batch
    cfg.epochs = epochs
    cfg.shuffle = shuffle
    cfg.seed = (UInt64(seed_hi) << 32) | UInt64(seed_lo)
    # the targets (the door's `sequential_targets`)
    ref y = call[].y
    if not y.given():
        raise Error("TypeError: Sequential.fit() missing 1 required positional argument: 'y'")
    var labels = _classifying(loss)
    var yd = _cast_in(y, "y")
    if y.rows != n or (labels and y.cols != 1):
        raise Error("ValueError: y must hold one target row per input sample")
    var y_1d = False
    if labels:
        if n_out < 2 and loss != SEQ_LOSS_BCE_WITH_LOGITS:
            raise Error("model fit: cross_entropy needs at least two outputs")
        var last = plan.kinds[plan.n - 1]
        if loss != SEQ_LOSS_NLL and (last == LAYER_SOFTMAX or last == LAYER_SIGMOID):
            raise Error("model fit: cross_entropy and bce_with_logits take logits; remove the final "
                        + "Softmax or Sigmoid layer")
    else:
        var y_ndim = Int(w[unsafe_offset=_FW_Y_NDIM]) if o[1] > _FW_Y_NDIM else 0
        y_1d = (y_ndim == 1) if y_ndim > 0 else (y.cols == 1)
        if y.cols != n_out:
            raise Error("ValueError: y has " + String(y.cols) + " outputs but the model has " + String(n_out))
    var class_dtype = y.dtype & 255
    var classes = List[UInt8](length=n * yd.itemsize if labels else 0, fill=0)
    var data = WideData(xd, yd, labels, Int(classes.unsafe_ptr()))
    data.lens = _wide_lengths(call[].route, lengths_a, n, plan, "lengths")
    if vcount != 0:
        if vcount != 2 and vcount != 3:
            raise Error("ValueError: validation_data must be (X, y), or (X, y, lengths) with lengths")
        var va = seq_array(call, _FA_VALIDATION)
        var vb = seq_array(call, _FA_VALIDATION + 1)
        if va.rank < 2 or va.rank > 8:
            raise Error("ValueError: validation X must have shape (n_samples, ...) with 2 to 8 dimensions")
        var vxd = seq_array_cast_in(va, "validation X")
        var vdims = List[Int]()
        seq_array_dims_into(va, vdims)
        var vsample = List[Int]()
        var vranked = seq_sample_shape(slot[].desc, vdims, vsample)
        if vranked != ranked or vsample != sample or vxd.cols != d:
            raise Error("ValueError: validation inputs must have the training sample shape")
        if vb.rank < 1 or vb.rank > 2 or vb.dim(0) != vxd.rows:
            raise Error("ValueError: validation targets must match the validation rows")
        if labels and vb.rank != 1:
            raise Error("ValueError: validation classification targets must be a vector")
        var vyd = seq_array_cast_in(vb, "validation y")
        if labels and (vyd.kind != yd.kind or vyd.itemsize != yd.itemsize):
            raise _wide_refuse(slot, "validation labels of another dtype than y's")
        if not labels and vyd.cols != n_out:
            raise Error("ValueError: validation targets must match the validation rows")
        data.has_val = True
        data.VX = vxd
        data.VY = vyd
        if vcount == 3:
            data.vlens = _wide_lengths(call[].route, seq_array(call, _FA_VALIDATION + 2), vxd.rows, plan, "validation lengths")
    # the starting buffers: resume's (params, the optimizer buffers, the epoch and step), load_state_dict's weights
    var st = WideState()
    if resume:
        if slot[].fit_state[FS_OPT] != Int64(opt) or Int(slot[].fit_state[FS_NPARAMS]) != plan.NP:
            raise Error("ValueError: resume=True continues the optimizer the model was fitted with; call configure "
                + "with it, or fit without resume")
        cfg.given_params = True
        cfg.given_moments = True
        cfg.start_epoch = Int(slot[].fit_state[FS_EPOCH])
        cfg.start_step = Int(slot[].fit_state[FS_STEP])
        cfg.mu_prod = bitcast[DType.float64](slot[].fit_state[FS_MU])
        if cfg.mu_prod == 0.0:
            cfg.mu_prod = 1.0
    elif warm:
        cfg.given_params = True
    # lane audit-wide: the slot's buffers are LENT to the fit (swapped in, and back on a refusal; the fit reads them
    # once into its arena and answers new ones): each was copied before
    if cfg.given_params:
        swap(st.params, slot[].w_params)
    if cfg.given_moments:
        swap(st.moment, slot[].w_moment)
        swap(st.variance, slot[].w_variance)
        swap(st.third, slot[].w_third)
    var k = 0
    try:
        k = seq_wide_fit(slot[].wide, plan, cfg, data, st)
    except error:
        if cfg.given_params:
            swap(st.params, slot[].w_params)
        if cfg.given_moments:
            swap(st.moment, slot[].w_moment)
            swap(st.variance, slot[].w_variance)
            swap(st.third, slot[].w_third)
        raise error^
    _ = classes.unsafe_ptr()
    # the fitted fields (`_fitted`'s, the float32 lists empty but the curve and the training-state words, which the
    # checkpoint writes); a resumed fit's curve continues the earlier one
    var curve = List[Float64]()
    if resume:
        curve = slot[].w_curve.copy()
    for e in range(len(st.curve)):  # driver-loop: over this fit's epochs' curve words
        curve.append(st.curve[e])
    var n_iter = len(curve)
    var curve32 = List[Float32](capacity=n_iter)
    for e in range(n_iter):  # driver-loop: over the epochs' curve words
        curve32.append(Float32(curve[e]))
    var state = List[Int64](length=FIT_STATE_WORDS, fill=0)
    state[FS_VALID] = 1
    state[FS_EPOCH] = Int64(cfg.start_epoch + st.epochs_run)
    state[FS_STEP] = Int64(st.steps)
    state[FS_OPT] = Int64(opt)
    state[FS_NPARAMS] = Int64(plan.NP)
    state[FS_SEED_LO] = Int64(seed_lo)
    state[FS_SEED_HI] = Int64(seed_hi)
    state[FS_MU] = bitcast[DType.int64](st.mu_prod)
    # an owned field leaves its aggregate by swap (lane audit-wide: `st.params^` moved fields out of `st`)
    swap(slot[].w_params, st.params)
    swap(slot[].w_moment, st.moment)
    swap(slot[].w_variance, st.variance)
    swap(slot[].w_third, st.third)
    slot[].w_curve = curve^
    slot[].params = List[Float32]()
    slot[].moment = List[Float32]()
    slot[].variance = List[Float32]()
    slot[].third = List[Float32]()
    if not resume:
        _bn_restart(slot, warm)  # lane w677: num_batches_tracked of the new training state (one compare a fit)
    slot[].fit_state = state^
    slot[].curve = curve32^
    slot[].has_params = True
    slot[].n_iter = n_iter
    slot[].sample = sample^
    slot[].ranked = ranked
    slot[].n_features = d
    slot[].n_outputs = n_out
    slot[].fit_loss = loss
    slot[].target = (2 if loss == SEQ_LOSS_BCE_WITH_LOGITS else 1) if labels else 0
    slot[].batch = batch
    slot[].shuffle = shuffle
    slot[].y_1d = y_1d
    slot[].imported = False
    slot[].token = seq_resident_token()
    slot[].fitted = True
    if labels:
        classes.resize(k * yd.itemsize, 0)
        slot[].class_count = k
        slot[].class_dtype = class_dtype
    else:
        slot[].class_count = 0
    slot[].classes = classes^
    if data.has_val:
        slot[].epochs_run = st.epochs_run
        slot[].best_epoch = st.best_epoch
        var vc = List[Float32](capacity=len(st.val_curve))
        for e in range(len(st.val_curve)):  # driver-loop: over the epochs' validation words
            vc.append(Float32(st.val_curve[e]))
        slot[].val_curve = vc^
    else:
        slot[].epochs_run = st.epochs_run
        slot[].best_epoch = -1
        slot[].val_curve = List[Float32]()
    _ = data.lens.unsafe_ptr()
    slot[].loop = fit_loop_words()
    slot[].scalars = [Float64(n_iter), Float64(d), Float64(n_out), Float64(slot[].class_count),
                      Float64(slot[].epochs_run), Float64(slot[].best_epoch)]


def _wide_loss_ok(loss: Int) -> Bool:
    """The losses a float64 / float16 model trains (sequence/seq_wide.mojo `_loss_launch`)."""
    return (loss == SEQ_LOSS_MSE or loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_BCE_WITH_LOGITS
            or loss == SEQ_LOSS_HUBER or loss == SEQ_LOSS_L1 or loss == SEQ_LOSS_SMOOTH_L1 or loss == SEQ_LOSS_NLL
            or loss == SEQ_LOSS_KL_DIV or loss == SEQ_LOSS_BCE or loss == SEQ_LOSS_POISSON_NLL
            or loss == SEQ_LOSS_SOFT_MARGIN or loss == SEQ_LOSS_MULTILABEL_SOFT_MARGIN
            or loss == SEQ_LOSS_HINGE_EMBEDDING)


def _wide_lengths(route: DeviceRoute, a: SeqArray, n: Int, plan: WidePlan, name: String) raises -> List[Int32]:
    """A wide fit's or predict's lengths (the door's `_sequential_lengths` admission cast, then int32): each a whole
    number from 1 to the input's sequence length (the sample's first axis). Empty: none given. Admission: one host
    pass over the n length words (the float32 door's own cast copy), before any work. A wide model's masks are planned
    on the host from these integers, so a predict's lengths in a slot (lane w1198) come home, once and counted."""
    var out = List[Int32]()
    if not a.given():
        return out^
    var f = List[Float32]()
    var at = _lengths_into(a, n, f, name)
    if at < 0:
        f = member_handoff_home(route, member_word_view(at, n, 1))
    var T = plan.spec.sample.d[0] if plan.spec.sample.ndim >= 1 else 1
    out = List[Int32](length=n, fill=0)
    for r in range(n):  # admission: the lengths vector's one cast (n words, the door's)
        var v = f[r]
        if not (v >= Float32(1) and v <= Float32(T)) or Float32(Int(v)) != v:
            raise Error("ValueError: " + name + " must be whole numbers from 1 to the sequence length " + String(T))
        out[r] = Int32(Int(v))
    return out^


def _wide_eps_check(slot: _SlotP, opt: Int, eps: Float64) raises:
    """rt4 round 2 (2026-12-08; smoke 3347bc5613 seq_dtypes :212/:236, NaN loss and probabilities at the defaults): the
    float16 model rounds every optimizer word to float16, as PyTorch's half-precision optimizers compute (`denom.add_
    (eps)` in float16, seq_wide.mojo `_opt_body`); an eps below half float16's smallest subnormal (2^-25: the default
    1e-8) rounds to 0 and a zero gradient divides 0 by 0. PyTorch does not rescue it (it returns NaN); the product
    refuses it in words naming the alternatives. sgd (0) and lion (7) read no eps. Once per compile change and per
    param group, nothing per step."""
    if slot[].wide == WIDE_F16 and opt != WIDE_OPT_SGD and opt != 7 and eps > 0.0 and eps.cast[DType.float16]() == Float16(0):
        raise Error("ValueError: Sequential(dtype='float16').fit: eps=" + String(eps) + " rounds to 0 in float16, "
            + "so the optimizer divides by zero and the loss becomes NaN; configure with eps >= 6e-8 (for example "
            + "eps=1e-4), or train in float32 (call .to(dtype='float32') first)")


def _wide_runs_into(slot: _SlotP, plan: WidePlan, mut cfg: WideConfig) raises:
    """param_groups' runs for a wide fit (autograd/nn_pgseq.mojo's words: [G, T, D, G groups of (lr, flags, f1, f2,
    eps, weight_decay, f7, 0), T group indices]): per maximal stretch of tensors of one group, its first word, words
    and the group's configuration. Once a fit, model structure only."""
    ref gw = slot[].groups
    var G = Int(gw[0])
    var T = Int(gw[1])
    var offsets = List[Int]()
    var layout = List[String]()
    model_layout(plan.spec, offsets, layout)
    if G < 1 or T != len(offsets) - 1 or len(gw) != 3 + G * PGSEQ_GROUP_WORDS + T:
        raise Error("model fit: the parameter groups do not match this model's " + String(len(offsets) - 1)
                    + " parameter tensors; call configure again")
    var at = 3 + G * PGSEQ_GROUP_WORDS
    var k = 0
    while k < T:  # driver-loop: over parameter tensors (model structure, once a fit)
        var g = Int(gw[at + k])
        if g < 0 or g >= G:
            raise Error("model fit: the parameter-group words are damaged; call configure again")
        var e = k + 1
        while e < T and Int(gw[at + e]) == g:  # driver-loop: over the run's tensors
            e += 1
        var wo = 3 + g * PGSEQ_GROUP_WORDS
        nn_optim_admit(cfg.opt, Int(gw[wo + 1]), gw[wo + 2], gw[wo + 3], gw[wo + 4], gw[wo + 5], gw[wo + 6],
                       cfg.sched, cfg.sched_args)
        _wide_eps_check(slot, cfg.opt, gw[wo + 4])  # rt4 round 2: a group's own eps, as compile's
        var first: List[Float64] = [Float64(offsets[k]), Float64(offsets[e] - offsets[k]), gw[wo], gw[wo + 1],
                                    gw[wo + 2], gw[wo + 3], gw[wo + 4], gw[wo + 5], gw[wo + 6]]
        for q in range(9):  # small-loop(9: a run's words)
            cfg.runs.append(first[q])
        k = e


def _wide_weights_admit(loss: Int, count: Int, plan: WidePlan) raises:
    """The float32 fit's admission of a loss's `count` weights (autograd/model.mojo), in its words."""
    if loss == SEQ_LOSS_BCE or loss == SEQ_LOSS_BCE_WITH_LOGITS or loss == SEQ_LOSS_MULTILABEL_SOFT_MARGIN:
        if plan.spec.version == SPEC2_VERSION and plan.spec.out_shape[plan.n - 1].ndim != 1:
            raise Error("ValueError: Sequential.fit: the loss's weight= weighs the outputs of a model with one row "
                        + "of outputs a sample; flatten() the output first")
    elif loss != SEQ_LOSS_CROSS_ENTROPY and loss != SEQ_LOSS_NLL:
        raise Error("ValueError: Sequential.fit: a loss weight= weights the classes of CrossEntropyLoss or NLLLoss "
                    + "on class labels (one label a sample)")
    if count != plan.O:
        raise Error("ValueError: Sequential.fit: the loss's weight= holds " + String(count) + " weights; the model scores "
                    + String(plan.O) + " classes (one weight a class, as torch's weight)")


def _wide_config(slot: _SlotP, plan: WidePlan) raises -> WideConfig:
    """The compile words of a float64 / float16 model as its fit and steps read them, every refusal of what it does
    not train by name (`_wide_refuse`), the fit's admissions of the rate, schedule and optimizer, param_groups' runs.
    Once a call."""
    ref c = slot[].compiled
    var loss = Int(c[SEQ_C_LOSS])
    if not _wide_loss_ok(loss):
        raise _wide_refuse(slot, "loss='" + _loss_name(loss) + "' (this dtype trains mse, cross_entropy, "
            + "bce_with_logits, huber, l1, smooth_l1, nll, kl_div, bce, poisson_nll, soft_margin, "
            + "multilabel_soft_margin and hinge_embedding)")
    var red = Int(c[SEQ_C_REDUCTION])
    if red != 0 and red != 1 and not (red == 2 and loss == SEQ_LOSS_KL_DIV):
        raise _wide_refuse(slot, "reduction='batchmean' with loss='" + _loss_name(loss) + "'")
    var opt = Int(c[SEQ_C_OPT])
    if not (opt == WIDE_OPT_SGD or opt == WIDE_OPT_ADAM or opt == WIDE_OPT_ADAMW or opt == 3 or opt == 4 or opt == 7
            or opt == 8 or opt == 9 or opt == 12 or opt == 13 or opt == 14 or opt == 15):  # (14, 15: amsgrad, w1065)
        raise _wide_refuse(slot, "this optimizer (lamb, adafactor and scikit-learn's adam and sgd; this dtype trains "
            + "sgd, adam, adamw, rmsprop, adagrad, lion, adamax, nadam, radam and adadelta)")
    var sched = Int(c[SEQ_C_SCHED])
    if sched == NN_SCHED_PLATEAU:
        raise _wide_refuse(slot, "reduce_on_plateau (its rate is the fit's monitored state)")
    if sched < 0 or sched > 13:
        raise Error("ValueError: unknown learning-rate schedule code " + String(sched))
    if c[SEQ_C_LOSS_WORDS] != 0.0:
        raise _wide_refuse(slot, "ignore_index and p")
    var ms_at = SEQ_COMPILE_WORDS + (NN_AMP_WORDS if seq_compile_amp_at(c) >= 0 else 0)
    var cfg = WideConfig()
    cfg.loss = loss
    # lane w1422: the loss object's weight=, PoissonNLLLoss's eps (the same words), label_smoothing (the scalar's negative)
    # and log_target (the scalar 2), as the float32 fit reads them (autograd/model.mojo)
    var cw = seq_compile_cw_words(c, ms_at)
    if cw > 0:
        if loss == SEQ_LOSS_POISSON_NLL:
            cfg.poisson_eps = c[ms_at + 2]
        else:
            _wide_weights_admit(loss, cw - 2, plan)
            for k in range(2, cw):  # small-loop(one weight a class or an output, once per compile)
                cfg.weights.append(c[ms_at + k])
        ms_at += cw
    if loss == SEQ_LOSS_CROSS_ENTROPY and c[SEQ_C_SCALAR] < 0.0:
        cfg.smoothing = -c[SEQ_C_SCALAR]
    cfg.log_target = loss == SEQ_LOSS_KL_DIV and c[SEQ_C_SCALAR] == 2.0
    cfg.reduction_sum = red == 1
    cfg.batchmean = red == 2
    cfg.opt = opt
    cfg.flags = Int(c[SEQ_C_FLAGS])
    cfg.f7 = c[SEQ_C_F7]
    cfg.loss_k = c[SEQ_C_SCALAR]
    for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
        cfg.sched_args[k] = c[SEQ_C_SCHED_ARGS + k]
    for k in range(2, seq_compile_ms_words(c, ms_at)):  # small-loop(the milestones past the eighth, once per call)
        cfg.sched_args.append(c[ms_at + k])
    if c[SEQ_C_TRAIN] != 0.0:
        cfg.clip_norm = c[SEQ_C_TRAIN + 1]
        cfg.clip_value = c[SEQ_C_TRAIN + 2]
        cfg.accum = max(1, Int(c[SEQ_C_TRAIN + 3]))
    cfg.codes = _classifying(loss)
    if loss == SEQ_LOSS_BCE_WITH_LOGITS and plan.O != 1:
        # lane w703e: the float32 fit's admission (autograd/model.mojo): one logit against the label's 0 / 1
        raise Error("model fit: code-value targets need a model with one output")
    cfg.lr = c[SEQ_C_LR]
    cfg.f1 = c[SEQ_C_F1]
    cfg.f2 = c[SEQ_C_F2]
    cfg.eps = c[SEQ_C_EPS]
    _wide_eps_check(slot, opt, cfg.eps)  # rt4 round 2: an eps 0 in float16 refused (its note)
    cfg.wd = c[SEQ_C_WD]
    cfg.sched = sched
    cfg.step_size = Int(c[SEQ_C_STEP_SIZE])
    cfg.gamma = c[SEQ_C_GAMMA]
    cfg.patience = Int(c[SEQ_C_NO_CHANGE])
    cfg.tol = c[SEQ_C_TOL]
    if not (cfg.lr >= 0.0 and cfg.lr < 1.0e308):  # (0 served: autograd/nn_optim.mojo `nn_lr_served`)
        raise Error("model fit: the learning rate must be 0 or more and finite")
    if sched == 1 and cfg.step_size < 1:
        raise Error("model fit: the step schedule's step size must be at least 1 epoch")
    if (sched == 1 or sched == 2 or sched == NN_SCHED_MULTI_STEP_W) and not (cfg.gamma > 0.0):
        raise Error("model fit: the schedule's gamma must be positive")
    if cfg.patience < 0:
        raise Error("model fit: n_iter_no_change must be >= 0 (0 trains every epoch)")
    nn_optim_admit(opt, cfg.flags, cfg.f1, cfg.f2, cfg.eps, cfg.wd, cfg.f7, sched, cfg.sched_args)
    # param_groups (the groups' words resolved against the program's tensors by `_program`): one run of parameter
    # words a maximal stretch of tensors of one group, with the group's words
    if len(slot[].groups) > 0:
        _wide_runs_into(slot, plan, cfg)
    return cfg^


comptime NN_SCHED_MULTI_STEP_W = 3  # autograd/nn_optim.mojo NN_SCHED_MULTI_STEP


def _wide_held(slot: _SlotP, mut cfg: WideConfig, n_params: Int, in_session: Bool):
    """The held training state a wide step continues (the float32 step's rule: this model's and this optimizer's):
    cfg's given_params / given_moments, epoch, step and nadam product; the parameters alone otherwise (or none: a
    fresh init). lane audit-wide: in a training session the parameters and buffers are its ranges (the same rule on
    the training-state words decides whether the buffers continue); nothing is copied here (the step reads the
    session, or the slot's arrays lent to it: `_wide_step`; each was copied into the call's state before)."""
    var item = wide_item(slot[].wide)
    if not (in_session or (slot[].has_params and len(slot[].w_params) == n_params * item)):
        return
    cfg.given_params = True
    ref held = slot[].fit_state
    if (len(held) == FIT_STATE_WORDS and held[FS_VALID] == 1 and Int(held[FS_OPT]) == cfg.opt
            and Int(held[FS_NPARAMS]) == n_params and (in_session or len(slot[].w_moment) == n_params * item)):
        cfg.given_moments = True
        cfg.start_epoch = Int(held[FS_EPOCH])
        cfg.start_step = Int(held[FS_STEP])
        cfg.mu_prod = bitcast[DType.float64](held[FS_MU])
        if cfg.mu_prod == 0.0:
            cfg.mu_prod = 1.0


def _wide_lengths_flat(a: SeqArray, n: Int, plan: WidePlan, name: String) raises -> List[Int32]:
    """A step's lengths (any rank, n values: train_steps' are (steps, batch)), `_wide_lengths`' checks."""
    var out = List[Int32]()
    if not a.given():
        return out^
    if a.count() != n:
        raise Error("ValueError: " + name + " must be a vector of one length per sample (" + String(n) + ")")
    var f = List[Float32]()
    seq_array_f32_into(a, f, name)
    var T = plan.spec.sample.d[0] if plan.spec.sample.ndim >= 1 else 1
    out = List[Int32](length=n, fill=0)
    for r in range(n):  # admission: the lengths vector's one cast (n words, the door's)
        var v = f[r]
        if not (v >= Float32(1) and v <= Float32(T)) or Float32(Int(v)) != v:
            raise Error("ValueError: " + name + " must be whole numbers from 1 to the sequence length " + String(T))
        out[r] = Int32(Int(v))
    return out^


def _wide_bytes(values: List[Float64], dtype: Int) -> List[UInt8]:
    """Host float64 words (losses) as the model's dtype's bytes (one rounding each)."""
    var out = List[UInt8](length=len(values) * wide_item(dtype), fill=0)
    seq_wide_convert(Int(values.unsafe_ptr()), WIDE_F64, Int(out.unsafe_ptr()), dtype, len(values))
    _ = values.unsafe_ptr()
    return out^


def _wide_step(slot: _SlotP, call: _CallP, part: Int, stacked: Bool) raises:
    """train_step / train_steps / loss_and_grads / apply_gradients / evaluate of a float64 / float16 model (lane
    seq-dtypes2): `_step`'s admissions in its order and words, then sequence/seq_wide.mojo `seq_wide_step`. Arrays
    cross in the model's dtype: the gradient in and out, the losses. lane audit-wide: the parameters and optimizer
    buffers stay on the column between calls in the model's training session (the float32 model's rule; each call
    uploaded and read back all four before), the call uploads its batch and reads back its losses (and
    loss_and_grads' gradient)."""
    var who = _step_name(part, stacked)
    if len(slot[].desc.layers) == 0:
        raise Error("ValueError: add at least one layer before " + who)
    if len(slot[].compiled) == 0:
        raise Error("ValueError: call configure before " + who)
    var apply = part == STEP_PART_APPLY
    var evaluate = part == STEP_PART_EVAL
    var has_params = slot[].has_params
    if apply and not has_params:
        raise Error("ValueError: call fit, train_step or load_state_dict before apply_gradients")
    if evaluate and not has_params:
        raise Error("ValueError: call fit, train_step or load_state_dict before evaluate")
    var xa = seq_array(call, 0)
    var ya = seq_array(call, 1)
    var la = seq_array(call, 2)
    if seq_array(call, 3).given():
        raise _wide_refuse(slot, "target_lengths (the ctc loss)")
    # lane driver-gaps: a step's plan (devices, logical_shards) runs float32 models, as the fit's
    if part == STEP_PART_STEP and not seq_value_none(call, _SV_DEVICES):
        raise _wide_refuse(slot, "devices and logical_shards (the step's plan)")
    var steps = 1
    var batch = 0
    var n = 0
    var d: Int
    var x = CastIn.f32_c(0, 1, 1)
    var ranked = slot[].ranked
    var sample = List[Int]()
    if apply:
        d = slot[].n_features
        sample = slot[].sample.copy()
    else:
        if not xa.given():
            raise Error("TypeError: Sequential." + who + "() missing 1 required positional argument: 'X'")
        var dims = List[Int]()
        if stacked:
            if xa.rank < 3:
                raise Error("ValueError: Sequential.train_steps: X must have shape (steps, batch_size, n_features) or "
                    + "(steps, batch_size, ...)")
            if xa.column_major:
                raise Error("ValueError: X of 3 or more dimensions must be C-contiguous")
            if slot[].desc.time_major():
                # lane w640b: a stacked (steps, length, batch, ...) X has no one row stride: one call per step
                raise Error("ValueError: Sequential.train_steps takes batch-first steps (steps, batch_size, ...); this "
                    + "model's sequence layers have batch_first=False: call train_step once per (length, batch, ...) "
                    + "batch, or build the layers with batch_first=True")
            steps = xa.dim(0)
            batch = xa.dim(1)
            if steps < 1 or batch < 1:
                raise Error("ValueError: Sequential.train_steps: X must hold at least one batch of at least one row")
            var kind_size = seq_cast_kind(xa.dtype)
            n = steps * batch
            var cols = xa.count() // n
            x = CastIn(xa.data, kind_size[0], kind_size[1], n, cols, cols * kind_size[1], kind_size[1])
            dims.append(n)
            for k in range(2, xa.rank):  # small-loop(the input's sample rank)
                dims.append(xa.dim(k))
        else:
            if xa.rank < 2 or xa.rank > 8:
                raise Error("ValueError: X must have shape (n_samples, ...) with 2 to 8 dimensions")
            # lane w640b: a batch_first=False model's (length, batch, ...) X read transposed by its cast
            var xt_extents = List[Int64]()
            var xt = _x_block(slot, xa, xt_extents)
            x = seq_array_cast_in(xt, "X")
            n = x.rows
            batch = n
            seq_array_dims_into(xt, dims)
            _ = len(xt_extents)  # (read through xt's extents until here)
        d = x.cols
        ranked = seq_sample_shape(slot[].desc, dims, sample)
        if has_params and (d != slot[].n_features or ranked != slot[].ranked or sample != slot[].sample):
            raise Error("ValueError: X has a different feature count or sample shape from the model's parameters")
    _program(slot, 0 if ranked else d, sample, ranked)
    _wide_plan(slot)
    ref plan = slot[].w_plan
    var n_params = plan.NP
    var n_out = slot[].prog_outputs
    var cfg = _wide_cfg(slot)
    var loss = cfg.loss
    var seed = 0
    if not apply and seq_value_kind(call, 0) != SCHEMA_VALUE_NONE:
        seed = seq_value_int(call, 0, "seed", 0)
    cfg.seed = UInt64(seed)
    # lane audit-wide: the training session (sequence/seq_wide.mojo, the session store's module note): a held one is
    # found (its ranges are the parameters and buffers), else the parts that step open one; a session of another
    # parameter count (the model changed under it) settles first
    var in_session = False
    if slot[].w_session != 0:
        if slot[].w_session_n != n_params:
            _wide_settle(slot)
        else:
            in_session = True
    _wide_held(slot, cfg, n_params, in_session)
    if evaluate:
        cfg.given_moments = False
    # the targets: class indices (cross_entropy, nll, bce_with_logits) or dense rows of the outputs
    var y = CastIn.f32_c(0, 1, 1)
    if not apply:
        if not ya.given():
            raise Error("TypeError: Sequential." + who + "() missing 1 required positional argument: 'y'")
        var kind_size = seq_cast_kind(ya.dtype)
        if cfg.codes:
            var rank_ok = (ya.rank == 2) if stacked else (ya.rank == 1)
            if not rank_ok or ya.count() != n:
                raise Error("ValueError: y must hold one class index per input sample")
            y = CastIn(ya.data, kind_size[0], kind_size[1], n, 1, kind_size[1], kind_size[1])
        else:
            var cols = ya.count() // n if n > 0 else 0
            var yrank = ya.rank - 1 if stacked else ya.rank
            if yrank < 1 or yrank > 2:
                raise Error("ValueError: y must hold one target row per input sample")
            if cols != n_out:
                raise Error("ValueError: y has " + String(cols) + " outputs but the model has " + String(n_out))
            if ya.column_major and ya.rank == 2 and not stacked:
                y = seq_array_cast_in(ya, "y")
            else:
                y = CastIn(ya.data, kind_size[0], kind_size[1], n, cols, cols * kind_size[1], kind_size[1])
    var lens = _wide_lengths_flat(la, n, plan, "lengths") if not apply else List[Int32]()
    # apply_gradients' gradient: one value a parameter in params_ order, in the model's dtype
    var grads_in = 0
    if apply:
        var ga = seq_array(call, 0)
        if not ga.given() or ga.rank != 1 or ga.dim(0) != n_params:
            raise Error("ValueError: apply_gradients takes a vector of " + String(n_params)
                + " gradient values, one a parameter in params_ order")
        if ga.dtype != slot[].wide:
            raise Error("TypeError: a " + wide_dtype_name(slot[].wide) + " Sequential's apply_gradients takes "
                + wide_dtype_name(slot[].wide) + " gradients (its parameters' dtype)")
        grads_in = ga.data
    var asks = False  # lane w914: loss_and_grads(input_grad=True), asked inside its own branch (lane w927)
    var wpart = WIDE_PART_STEP
    if part == STEP_PART_GRADS:
        asks = _asks_input_grad(slot, call, part, xa)
        wpart = WIDE_PART_GRADS_X if asks else WIDE_PART_GRADS
    elif apply:
        wpart = WIDE_PART_APPLY
    elif evaluate:
        wpart = WIDE_PART_EVAL
    var grads_out = List[UInt8]()
    var losses = List[Float64]()
    # lane audit-wide: the session after every admission (a refusal leaves no pin and no half-opened session): a held
    # one pinned, or one opened by a part that steps (and by loss_and_grads of a model with parameters: a fresh
    # model's loss_and_grads keeps no initialisation a later train_step of another seed would continue), the slot's
    # arrays uploaded once. With no session (evaluate without one, a full store) the slot's arrays are LENT to the
    # call (swapped in and back: each was copied before).
    var owner = Int(slot)
    var stepping = wpart == WIDE_PART_STEP or apply
    var sess = 0
    var opened = False
    if in_session:
        sess = seq_wide_session_find(owner, slot[].w_session)
        if sess == 0:
            slot[].w_session = 0
            slot[].w_session_n = 0
            raise seq_wide_session_lost()
    elif stepping or (part == STEP_PART_GRADS and has_params):
        var whole = n_params * wide_item(slot[].wide)
        var zeros = List[UInt8]()
        var third = Int(slot[].w_third.unsafe_ptr())
        if cfg.given_moments and len(slot[].w_third) != whole:
            zeros = List[UInt8](length=whole, fill=0)  # a held state with no third buffer: it starts at 0
            third = Int(zeros.unsafe_ptr())
        var r = seq_wide_session_open(owner, n_params, slot[].wide,
                                      Int(slot[].w_params.unsafe_ptr()) if cfg.given_params else 0,
                                      Int(slot[].w_moment.unsafe_ptr()) if cfg.given_moments else 0,
                                      Int(slot[].w_variance.unsafe_ptr()) if cfg.given_moments else 0,
                                      third if cfg.given_moments else 0, plan.clip_words)
        _ = zeros.unsafe_ptr()
        _ = slot[].w_params.unsafe_ptr()
        if r[1] != 0:
            sess = r[1]
            opened = True
            slot[].w_session = r[0]
            slot[].w_session_n = n_params
            slot[].w_session_dirty = False
    var st = WideState()
    var lent = sess == 0 and cfg.given_params
    var lent_m = sess == 0 and cfg.given_moments
    if lent:
        swap(st.params, slot[].w_params)
    if lent_m:
        swap(st.moment, slot[].w_moment)
        swap(st.variance, slot[].w_variance)
        swap(st.third, slot[].w_third)
    try:
        seq_wide_step(slot[].wide, plan, cfg, wpart, x, y, lens, steps, batch, st, grads_in, grads_out, losses, 0,
                      sess)
    except error:
        if sess != 0:
            seq_wide_session_unpin(owner)
        if opened:
            seq_wide_session_drop(owner)  # the slot's arrays are still the truth: nothing ran on the new session
            slot[].w_session = 0
            slot[].w_session_n = 0
        if lent:
            swap(st.params, slot[].w_params)
        if lent_m:
            swap(st.moment, slot[].w_moment)
            swap(st.variance, slot[].w_variance)
            swap(st.third, slot[].w_third)
        raise error^
    if sess != 0:
        seq_wide_session_unpin(owner)
        if stepping or part == STEP_PART_GRADS:
            slot[].w_session_dirty = True  # its words differ from the slot's arrays now (loss_and_grads: batch_norm)
    if not stepping:
        # evaluate / loss_and_grads read the lent arrays and wrote nothing into them
        if lent:
            swap(st.params, slot[].w_params)
        if lent_m:
            swap(st.moment, slot[].w_moment)
            swap(st.variance, slot[].w_variance)
            swap(st.third, slot[].w_third)
    _ = lens.unsafe_ptr()
    if evaluate:
        call[].value = losses[0]
        return
    if stepping:
        # PACK: the fields a step writes (the float32 step's), the held state continued
        var state = List[Int64](length=FIT_STATE_WORDS, fill=0)
        state[FS_VALID] = 1
        state[FS_EPOCH] = Int64(cfg.start_epoch)
        state[FS_STEP] = Int64(st.steps)
        state[FS_OPT] = Int64(cfg.opt)
        state[FS_NPARAMS] = Int64(n_params)
        state[FS_SEED_LO] = Int64(seed & 0xFFFFFFFF)
        state[FS_SEED_HI] = Int64((seed >> 32) & 0xFFFFFFFF)
        state[FS_MU] = bitcast[DType.int64](st.mu_prod)
        if not cfg.given_moments:
            slot[].n_iter = 0
            slot[].curve = List[Float32]()
            slot[].w_curve = List[Float64]()
            _bn_restart(slot, cfg.given_params)  # lane w677: num_batches_tracked of the new training state
        if sess == 0:
            # the read-back buffers into the slot (an owned field leaves its aggregate by swap)
            swap(slot[].w_params, st.params)
            swap(slot[].w_moment, st.moment)
            swap(slot[].w_variance, st.variance)
            swap(slot[].w_third, st.third)
        slot[].fit_state = state^
        slot[].has_params = True
        slot[].token = seq_resident_token()
        slot[].n_features = d
        slot[].sample = sample^
        slot[].ranked = ranked
        slot[].n_outputs = n_out
        slot[].fit_loss = loss
        slot[].target = (2 if loss == SEQ_LOSS_BCE_WITH_LOGITS else 1) if cfg.codes else 0
        slot[].imported = False
        slot[].fitted = True
        if not cfg.given_moments:
            slot[].batch = batch
            slot[].shuffle = False
        if cfg.codes:
            # the class indices are positions in classes_: kept when it has the model's class count, else 0 .. C - 1
            var count = n_out if loss != SEQ_LOSS_BCE_WITH_LOGITS else 2
            if slot[].class_count != count:
                var labels = List[UInt8](length=8 * count, fill=0)
                var lp = _I64P(unsafe_from_address=Int(labels.unsafe_ptr()))
                for k in range(count):  # small-loop(classes: the class labels, PACK)
                    lp[unsafe_offset=k] = Int64(k)
                slot[].classes = labels^
                slot[].class_dtype = MEMBER_I64
                slot[].class_count = count
            slot[].y_1d = False
        slot[].scalars = [Float64(slot[].n_iter), Float64(d), Float64(n_out), Float64(slot[].class_count),
                          Float64(slot[].epochs_run), Float64(slot[].best_epoch)]
    # lane w677a: num_batches_tracked's forwards the batch counter does not count, as `_step` (one Int write a call)
    if part == STEP_PART_GRADS:
        slot[].bn_shift += 1
    elif apply:
        slot[].bn_shift -= 1
    if apply:
        return
    if stacked:
        seq_result_append(call, ResultArray(String("losses"), slot[].wide, 1, steps, 0, _wide_bytes(losses, slot[].wide)))
        return
    call[].value = losses[0]
    if part == STEP_PART_GRADS:
        if asks:
            var field = _input_grad_field(xa, slot[].wide, n_params * wide_item(slot[].wide), grads_out)
            seq_result_append(call, ResultArray(String("grads"), slot[].wide, 1, n_params, 0, grads_out^))
            seq_result_append(call, field^)
            return
        seq_result_append(call, ResultArray(String("grads"), slot[].wide, 1, n_params, 0, grads_out^))


def _wide_forward(slot: _SlotP, call: _CallP) raises:
    """forward(X, lengths) of a float64 / float16 model: `_forward_train`'s admissions, the training-mode output
    (dropout at the held step and seed, batch_norm's batch statistics, nothing written back), or after eval() the
    inference output, in the model's dtype."""
    var bare = _forward_bare(slot)
    var xg = seq_array(call, 0)
    if xg.rank < 2 or xg.rank > 8:
        raise Error("ValueError: X must have shape (n_samples, ...) with 2 to 8 dimensions")
    # lane w640b: a batch_first=False model's (length, batch, ...) X read transposed by its cast (`_x_block`)
    var xa_extents = List[Int64]()
    var xa = _x_block(slot, xg, xa_extents)
    var x = seq_array_cast_in(xa, "X")
    seq_array_dims_into(xa, slot[].s_dims)
    _ = len(xa_extents)  # (xa's extents read until here)
    if bare:
        _bare_program(slot, x.cols)
    else:
        _sample_check(slot, slot[].s_dims)
        if x.cols != slot[].n_features:
            raise Error("ValueError: X has a different feature count from the model")
        _fitted_program(slot)
    var rows = x.rows
    _wide_plan(slot)
    ref plan = slot[].w_plan
    var n_out = slot[].prog_outputs
    var cfg = WideConfig()
    cfg.given_params = True
    if len(slot[].fit_state) == FIT_STATE_WORDS and slot[].fit_state[FS_VALID] == 1:
        cfg.seed = (UInt64(Int(slot[].fit_state[FS_SEED_HI])) << 32) | UInt64(Int(slot[].fit_state[FS_SEED_LO]))
        cfg.start_step = Int(slot[].fit_state[FS_STEP])
    var st = WideState()
    var lens = _wide_lengths(call[].route, seq_array(call, 1), rows, plan, "lengths")
    var out = List[UInt8](length=rows * n_out * wide_item(slot[].wide), fill=0)
    var g = List[UInt8]()
    var losses = List[Float64]()
    # lane audit-wide: a model without batch_norm writes nothing in a training forward: it reads the parameters in
    # the model's session in place (held, or opened with the slot's words); a batch_norm model's training forward
    # updates its running statistics, which forward never keeps: it settles the session and runs on the slot's
    # parameters, LENT to the call (swapped in and back; they were copied before)
    # lane w716a: eval() is read here as the float32 model's forward reads it (the training output was answered
    # whatever the mode): the predict's inference pass, which writes nothing
    var training = slot[].training
    var writes = False
    for i in range(plan.n):  # driver-loop: over layers (model structure)
        if plan.kinds[i] == LAYER_BATCH_NORM:
            writes = training
    var sess = 0
    if writes:
        _wide_settle(slot)
    else:
        sess = _wide_session_ensure(slot, plan.NP)
    if sess == 0:
        swap(st.params, slot[].w_params)
    var out_at = Int(out.unsafe_ptr())
    try:
        if training:
            seq_wide_step(slot[].wide, plan, cfg, WIDE_PART_FORWARD, x, x, lens, 1, rows, st, 0, g, losses, out_at,
                          sess)
        else:
            seq_wide_predict(slot[].wide, plan, st.params, x, WIDE_OUT_RAW, List[UInt8](), 0, out_at, lens, sess)
    except error:
        if sess != 0:
            seq_wide_session_unpin(Int(slot))
        else:
            swap(st.params, slot[].w_params)
        raise error^
    if sess != 0:
        seq_wide_session_unpin(Int(slot))
    else:
        swap(st.params, slot[].w_params)
    _ = lens.unsafe_ptr()
    var shape: List[Int] = [rows, n_out]
    seq_result_append(call, seq_result_shaped(String("output"), slot[].wide, shape, out^))


def _wide_export_index(slot: _SlotP, call: _CallP, mut exported: List[Float32], mut shapes: List[Int]) raises -> Int:
    """The float32 export's layout map of a wide model's parameters: the export (MODEL_EXPORT_PARAMS, PyTorch's layouts)
    of the index vector 0 .. n - 1 (exact in float32 below 2^24), so word j of the export names the parameter that
    goes there; the wide words are then gathered in the model's dtype with no float32 round trip. Returns the tensor
    count (`_export_once`'s)."""
    var item = wide_item(slot[].wide)
    var n = len(slot[].w_params) // item
    if n >= 16777216:
        raise _wide_refuse(slot, "state_dict of a model of 2^24 or more parameters")
    var idx = List[Float32](length=n, fill=0.0)
    for k in range(n):  # PACK: the layout map's index words (one per parameter, once a call)
        idx[k] = Float32(k)
    swap(slot[].params, idx)
    exported = List[Float32](length=n, fill=0.0)
    var count = 0
    try:
        count = _export_once(slot, call, Int(exported.unsafe_ptr()), shapes, False)
        if count < 0:
            shapes = List[Int](length=-count, fill=0)
            count = _export_once(slot, call, Int(exported.unsafe_ptr()), shapes, False)
    except error:
        swap(slot[].params, idx)
        raise error^
    swap(slot[].params, idx)
    if count < 0:
        raise Error("RuntimeError: Sequential state_dict shape result is still too small")
    return count


def _wide_state_dict(slot: _SlotP, call: _CallP) raises:
    """state_dict / parameters / named_parameters of a float64 / float16 model: `_state_dict`'s names, shapes and
    PyTorch layouts (the float32 export's layout map, `_wide_export_index`), the tensors in the model's dtype;
    parameters / named_parameters take torch's arguments as `_state_dict` does (`_params_form`)."""
    var form = _params_form(call)
    if form[0]:
        return  # recurse=False: a Sequential holds no parameter of its own (torch yields none)
    if _no_tensors(slot):
        return  # (as `_state_dict`: no entries)
    # lane w677 (S6): the float32 model's plan, its keys, order and shapes; before a fit the initial parameters
    # (`_state_program`), converted once into the dtype as the wide fit starts from them (seq_wide.mojo _init_params)
    var initial = _state_program(slot, "state_dict")
    var spec = parse_model(slot[].prog, model_float_words(slot[].prog_scal))
    var lead = String("") if form[1].byte_length() == 0 else form[1] + "."
    var plan = _key_plan(slot, spec, lead, Dict[Int, String]())
    var item = wide_item(slot[].wide)
    var exported = List[Float32]()
    if initial:
        exported = List[Float32](length=max(spec.n_params, 1), fill=0.0)
        _export_all(slot, call, Int(exported.unsafe_ptr()), True)
    else:
        var shapes = List[Int](length=4 * len(slot[].desc.layers) * _EXPORT_SHAPE_WORDS + 8, fill=0)
        _ = _wide_export_index(slot, call, exported, shapes)
    var src = Int(slot[].w_params.unsafe_ptr())
    var params_only = call[].block == _Q_PARAMETERS or call[].block == _Q_NAMED_PARAMETERS
    for t in range(len(plan)):  # driver-loop: over the model's state_dict entries
        ref entry = plan[t]
        if params_only and _is_buffer(entry):
            continue
        if entry.slot == _SLOT_TRACKED:
            seq_result_append(call, _tracked_field(entry.name.copy(), _tracked(slot, entry.layer)))
            continue
        var size = entry.size()
        var bytes = List[UInt8](length=max(item * size, 1), fill=0)
        if initial:
            var words = _entry_words(spec, entry, Int(exported.unsafe_ptr()), 4)
            seq_wide_convert(Int(words.unsafe_ptr()), MEMBER_F32, Int(bytes.unsafe_ptr()), slot[].wide, size)
            _ = len(words)  # read through its address
        elif entry.part == _PART_WHOLE:
            # PACK: the tensor's words gathered by the layout map (one copy, as the float32 export's), across the
            # host's workers (lane audit-wide: a serial per-word copy before)
            seq_wide_gather(Int(bytes.unsafe_ptr()), src, Int(exported.unsafe_ptr()), entry.at, size, item)
        else:
            var index = _part_index(spec, entry, exported)
            seq_wide_gather(Int(bytes.unsafe_ptr()), src, Int(index.unsafe_ptr()), 0, size, item)
            _ = index.unsafe_ptr()
        seq_result_append(call, seq_result_shaped(entry.name.copy(), slot[].wide, entry.dims, bytes^))
    _ = exported.unsafe_ptr()
    _ = slot[].w_params.unsafe_ptr()


def _part_index(spec: ModelSpec, entry: _Key, exported: List[Float32]) -> List[Float32]:
    """The layout map of a cross attention's projection (lane w677): the parameter index of each of its words in
    PyTorch's order, from the float32 export's map of the index vector (`_wide_export_index`). Once per projection."""
    var picks = _part_words(spec, entry)
    var index = List[Float32](capacity=len(picks))
    for j in range(len(picks)):  # PACK: a projection's map words (once a call)
        index.append(exported[entry.at + picks[j]])
    return index^


def _parameter_dtype_name(dtype: Int) -> String:
    return String("float32") if dtype == MEMBER_F32 else wide_dtype_name(dtype)


def _load_to(slot: _SlotP, call: _CallP) raises -> Int:
    """The dtype a load leaves the model in (lane w1415): its own, or with assign=True that of the tensors given, as
    PyTorch's assign puts them in the parameters' place. A model has one dtype, so the float tensors must share one;
    num_batches_tracked's integers have no part. Once per load_state_dict call."""
    if seq_value_none(call, _LV_ASSIGN) or not seq_value_truthy(call, _LV_ASSIGN):
        return slot[].wide
    var found = -1
    var count = call[].array_count
    var ck = StCheckpoint()
    var path_given = seq_value_kind(call, _LV_STATE) == SCHEMA_VALUE_TEXT
    if path_given:
        ck = st_checkpoint_open(seq_value_text(call, _LV_STATE, "state_dict"))
        st_checkpoint_index(ck)
        count = len(ck.names)
    for k in range(count):  # driver-loop: over the given tensors (once per load)
        var dtype: Int
        if path_given:
            ref spelled = ck.files[ck.where_file[k]].infos[ck.where_info[k]].dtype
            dtype = MEMBER_F32 if spelled == "F32" else (WIDE_F64 if spelled == "F64" else (
                WIDE_F16 if spelled == "F16" else (SEQ_DTYPE_BF16 if spelled == "BF16" else -1)))
        else:
            dtype = seq_array(call, k).dtype
        if dtype == SEQ_DTYPE_BF16:
            raise Error("TypeError: load_state_dict(assign=True): a model's parameters are float32, float64 or float16, "
                + "not bfloat16 (assign=False converts the tensors)")
        if dtype != MEMBER_F32 and dtype != WIDE_F64 and dtype != WIDE_F16:
            continue
        if found >= 0 and dtype != found:
            raise Error("TypeError: load_state_dict(assign=True): the tensors are " + _parameter_dtype_name(found) + " and "
                + _parameter_dtype_name(dtype) + ", and a model has one dtype (assign=False converts them)")
        found = dtype
    if path_given:
        st_checkpoint_close(ck)
    if found >= 0 and found != slot[].wide and slot[].session_token != 0:
        _session_end(slot, _entry(call), False)  # settled by the caller, as `_to`'s: the device copy is the slot's already
    return found if found >= 0 else slot[].wide


def _wide_load_state_dict(slot: _SlotP, call: _CallP, target: Int) raises:
    """load_state_dict of a float64 / float16 model, or of a model that assign=True leaves in another dtype, `target` (lane
    w1415; float32 too: the words `_load_state_dict` read, which are the float32 tensors' own): `_load_state_dict` (its names, strictness, shapes and the sample
    it sizes the model for, its words), then the parameters in the model's dtype: from a mapping of tensors, every
    word is the tensor's own value converted once (the float32 export's layout map places it), the tensors named as
    `_load_state_dict` names them (prefix and names included: lane audit-wide, a prefixed or renamed mapping took the
    float32 import's words before, so a float64 tensor was rounded through float32); from a safetensors file the
    float32 words the import read, converted once (exact: the reader admits float16, bfloat16 and float32 tensors)."""
    var source = slot[].wide
    if slot[].has_params and len(slot[].w_params) > 0:
        # lane w677: the model's own values (a key the source does not give keeps them) as the float32 load reads
        # them, converted once (float64 rounded; the given tensors are placed exactly below)
        var held = len(slot[].w_params) // wide_item(source)
        var p32 = List[Float32](length=held, fill=0.0)
        seq_wide_convert(Int(slot[].w_params.unsafe_ptr()), source, Int(p32.unsafe_ptr()), MEMBER_F32, held)
        slot[].params = p32^
    var loaded = _load_state_dict(slot, call)
    if len(loaded.plan) == 0:
        return  # lane w716a: a model without parameters: nothing was loaded
    if target != source:
        # lane w1415: the load is made; what was kept for the other dtype goes, as `_wide_convert` drops it
        slot[].wide = target
        slot[].moment = List[Float32]()
        slot[].variance = List[Float32]()
        slot[].third = List[Float32]()
        slot[].w_grads = List[UInt8]()
        slot[].w_plan_ok = False
        slot[].w_cfg_ok = False
    if target == MEMBER_F32:
        slot[].w_params = List[UInt8]()
        slot[].w_moment = List[UInt8]()
        slot[].w_variance = List[UInt8]()
        slot[].w_third = List[UInt8]()
        slot[].w_curve = List[Float64]()
        return
    var item = wide_item(target)
    var n = len(slot[].params)
    var bytes = List[UInt8](length=n * item, fill=0)
    seq_wide_convert(Int(slot[].params.unsafe_ptr()), MEMBER_F32, Int(bytes.unsafe_ptr()), target, n)
    slot[].w_params = bytes^
    if seq_value_kind(call, _LV_STATE) != SCHEMA_VALUE_TEXT:
        var spec = parse_model(slot[].prog, model_float_words(slot[].prog_scal))
        var exported = List[Float32]()
        var shapes = List[Int](length=4 * len(slot[].desc.layers) * _EXPORT_SHAPE_WORDS + 8, fill=0)
        _ = _wide_export_index(slot, call, exported, shapes)
        var dst = Int(slot[].w_params.unsafe_ptr())
        var index = Int(exported.unsafe_ptr())
        for t in range(len(loaded.plan)):  # driver-loop: over the model's state_dict entries (once per load)
            ref entry = loaded.plan[t]
            if entry.slot == _SLOT_TRACKED or loaded.given[t] < 0:
                continue
            var a = seq_array(call, loaded.given[t])
            var size = entry.size()
            var kind: Int
            if a.dtype == MEMBER_F64:
                kind = WIDE_SRC_F64
            elif a.dtype == MEMBER_F32:
                kind = WIDE_SRC_F32
            elif a.dtype == SEQ_DTYPE_F16:
                kind = WIDE_SRC_F16
            elif a.dtype == SEQ_DTYPE_BF16:
                kind = WIDE_SRC_BF16
            else:
                raise Error("TypeError: a weight must be a float16, bfloat16, float32 or float64 array")
            # admission: the tensor's words, each converted once into its place, across the host's workers
            if entry.part == _PART_WHOLE:
                seq_wide_place(dst, target, a.data, kind, index, entry.at, size)
            else:
                var part_map = _part_index(spec, entry, exported)
                seq_wide_place(dst, target, a.data, kind, Int(part_map.unsafe_ptr()), 0, size)
                _ = part_map.unsafe_ptr()
        _ = exported.unsafe_ptr()
        _ = slot[].w_params.unsafe_ptr()
    slot[].params = List[Float32]()
    slot[].w_moment = List[UInt8]()
    slot[].w_variance = List[UInt8]()
    slot[].w_third = List[UInt8]()
    slot[].w_curve = List[Float64]()
    slot[].wide = target


def _wide_predict(slot: _SlotP, call: _CallP, proba: Bool) raises:
    """predict / predict_proba of a float64 / float16 model: `_predict`'s refusals in its order, then
    sequence/seq_wide.mojo `seq_wide_predict` into the caller's buffer (the model's dtype; a classifier's labels in
    classes_' dtype)."""
    var o = _options(call)
    if o[1] > 0 and _F64P(unsafe_from_address=o[0])[unsafe_offset=0] != 0.0 and slot[].wide == WIDE_F64:
        raise Error("ValueError: predict(dtype='float16') is a float32 model's float16 autocast; this model is "
            + "float64 and predicts in float64 (call .to(dtype='float16') for a float16 model)")
    var loss = slot[].fit_loss if slot[].has_params else -1
    var transform = WIDE_OUT_RAW
    var width = slot[].n_outputs
    var labels = False
    if proba:
        # lane w703e: nll and bce_with_logits refused before, in words that said they were served
        if loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_NLL:
            transform = WIDE_OUT_PROBA
        elif loss == SEQ_LOSS_BCE_WITH_LOGITS:
            transform = WIDE_OUT_PROBA2
            width = 2
        else:
            raise Error("ValueError: predict_proba needs a model fitted with cross_entropy, nll or bce_with_logits")
    elif _classifying(loss):
        transform = WIDE_OUT_LABELS
        width = 1
        labels = True
    if not slot[].has_params:
        raise _not_fitted(slot)
    ref x = call[].x
    _dims_into(x, slot[].s_dims)
    _sample_check(slot, slot[].s_dims)
    if x.cols != slot[].n_features:
        raise Error("ValueError: X has a different feature count from the fitted model")
    var n = x.rows
    ref dst = call[].dst
    if dst.rows != n or (dst.cols != width and not (labels and dst.cols == 1)):
        raise Error("ValueError: the Sequential output buffer holds " + String(width) + " values per row of X")
    if seq_array(call, 1).given():
        raise Error("ValueError: Sequential(dtype='" + wide_dtype_name(slot[].wide) + "').predict: graph "
            + "is available for float32 models (call .to(dtype='float32') first)")
    var item = 0
    if labels:
        if (dst.dtype & 255) != slot[].class_dtype and dst.data >= 0:  # (a hand-off slot: float labels, `_float_labels`)
            raise Error("TypeError: a Sequential classifier writes its labels in the dtype of classes_ (code "
                + String(slot[].class_dtype) + ")")
        item = member_dtype_bytes(slot[].class_dtype)
    elif (dst.dtype & 255) != slot[].wide and not (dst.data < 0 and slot[].wide == WIDE_F64):
        # (a hand-off dst, lane w1041: a float64 model's values rounded once to float32 there)
        raise Error("TypeError: a " + wide_dtype_name(slot[].wide) + " Sequential writes "
            + wide_dtype_name(slot[].wide) + " outputs")
    _fitted_program(slot)
    _wide_plan(slot)
    ref plan = slot[].w_plan
    # lane seq-dtypes2: the rows' lengths (the recurrent cells' packed steps, the attention's key padding)
    var lens = _wide_lengths(call[].route, seq_array(call, 0), n, plan, "lengths")
    # lane audit-wide: the parameters stay on the column between predicts (the model's session, read in place: the
    # float32 model's resident block's rule); every predict uploaded params_ before
    var sess = _wide_session_ensure(slot, plan.NP)
    try:
        seq_wide_predict(slot[].wide, plan, slot[].w_params, _cast_in(x, "X"), transform, slot[].classes, item,
                         dst.data, lens, sess)
    except error:
        if sess != 0:
            seq_wide_session_unpin(Int(slot))
        raise error^
    if sess != 0:
        seq_wide_session_unpin(Int(slot))
    _ = slot[].w_params.unsafe_ptr()
    _ = lens.unsafe_ptr()


def _wide_outputs(slot: _SlotP, call: _CallP) raises:
    """OUTPUTS of a float64 / float16 model: `_outputs`, the outputs in the model's dtype (labels keep classes_')."""
    _outputs(slot, call)
    var asked = call[].flags & 255
    if asked == MEMBER_OP_PREDICT_PROBA or (asked == MEMBER_OP_PREDICT and not _classifying(slot[].fit_loss)):
        call[].out_dtype = slot[].wide


def _wide_export(slot: _SlotP, call: _CallP) raises:
    """EXPORT of a float64 / float16 model: params_, optimizer_m_ and optimizer_v_ in the model's dtype, loss_curve_
    in float64; every other block as `_export`."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0 and block >= 0 and block < _BLOCKS:
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    var wide_block = block == _BLOCK_PARAMS or block == _BLOCK_M or block == _BLOCK_V or block == _BLOCK_CURVE
    if not wide_block or not slot[].has_params:
        _export(slot, call)
        return
    var item = wide_item(slot[].wide)
    if block == _BLOCK_PARAMS:
        call[].dst = MemberMatrix(Int(slot[].w_params.unsafe_ptr()), 1, len(slot[].w_params) // item, slot[].wide)
    elif block == _BLOCK_M:
        call[].dst = MemberMatrix(Int(slot[].w_moment.unsafe_ptr()), 1, len(slot[].w_moment) // item, slot[].wide)
    elif block == _BLOCK_V:
        call[].dst = MemberMatrix(Int(slot[].w_variance.unsafe_ptr()), 1, len(slot[].w_variance) // item,
                                  slot[].wide)
    else:
        call[].dst = MemberMatrix(Int(slot[].w_curve.unsafe_ptr()), 1, len(slot[].w_curve), MEMBER_F64)
    call[].block = block
    call[].out_cols = _BLOCKS


def _predict_from(slot: _SlotP, call: _CallP, proba: Bool, wide: Bool) raises:
    """predict / predict_proba of the caller's rows, or of a hand-off slot (lane w833; `MemberHanded` in the ABI entry
    left its word): the image's member store takes the slot's words (XP_DEV_ADOPT) and the model entry reads them there
    by `-(slot + 1)`; the slot is freed after the answer came down. One compare for host rows."""
    var x = call[].x
    if x.data >= 0:
        if wide:
            _wide_predict(slot, call, proba)
        else:
            _predict(slot, call, proba)
        return
    var store = call[].route.fifth
    var taken = xp_transport_call(store, XP_DEV_ADOPT, List[Int](), [fold_x_slot(x.data), x.rows * x.cols])
    call[].x.data = fold_x_word(taken)
    try:
        if wide:
            _wide_predict(slot, call, proba)
        else:
            _predict(slot, call, proba)
    finally:
        call[].x = x
        arena_cache_free(store, taken)


def _fit_from(slot: _SlotP, call: _CallP) raises:
    """fit of the caller's arrays, or of an X, and a y beside it, in hand-off slots, taken as `_predict_from` takes its
    X: the fit's one upload of each is then one copy on the device, or for labels their one encoding there
    (sequence/model_device_dispatch.mojo; autograd/cast_ops.mojo `CastIn.there`). A fit on several devices copies both to
    its first device and from there to each other, device to device (lane w1183; sequence/model_plan_device.mojo), and
    ctc's label sequences are packed and checked there. One compare for host rows."""
    var x = call[].x
    var y = call[].y
    if x.data >= 0:
        _fit(slot, call)
        return
    var store = call[].route.fifth
    var taken = List[Int]()
    try:
        taken.append(xp_transport_call(store, XP_DEV_ADOPT, List[Int](), [fold_x_slot(x.data), x.rows * x.cols]))
        call[].x.data = fold_x_word(taken[0])
        if y.data < 0:
            taken.append(xp_transport_call(store, XP_DEV_ADOPT, List[Int](), [fold_x_slot(y.data), y.rows * y.cols]))
            call[].y.data = fold_x_word(taken[1])
        _fit(slot, call)
    finally:
        call[].x = x
        call[].y = y
        for j in range(len(taken)):  # small-loop(two slots at most)
            arena_cache_free(store, taken[j])


def _wide_operation(slot: _SlotP, call: _CallP, operation: Int) raises:
    """A member operation of a float64 / float16 model. lane audit-wide: fit, export (params_ and the optimizer
    buffers are read from the slot) and import settle the wide training session first; predict and predict_proba
    read it in place; outputs reads neither."""
    if operation == MEMBER_OP_FIT or operation == MEMBER_OP_EXPORT or operation == MEMBER_OP_IMPORT:
        _wide_settle(slot)
    if operation == MEMBER_OP_FIT:
        _wide_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA:
        _predict_from(slot, call, operation == MEMBER_OP_PREDICT_PROBA, True)
    elif operation == MEMBER_OP_OUTPUTS:
        _wide_outputs(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _wide_export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_NAME, operation)


def _wide_back(slot: _SlotP, dtype: Int):
    """The wide model's float32 lists emptied again after its checkpoint was built from their float32 rounding."""
    slot[].params = List[Float32]()
    slot[].moment = List[Float32]()
    slot[].variance = List[Float32]()
    slot[].third = List[Float32]()
    slot[].wide = dtype


def _wide_checkpoint(slot: _SlotP, export: Bool) raises -> Checkpoint:
    """The checkpoint of a float64 / float16 model: the float32 builder over the parameters (and optimizer buffers)
    rounded to float32 once, so the file is a float32 checkpoint as well, then the wide record with the model's own
    words (autograd/model_checkpoint.mojo SEQ_WIDE_MARK). Once per save. lane audit-wide: the third optimizer buffer
    (centered RMSprop's) too, in both parts: the float32 builder refused a wide centered-RMSprop model's save before
    ("has no optimizer_w_"), and the record did not keep it (a resume after a load restarted it at 0)."""
    var dtype = slot[].wide
    var item = wide_item(dtype)
    var n = len(slot[].w_params) // item
    var p32 = List[Float32](length=n, fill=0.0)
    seq_wide_convert(Int(slot[].w_params.unsafe_ptr()), dtype, Int(p32.unsafe_ptr()), MEMBER_F32, n)
    var m32 = List[Float32](length=n, fill=0.0)
    var v32 = List[Float32](length=n, fill=0.0)
    var t32 = List[Float32]()
    if len(slot[].w_moment) == len(slot[].w_params) and len(slot[].w_variance) == len(slot[].w_params):
        seq_wide_convert(Int(slot[].w_moment.unsafe_ptr()), dtype, Int(m32.unsafe_ptr()), MEMBER_F32, n)
        seq_wide_convert(Int(slot[].w_variance.unsafe_ptr()), dtype, Int(v32.unsafe_ptr()), MEMBER_F32, n)
        if len(slot[].w_third) == len(slot[].w_params):
            t32 = List[Float32](length=n, fill=0.0)
            seq_wide_convert(Int(slot[].w_third.unsafe_ptr()), dtype, Int(t32.unsafe_ptr()), MEMBER_F32, n)
    slot[].params = p32^
    slot[].moment = m32^
    slot[].variance = v32^
    slot[].third = t32^
    slot[].wide = MEMBER_F32
    try:
        var ck = _checkpoint(slot, export)
        _wide_back(slot, dtype)
        # the record keeps the third buffer when the float32 part does (nn_opt_keeps_third: centered RMSprop)
        ref c = slot[].compiled
        var keeps3 = len(c) >= SEQ_COMPILE_WORDS and nn_opt_keeps_third(Int(c[SEQ_C_OPT]), Int(c[SEQ_C_FLAGS]))
        var none = List[UInt8]()
        if keeps3:
            model_checkpoint_wide_append(ck, dtype, slot[].w_params, slot[].w_moment, slot[].w_variance,
                                         slot[].w_curve, export, slot[].w_third)
        else:
            model_checkpoint_wide_append(ck, dtype, slot[].w_params, slot[].w_moment, slot[].w_variance,
                                         slot[].w_curve, export, none)
        return ck^
    except error:
        _wide_back(slot, dtype)
        raise error^


def _sequential_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS
        var direct = True
        var plain = True
        if call[].state != 0:
            var wide = _STORE.state(call[].state)[].wide
            direct = wide != WIDE_F16
            plain = wide == MEMBER_F32
        if call[].route.has_fifth and member_handoff_route(call[].route):
            # (lane w833: `_predict_from`; lane w1041: and the answer into a slot, but a float16 model's: a slot holds
            # float32 rows) and a float32 model's fit (`_fit_from`): a wide model's fit converts its X from host words
            return (_capabilities() | MEMBER_DEVICE_X_PREDICT | (MEMBER_DEVICE_DST_PREDICT if direct else 0)
                    | (MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT if plain else 0))
        return _capabilities()
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FREE:
        if slot[].session_token != 0:
            try:
                _session_end(slot, _entry(call), False)  # the device session's buffers go with the state
            except:
                pass
        if slot[].w_session != 0:
            seq_wide_session_drop(Int(slot))  # lane audit-wide: the wide session's arena goes with the state
        param_copy_forget(Int(slot))  # lane w600a: its parameters()' copies are nobody's once it is freed
        _release_state(call[].state, Int(slot))
        call[].state = 0
        return 0
    if operation == MEMBER_OP_TRANSFORM:
        if (call[].flags & MEMBER_VALUES_GIVEN) == 0 and call[].block == LIVE_QUERY:
            # lane w605: a bound optimizer's call settles only where it reads params_ (`_params_live`): its step
            # runs on the training session itself. One compare for every other layer method
            _params_live(slot, call)
            return 0
        if (call[].flags & MEMBER_VALUES_GIVEN) == 0:
            _settle(slot, _entry(call))
            if slot[].w_session != 0:
                _wide_settle(slot)  # lane audit-wide: a layer or compile change settles the wide session too
        _transform(slot, call)
        return 0
    if slot[].wide != MEMBER_F32:
        # lane seq-dtypes: a float64 / float16 model (one Int compare a call for every model; it holds no session)
        _wide_operation(slot, call, operation)
        return 0
    _settle(slot, _entry(call))
    if operation == MEMBER_OP_FIT:
        _fit_from(slot, call)
    elif operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA:
        _predict_from(slot, call, operation == MEMBER_OP_PREDICT_PROBA, False)
    elif operation == MEMBER_OP_OUTPUTS:
        _outputs(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_NAME, operation)
    return 0


def sequential_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of Sequential (family 63, schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var handed = MemberHanded(given, operation, "Sequential", False, True)  # (`_predict_from`, `_fit_from`)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            if left.given:
                var held = _STORE.state(given[].state)
                left.refuse(_NAME, operation == MEMBER_OP_PREDICT and held[].has_params
                            and _classifying(held[].fit_loss) and not _float_labels(held))
                left.open_slot(given)
            word = _sequential_member(operation, address)
        finally:
            left.close(given)
            handed.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# ---------------------------------------------------------------- the recipe's Sequential form (core/recipe_entry.mojo)

def _loss_name(code: Int) -> String:
    """The loss name of a compile words' loss code (bindings/mojolearn/_x_sequence_model.py _LOSS)."""
    var names: List[String] = [String("mse"), String("cross_entropy"), String("bce_with_logits"), String("huber"),
        String("token_cross_entropy"), String("l1"), String("smooth_l1"), String("nll"), String("kl_div"),
        String("ctc"), String("dice"), String("dice_ce"), String("bce"), String("poisson_nll"),
        String("soft_margin"), String("multilabel_soft_margin"), String("hinge_embedding"), String("multi_margin")]
    if code >= 0 and code < len(names):
        return names[code].copy()
    return String(code)


def sequential_recipe_into(state: Int, mut doc: JsonDoc, node: Int) raises:
    """The members `input_shape`, `description` and `options` of a recipe's {"sequential": ...} object (Python's
    `_sequential_spec`, bindings/mojolearn/_verify_recipe.py:378): the layer table as [code, a0, a1, f, [args]] rows
    and the compile options, keys in sorted order (json.dump(sort_keys=True)). Refused in Python's words for a model
    with no layers or not compiled. Once per recipe call."""
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(state))
    if len(slot[].desc.layers) == 0:
        raise Error("ValueError: Refused: this Sequential has no layers")
    if len(slot[].compiled) < SEQ_COMPILE_WORDS:
        raise Error("ValueError: Refused: this Sequential is not configured: call configure(...) before recipe(...)")
    ref c = slot[].compiled
    var description = json_add_array(doc)
    for k in range(len(slot[].desc.layers)):  # driver-loop: over the layers (model structure, once per recipe)
        ref l = slot[].desc.layers[k]
        var row = json_add_array(doc)
        json_push(doc, row, json_add_int(doc, l.code))
        json_push(doc, row, json_add_int(doc, l.a0))
        json_push(doc, row, json_add_int(doc, l.a1))
        json_push(doc, row, json_add_float(doc, l.f))
        var args = json_add_array(doc)
        for j in range(len(l.args)):  # small-loop(the six argument words)
            json_push(doc, args, json_add_int(doc, l.args[j]))
        json_push(doc, row, args)
        json_push(doc, description, row)
    var o = json_add_object(doc)
    # lane w600a (S2): compile's per-class weights (only when given; keys sorted, so first)
    var cw_start = SEQ_COMPILE_WORDS + (NN_AMP_WORDS if seq_compile_amp_at(c) >= 0 else 0)
    var cw = seq_compile_cw_words(c, cw_start)
    if cw > 0:
        var cwa = json_add_array(doc)
        for k in range(2, cw):  # small-loop(the classes' weights, once per recipe)
            json_push(doc, cwa, json_add_float(doc, c[cw_start + k]))
        json_put(doc, o, "class_weight", cwa)
    json_put(doc, o, "eps", json_add_float(doc, c[SEQ_C_EPS]))
    json_put(doc, o, "f1", json_add_float(doc, c[SEQ_C_F1]))
    json_put(doc, o, "f2", json_add_float(doc, c[SEQ_C_F2]))
    json_put(doc, o, "f7", json_add_float(doc, c[SEQ_C_F7]))
    json_put(doc, o, "flags", json_add_int(doc, Int(c[SEQ_C_FLAGS])))
    json_put(doc, o, "gamma", json_add_float(doc, c[SEQ_C_GAMMA]))
    json_put(doc, o, "huber_delta", json_add_float(doc, c[SEQ_C_SCALAR]))
    var loss = Int(c[SEQ_C_LOSS])
    json_put(doc, o, "loss", json_add_string(doc, _loss_name(loss)))
    if c[SEQ_C_LOSS_WORDS] != 0.0:
        var lw = json_add_array(doc)
        for k in range(NN_LOSS_WORDS - 1):  # small-loop(3: the loss words)
            json_push(doc, lw, json_add_int(doc, Int(c[SEQ_C_LOSS_WORDS + 1 + k])))
        json_put(doc, o, "loss_words", lw)
    json_put(doc, o, "lr", json_add_float(doc, c[SEQ_C_LR]))
    json_put(doc, o, "n_iter_no_change", json_add_int(doc, Int(c[SEQ_C_NO_CHANGE])))
    json_put(doc, o, "opt", json_add_int(doc, Int(c[SEQ_C_OPT])))
    json_put(doc, o, "reduction", json_add_int(doc, Int(c[SEQ_C_REDUCTION])))
    json_put(doc, o, "sched", json_add_int(doc, Int(c[SEQ_C_SCHED])))
    var sa = json_add_array(doc)
    for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
        json_push(doc, sa, json_add_float(doc, c[SEQ_C_SCHED_ARGS + k]))
    for k in range(2, seq_compile_ms_words(c, cw_start + cw)):  # small-loop(the milestones past the eighth)
        json_push(doc, sa, json_add_float(doc, c[cw_start + cw + k]))
    json_put(doc, o, "sched_args", sa)
    json_put(doc, o, "step_size", json_add_int(doc, Int(c[SEQ_C_STEP_SIZE])))
    json_put(doc, o, "tol", json_add_float(doc, c[SEQ_C_TOL]))
    if c[SEQ_C_TRAIN] != 0.0:
        var tw = json_add_array(doc)
        json_push(doc, tw, json_add_float(doc, c[SEQ_C_TRAIN + 1]))
        json_push(doc, tw, json_add_float(doc, c[SEQ_C_TRAIN + 2]))
        json_push(doc, tw, json_add_int(doc, Int(c[SEQ_C_TRAIN + 3])))
        json_put(doc, o, "train_words", tw)
    json_put(doc, o, "weight_decay", json_add_float(doc, c[SEQ_C_WD]))
    # lane w640b: a model whose sequence layers are batch_first=False records it (keys sorted: before "description");
    # a batch-first model's recipe has no such key (its bytes unchanged). One compare a recipe.
    if slot[].desc.time_major():
        json_put(doc, node, "batch_first", json_add_bool(doc, False))
    json_put(doc, node, "description", description)
    # lane seq-dtypes2: a float64 / float16 model's recipe records its dtype (keys sorted: after "description"); a
    # float32 model's recipe has no such key (its words are unchanged). One Int compare a recipe.
    if slot[].wide != MEMBER_F32:
        json_put(doc, node, "dtype", json_add_string(doc, wide_dtype_name(slot[].wide)))
    if slot[].desc.has_shape:
        var shape = json_add_array(doc)
        for k in range(len(slot[].desc.shape)):  # small-loop(the input_shape's dimensions)
            json_push(doc, shape, json_add_int(doc, slot[].desc.shape[k]))
        json_put(doc, node, "input_shape", shape)
    else:
        json_put(doc, node, "input_shape", json_add_null(doc))
    json_put(doc, node, "options", o)


def _recipe_number(doc: JsonDoc, node: Int, what: String) raises -> Float64:
    """A number of a recipe's Sequential form (its own token, read exactly)."""
    if json_kind(doc, node) != JSON_NUMBER:
        raise Error("ValueError: Refused: the recipe's Sequential " + what + " is not a number")
    var parsed = schema_parse_float(doc.text[node])
    if not parsed.ok:
        raise Error("ValueError: Refused: the recipe's Sequential " + what + " is not a number")
    return parsed.number


def _recipe_option(doc: JsonDoc, o: Int, name: String) raises -> Float64:
    var node = json_member(doc, o, name)
    if node < 0:
        raise Error("ValueError: Refused: the recipe's Sequential options have no '" + name + "'")
    return _recipe_number(doc, node, "option '" + name + "'")


def sequential_recipe_load(state: Int, doc: JsonDoc, spec: Int) raises:
    """THE INVERSE OF `sequential_recipe_into` (lane recipe-core, 2026-12-07): a recipe's {"sequential":
    {"description", "options"}} set on a Sequential made by name (its numeric_mode and input_shape given at its
    construction), as the old runner set the model's layer table and compile options (bindings/mojolearn/
    _verify_recipe.py `build_model`: fields `_layers` / `_options`, Sequential._mojolearn_device_twin's form): the layers
    replace the model's, the 32 compile words are the options' (the train and loss words behind their marks when the
    recipe carries them), the parameter groups none, the kept program rebuilt at its next use. Once per verify call; the
    layers loop is over the model's structure."""
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(state))
    # lane audit-wide: the form's members in ONE walk (description, options and lane seq-dtypes2's dtype: three
    # json_member walks before, the dtype's a third walk every float32 recipe paid); the first of a repeated name, as
    # json_member's
    var rows = -1
    var o = -1
    var dn = -1
    var bf = -1  # lane w640b: "batch_first" (only a batch_first=False model's recipe has it)
    if json_kind(doc, spec) == JSON_OBJECT:
        for q in range(len(doc.names[spec])):  # small-loop(the members of the recipe's sequential object)
            ref nm = doc.names[spec][q]
            if rows < 0 and nm == "description":
                rows = doc.kids[spec][q]
            elif o < 0 and nm == "options":
                o = doc.kids[spec][q]
            elif dn < 0 and nm == "dtype":
                dn = doc.kids[spec][q]
            elif bf < 0 and nm == "batch_first":
                bf = doc.kids[spec][q]
    if json_kind(doc, rows) != JSON_ARRAY or json_kind(doc, o) != JSON_OBJECT:
        raise Error("ValueError: Refused: a sequential model gives exactly one of 'layers' (the method calls) or "
            + "'description' (the model's layer table)")
    var layers = List[SeqLayer]()
    for k in range(json_count(doc, rows)):  # driver-loop: over the layers (model structure, once per recipe)
        var row = json_item(doc, rows, k)
        if json_kind(doc, row) != JSON_ARRAY or json_count(doc, row) < 4:
            raise Error("ValueError: Refused: the recipe's Sequential description row " + String(k)
                + " is [code, a0, a1, f, [args]]")
        var args = List[Int]()
        if json_count(doc, row) > 4:
            var given = json_item(doc, row, 4)
            for j in range(json_count(doc, given)):  # small-loop(the six argument words)
                args.append(json_number_int(doc, json_item(doc, given, j)))
        var record = SeqLayer(json_number_int(doc, json_item(doc, row, 0)), json_number_int(doc, json_item(doc, row, 1)),
                              json_number_int(doc, json_item(doc, row, 2)),
                              _recipe_number(doc, json_item(doc, row, 3), "description"), args^)
        record.module = len(layers)  # lane w677: a recipe's record is a module of its own (state_dict's index)
        layers.append(record^)
    var c = List[Float64](length=SEQ_COMPILE_WORDS, fill=0.0)
    var loss = json_string(doc, json_member(doc, o, "loss"))
    var code = -1
    for k in range(64):  # small-loop(the loss names)
        if _loss_name(k) == loss:
            code = k
            break
    if code < 0:
        raise Error("ValueError: Refused: the recipe's Sequential loss '" + loss + "' is not a loss of Sequential")
    c[SEQ_C_LOSS] = Float64(code)
    c[SEQ_C_EPS] = _recipe_option(doc, o, "eps")
    c[SEQ_C_F1] = _recipe_option(doc, o, "f1")
    c[SEQ_C_F2] = _recipe_option(doc, o, "f2")
    c[SEQ_C_F7] = _recipe_option(doc, o, "f7")
    c[SEQ_C_FLAGS] = _recipe_option(doc, o, "flags")
    c[SEQ_C_GAMMA] = _recipe_option(doc, o, "gamma")
    c[SEQ_C_SCALAR] = _recipe_option(doc, o, "huber_delta")
    c[SEQ_C_LR] = _recipe_option(doc, o, "lr")
    c[SEQ_C_NO_CHANGE] = _recipe_option(doc, o, "n_iter_no_change")
    c[SEQ_C_OPT] = _recipe_option(doc, o, "opt")
    c[SEQ_C_REDUCTION] = _recipe_option(doc, o, "reduction")
    c[SEQ_C_SCHED] = _recipe_option(doc, o, "sched")
    c[SEQ_C_STEP_SIZE] = _recipe_option(doc, o, "step_size")
    c[SEQ_C_TOL] = _recipe_option(doc, o, "tol")
    c[SEQ_C_WD] = _recipe_option(doc, o, "weight_decay")
    var sa = json_member(doc, o, "sched_args")
    for k in range(min(json_count(doc, sa), NN_SCHED_ARGS)):  # small-loop(8: the schedule's argument words)
        c[SEQ_C_SCHED_ARGS + k] = _recipe_number(doc, json_item(doc, sa, k), "sched_args")
    var tw = json_member(doc, o, "train_words")
    if tw >= 0:
        c[SEQ_C_TRAIN] = 1.0
        for k in range(min(json_count(doc, tw), 3)):  # small-loop(3: the training words)
            c[SEQ_C_TRAIN + 1 + k] = _recipe_number(doc, json_item(doc, tw, k), "train_words")
    var lw = json_member(doc, o, "loss_words")
    if lw >= 0:
        c[SEQ_C_LOSS_WORDS] = 1.0
        for k in range(min(json_count(doc, lw), NN_LOSS_WORDS - 1)):  # small-loop(3: the loss words)
            c[SEQ_C_LOSS_WORDS + 1 + k] = _recipe_number(doc, json_item(doc, lw, k), "loss_words")
    # lane w600a (S2): compile's per-class weights, the block compile stores (a recipe carries no mixed precision)
    var cwj = json_member(doc, o, "class_weight")
    if cwj >= 0 and json_count(doc, cwj) > 0:
        c.append(Float64(SEQ_CW_MARK))
        c.append(Float64(json_count(doc, cwj)))
        for k in range(json_count(doc, cwj)):  # small-loop(the classes' weights, once per recipe load)
            c.append(_recipe_number(doc, json_item(doc, cwj, k), "class_weight"))
    # lane w854: the milestones past the eighth, the block compile stores after it
    if json_count(doc, sa) > NN_SCHED_ARGS:
        c.append(Float64(SEQ_MS_MARK))
        c.append(Float64(json_count(doc, sa) - NN_SCHED_ARGS))
        for k in range(NN_SCHED_ARGS, json_count(doc, sa)):  # small-loop(the further milestones, once per recipe load)
            c.append(_recipe_number(doc, json_item(doc, sa, k), "sched_args"))
    slot[].desc.layers = layers^
    # lane w640b: the recipe's input layout (no key: as its layers say nothing, batch first)
    slot[].desc.layout = SEQ_LAYOUT_TIME if (bf >= 0 and not json_truthy(doc, bf)) else SEQ_LAYOUT_NONE
    slot[].desc.declared.clear()  # lane w640: a recipe's layers carry no declared size still to check
    slot[].compiled = c^
    slot[].groups = List[Float64]()
    slot[].pg_layers = List[List[Int]]()
    slot[].pg_names = List[List[String]]()
    slot[].pg_no_decay = List[String]()
    slot[].pg_words = List[Float64]()
    # lane seq-dtypes2: the recipe's dtype (absent: float32): the model is rebuilt in it, as .to(dtype=) of a model
    # with no parameters yet (later fits and predicts run in it); its member was found in the walk above
    var wide = MEMBER_F32
    if dn >= 0:
        var text = json_string(doc, dn)
        if text == "float64":
            wide = WIDE_F64
        elif text == "float16":
            wide = WIDE_F16
        elif text != "float32":
            raise Error("ValueError: Refused: the recipe's Sequential dtype '" + text + "' is not float32, float64 "
                + "or float16")
    if wide != slot[].wide:
        _wide_settle(slot)  # lane audit-wide: a held wide session's words first (one compare when none)
        _wide_convert(slot, wide)
    _changed(slot)
