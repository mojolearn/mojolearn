# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BYTE LANGUAGE MODEL MEMBER FAMILY (lane LM2, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.6, section 8 row
71 LM_BYTE; core/member_abi.mojo): the byte-level decoder language model served through the C library's member calls,
one entry `byte_lm_member_v2` for every kind:

  kind 0  LanguageModelTrainer   training/byte_lm_trainer_core.mojo
  kind 1  LanguageModelTrainer.for_inference (both columns;  CPU: training/byte_lm_host_dispatch.mojo bodies;
          was LanguageModelInference)                                  GPU: the column's trainer dispatch, no moments
  kind 2  LanguageModelConfig, a SPEC  training/byte_lm_checkpoint_codec.mojo ByteShape

The family number is MEMBER_FAMILY_LM_BYTE = 71 (core/member_families.mojo; the wiring lane writes it: WIRING of
~/mojolearn-evidence/briefs-20261207/lm2-RESULT.md). Schema core/schema/lm_byte.json, route rows
core/member_route_rows_lm2.mojo, the construction hooks training/byte_lm_schema.mojo.

THE STATE WORD is the address of a `ByteLmCell` (kind + the address of the kind's own object), made at NEW and freed
at FREE: the C state table resolves the handle to it once per call with no lock (core/member_state_table.mojo), and
every call reads its object through it (no store, no scan, no lock of this family's own).

NEW WORDS (the schema packs them; training/byte_lm_schema.mojo packs the tails):
  [0] kind
  kind 0 (trainer):   [1] lr, [2] beta1, [3] beta2, [4] eps, [5] weight_decay (as given; rounded through float32 and
                      checked here, the door's `_optimizer_scalars`), [6] resident (-1 None, 0 False, 1 True),
                      [7] step_result (-1 None, 0 'full', 1 'lean'), [8] the shape tail's word count (0: None, the
                      default shape; else 11: the spec's words, kind then ten shape words), [9] the parameter count
                      n_total, [10] the data schedule's byte count, [11] the device count of `devices` (0: None),
                      [12] logical_shards, [13] pool_optimizer (-1 None, 0 False, 1 True), [14] schedule (0
                      'replica', 1 'model_pool', 2 'offload'); the tails after word 14, in that order, in the core's
                      packing (core/cluster_member_words.mojo: the float32 parameters two a word, the schedule's
                      canonical JSON bytes eight a word), then the device indices, one word each. [9] -1: a dict of
                      named tensors follows (query 14), no parameters tail; [9] -2: no parameters and a random_state,
                      its seed the one word of that tail, the parameters drawn from it (training/byte_lm_init.mojo)
                      THE RESTORES (the named constructors load (lane w685: was from_checkpoint) /
                      from_checkpoint_binary / from_checkpoint_bytes, grammar C56): [6] resident, [8] -1, [9] the
                      form (1 JSON path, 2 binary path, 3 the JSON checkpoint's bytes), [10] the source's byte count, [11 .. 14] as above, the
                      source after word 14 (eight bytes a word), then the device indices
  kind 1 (inference): [1] threaded (0 / 1), [2] threads (-1: None, one per physical core), [3] the shape tail's word
                      count, [4] the parameter count; the two tails after word 4 (the parameters two a word);
                      for_inference_from_checkpoint(path): [3] -1, [4] the path's byte count, the path after word 4
  kind 2 (config):    [1 .. 9] batch, length, d_model, n_heads, n_kv, head_dim, intermediate, n_layers, vocab_size,
                      [10] chunked_lm_head_v2 (0 / 1)

THE CALLS. Every method is a FAMILY QUERY (MEMBER_FAMILY_QUERY, `call.block` = the query below) on op TRANSFORM (an
array or text answer in the state's export blocks, which the C library copies into the call's RESULT: core/
member_host_door.mojo) or op SCORE (`call.value`). X is the token ids TAKEN AS GIVEN (MEMBER_X_AS_GIVEN): int32 for
train_step / train_steps / evaluate (the door refuses another dtype), any integer dtype for logits / next_bytes and the
inference methods (the door's cast); X of rank 3 (rows n_steps, `steps` batch) for train_steps. Call options
(MEMBER_FIT_OPTIONS, `call.params`): logits / next_bytes [0] lengths given (0 / 1), [1] their count, then the lengths;
export_gradients [0] named (0 / 1); the inference methods [0] threaded (-1 None, 0, 1), [1] threads (-1 None), then the
lengths form at [2] / [3] / [4 ..].

  query  op         kind  method                       outputs (export blocks)
  1      TRANSFORM  0     train_step(ids)              loss, step, completed_steps, next_batch_index; flags (lean) or
                                                       flat_gradients (full)
  2      TRANSFORM  0     train_steps(ids)             the same for the last step, and losses
  3      SCORE      0     evaluate(ids)                value
  4      TRANSFORM  0     logits(ids, lengths)         logits (rank 3: batch, length, vocab_size)
  5      TRANSFORM  0     next_bytes(ids, lengths)     next (int64, one per row)
  6      TRANSFORM  0     export_gradients(named)      flat_gradients
  7      TRANSFORM  0     export_state() / state_dict()   state (the metadata as canonical JSON text), parameters, m, v,
                                                       state_flags
  8      TRANSFORM  0     close()                      (none)
  9      TRANSFORM  0     attention_stage_report()     report (JSON text; empty: None)
  10     TRANSFORM  0     run_metadata()               metadata (JSON text)
  11     PREDICT    0     load_state_dict(state)       (admit, C59: `state` the metadata text; the array block
                                                       parameters, m, v, flags)
  12     PREDICT    0     save(path)   (admit; C58 path; lane w685: was export_checkpoint and save_checkpoint)
                          TOMBSTONE: SEQUENTIAL_SAVE_CHECKPOINT_EXPORT_FROM_CHECKPOINT (removed API) deleted 2026-12-23
                          by lane w685; recoverable at lane/w677-nn-state-dict-init a70f804b23 (the two schema rows
                          of query 12 and the constructor LanguageModelTrainer.from_checkpoint, now save and load).
                          Restore: experiments/removed/SEQUENTIAL_SAVE_CHECKPOINT_EXPORT_FROM_CHECKPOINT.patch (OWED:
                          docs/TOMBSTONES.md).
  13     PREDICT    0     export_checkpoint_binary(path)   sha256 (admit; a U8 RESULT field, C55 "text": "utf8")
  14     PREDICT    0     load_parameters(named arrays)    (lane lm2b, admit: Python's dict of named tensors for a
                                                       state made with parameters=None; NEW word 9 = -1)
  25     PREDICT    1     load_parameters(named arrays)    (lane lm2b, admit: the dict, packed bf16 / int8 included;
                                                       NEW word 4 = -1)
  20     TRANSFORM  1     logits(ids, lengths, threaded, threads)
  21     TRANSFORM  1     loss_bits(ids, threaded, threads)   bits (int64)
  22     SCORE      1     loss(ids, threaded, threads)        value
  23     TRANSFORM  1     next_bytes(ids, lengths, threaded, threads)
  24     TRANSFORM  1     parameters_sha256()          sha256 (text)
  30     TRANSFORM  2     to_dict()                    the ten fields
  31     TRANSFORM  2     parameter_registry()         names (text), offsets, sizes, shapes (flat), shape_ends
  (`LanguageModelTrainer.parameter_registry(shape)` is query 31 of the config `shape`: module note of
  core/schema/lm_byte.json)

EXPORT BLOCKS (MEMBER_BLOCK_SCALARS and MEMBER_BLOCK_FAMILY + k; each a view the cell owns until its next call or
free): SCALARS float64 words per kind (`_scalars`); FAMILY + k listed at `_export`. A text block is MEMBER_U8, one
row: an ATTRIBUTE's values each followed by one NUL byte (the reader's "text_block" form, survival/survival_member.mojo
`put_text`), a METHOD's one text output without a NUL (a U8 RESULT field a template decodes: grammar C55 "text").

PATH AND DATA FORMS (the checkpoint files): typed functions below, `byte_lm_*_checkpoint*`, `byte_lm_trainer_load_state`
and `byte_lm_model_save` / `_load`, which the reader's path / array-block forms (NN1's C54 / C58 / C59) and the model
file entries (core/archive_member_entry.mojo) call; their exact binding is the WIRING of lm2-RESULT.md.

THE COLUMN. The trainer runs on the library's own column through the three entries its route carries
(core/member_route_rows_lm2.mojo: host sessions / trainer / glue on the CPU column, the device ones on a GPU column):
the same bodies the Python door calls, so the same bits. A model made by for_inference (kind 1, no optimizer state;
was LanguageModelInference, the CPU library only) runs on either column since 2026-12-17: the host inference dispatch on
the CPU column, the column's trainer dispatch (its stateless forward and evaluation) on a GPU column. `device="cpu"` on a GPU library and `"gpu"` on the CPU library are the route's refusals (capi/mojolearn_core.h
LIFETIME: a state belongs to its library).

THE DEVICES (lane w540-p4, NO_DUPLICATES P4, 2026-12-20; the class the retired multi-device byte LM trainer class is gone, no
alias). A trainer made with `devices` (a list of device indices; with logical_shards, pool_optimizer and schedule, the
old class's settings) trains on those devices through ONE training cell (training/cross_vendor_trainer_member.mojo
`CrossTrainerCell`: the cooperative session that places every device's replica, layer owners and optimizer ranges
once at its open and keeps them), built ONCE from this trainer's own state at construction (after load_parameters for a
parameters=None trainer; rebuilt by load_state_dict) and freed with the trainer (`LmTrainerCell.parallel`). The cell is
the meta unit's code, reached through training/seam_byte_parallel.mojo (core/byte_parallel_words.mojo). The calls:
  train_step(ids)      ONE signature, the base's: ids int32 (logical_shards * batch, length + 1); shard k is rows
                       [k * batch, (k + 1) * batch) (contiguous, in row order, equal sizes: the model's batch fixes
                       each shard). One committed step; `loss` is the ROW-WEIGHTED MEAN of the shard losses in shard
                       order, sum_k(rows_k * loss_k) / sum_k(rows_k), each product formed on its own before the sum
                       (`_row_weighted_mean`); the shard losses are `shard_losses_` (an AttributeError in scikit-learn's
                       words without devices or before the first step). step, completed_steps and next_batch_index are
                       the committed step; flags and flat_gradients are empty (state_dict / export_gradients read them).
  train_steps(ids)     one such step per slice of (n_steps, logical_shards * batch, length + 1); losses the per-step
                       means
  state_dict()         the base's outputs: THE ONE MODEL's state (every replica holds it after a committed step)
  export_gradients()   the reduced gradient the last step applied (the ordered sum of the shard gradients)
  close()              the devices' session closed (and this trainer's own session, if a read opened it)
  train_step_from, set_lr, shard_gradient, apply_gradient, fold_reset, shard_gradient_fold, fold_add, fold_export,
  optimizer_ownership, model_ownership: the cell's own methods (queries 41 .. 53), refused in words without devices
  every other read (evaluate, logits, next_bytes, loss_bits, parameters_sha256, parameters_, step_, the checkpoints,
  the digests, run_metadata, attention_stage_report) runs on THIS trainer's state after it takes the cell's committed
  state (`_parallel_sync`: once per committed step or rate change, never per read of an unchanged cell).
A trainer made without devices pays nothing for this: one compare of its device count per method call.
ONE DEVICE (audit w540-p4a, item 5). Unlike the estimators' `devices` (core/member_devices.mojo `_one_device`: [0] is
the ordinary path, the same instructions as None), a trainer's [d] builds the cell: one replica's cooperative session on
device d, because the settings and methods only a cell serves (logical_shards above 1, schedule 'offload' training in
less memory than the model, shard_gradient / apply_gradient / the folds of a cross_vendor.Worker's trainer, which the
old class took as devices=(d,)) have no ordinary form. What it costs against None: each step goes through the session
(the same kernels) and the first read after a step copies the model back once (`_parallel_sync`). The verify's
multi-driver check reruns a lane of two logical shards or more with two ranks (core/verify_devices.mojo row 2).

THE GIL: MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was MEMBER_GIL_DOOR. No operation touches CPython; one caller
per state at a time under the adapter lock, as the Python trainer's own lock; a state's trainer session is a heap cell
it owns (training/byte_lm_host_session_entry.mojo), the store has its lock, the entries are API tables published once:
so its C calls take no process lock). SECOND BINARY: this family is compiled into the C library only (no image publishes it);
the byte-LM session registries it reaches are the column's named slots (training/byte_lm_*session_entry.mojo), shared
by name with a Python image of the same column and safe as every core slot (same source, same layout; a C trainer's
session handle never crosses to Python: the C ABI cannot name it).

CARE (one row per entry in lm2-RESULT.md): a step is one `member_state_at` read, this cell's pointer, the ids borrowed
in place when they are dense int32 (the door copies them), one entry call through the route's resolved entry, four
scalar words and the flags copied into blocks the cell keeps (no allocation after the first step), and the core's
copy of those blocks into the call's RESULT. Nothing is looked up by name, locked or allocated per step that the
Python door did not also do.
"""
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memcpy, bitcast
from std.sys.compile import is_defined
from core.host_helpers_impl import all_finite_f32
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_HOST, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE,
    MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_CAN_TRANSFORM,
    MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_STEPS, MEMBER_GIL_FREE, MEMBER_IGNORES_Y, MEMBER_DTYPE_UNSAID,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, member_call_from_spans,
    member_unsupported, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE,
)
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_BF16, MEMBER_DTYPE_MASK,
)
from core.abi.abi_given import MEMBER_X_AS_GIVEN
# lane w776: a trainer or an inference model handed whole to a save and taken back from it
from core.member_walk import walk_row_f32, walk_take_f32, walk_take_i64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, MEMBER_NEW_BLANK, saved_part, saved_row_i64, saved_row_u8,
    saved_take_u8, saved_texts, saved_take_texts, saved_damaged, saved_part_refused,
)
from core.device_route import DeviceRoute, DEVICE_CPU
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.admitted_ids import admitted_ids_i32
from transformer.neural_block_public_impl import neural_copy_row_prefixes
from sequence.xseq_marshal import neural_first_bad_id
from core.sha256 import sha256_hex_addr
from core.native_json_value import JsonDoc, json_parse_unique, json_escape_into
from core.cluster_member_words import (
    member_words_take_f32, member_words_take_text, member_words_f32_slots, member_words_byte_slots,
)
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT
from core.result_array import ResultArray
from core.same_ints import same_ints
from training.byte_lm_trainer_core import (
    ByteCoreData, ByteCoreTrainer, ByteCoreEntries, BYTE_CORE_SCALARS, BYTE_CORE_TOKEN_REFUSAL, BYTE_CORE_MAX_STEP,
    byte_core_require_live, byte_core_is_resident, byte_core_step, byte_core_stateless_step, byte_core_export,
    byte_core_suspend, byte_core_close_forget, byte_core_replace, byte_core_logits, byte_core_logits_stateless,
    byte_core_gradients_check, byte_core_export_gradients, byte_core_stage_info, byte_core_next_indices,
    ByteCoreInference, byte_core_inference_logits, byte_core_inference_loss, byte_core_inference_close,
)
from training.byte_lm_checkpoint_codec import (
    ByteShape, byte_shape_default, byte_shape_check, byte_shape_of_words, byte_shape_of_data, byte_state_text,
    byte_schedule_admit, byte_f32_value, byte_optimizer_check, byte_config_text, byte_json_checkpoint_bytes,
    byte_json_size_check, byte_json_checkpoint_read, byte_json_checkpoint_read_path, byte_json_checkpoint_write_path,
    byte_binary_checkpoint_write, byte_binary_checkpoint_read_path, byte_model_digest, byte_training_digest,
    byte_state_fields_check, byte_state_from_doc, byte_value_error, BYTE_JSON_SCHEMA,
)
from std.ffi import c_int, external_call
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT
from core.sha256_file import sha256_file
# lane w58-finish (2026-12-13): the leaf of the two unpacks (was x_decomp/linalg_host_impl.mojo, which made this module's
# unit compile the Cholesky, QR, SVD, GEMM and int15 host entries for two functions; the same functions, direct calls)
from x_decomp.lowbit_host_run import from_bf16_host_run, dequantize_int8_host_run
# lane w965: block-scaled FP8 and FP4 tensors (leaves: the format's sizes and the packed parameters; the unpacking itself is
# reached through its seam: a split library's unit lmunpack holds it, so an edit of it rebuilds no language model unit)
from gemm.mx_words import MX_E2M1, MX_E4M3, mx_blocks, mx_code_bytes
from training.seam_mx_unpack import seam_mx_unpack_host
from training.byte_lm_packed import BytePacked, BYTE_PACKED_F32, byte_packed_bytes, byte_packed_element_name
from training.byte_lm_trainer_core import byte_core_inference_open_packed, byte_core_inference_parameters
from training.byte_lm_config import ByteConfig, byte_nonfinite_logit_text
from training.byte_lm_init import byte_init_into, BYTE_INIT_SEED_MAX
from core.nan_canon import NAN_CANON_BITS, NAN_CANON_ON  # audit w452a: the loss's one NaN word
from core.host_finite_scan import host_all_finite_f32  # audit w452a: the CPU column's non-finite logit refusal
from training.byte_lm_host_dispatch import byte_host_operation
from training.byte_lm_glue_abi import (
    BG_ATTENTION_ARM, BG_MEMORY_PROFILE, BG_STEP_GLUE_ARM, BG_VENDOR, byte_lm_glue_read_text, byte_lm_glue_read_int,
    BYTE_LM_ANSWER_LOGITS, BYTE_LM_ANSWER_NEXT,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.numerics import identical_mul64  # audit w540-p4a: `_row_weighted_mean`'s pinned products
from core.byte_lm_format import byte_lm_model_format_is  # lane split-build round 2: moved there, unchanged (untangle-front: then to core/)
# lane w540-p4 (NO_DUPLICATES P4): LanguageModelTrainer(devices=)'s training cell, through its seam (module note THE
# DEVICES; the cell's module imports this one back, so never a direct import)
from training.seam_byte_parallel import byte_parallel_call
from core.byte_parallel_words import (
    BP_NEW, BP_FREE, BP_STEP, BP_STATE, BP_GRADIENTS, BP_QUERY, BP_INFO, BP_GATHER, BP_INFO_STEP,
)

comptime _CPU_COLUMN = is_defined["MOJOLEARN_COLUMN_CPU"]()

comptime LM_KIND_TRAINER = 0
comptime LM_KIND_INFERENCE = 1
comptime LM_KIND_CONFIG = 2
#: lane w540-p4 (NO_DUPLICATES P4): 11 -> 15, the four words of `devices` (module note THE DEVICES)
comptime LM_TRAINER_WORDS = 15
comptime LM_W_DEVICES = 11
comptime LM_W_SHARDS = 12
comptime LM_W_POOL = 13
comptime LM_W_SCHEDULE = 14
comptime LM_INFERENCE_WORDS = 6  # lane w965: + word 5, the element format of tensors given block-scaled
comptime LM_CONFIG_WORDS = 11
comptime LM_SPEC_WORDS = 11

comptime LM_Q_TRAIN_STEP = 1
comptime LM_Q_TRAIN_STEPS = 2
comptime LM_Q_EVALUATE = 3
comptime LM_Q_LOGITS = 4
comptime LM_Q_NEXT_BYTES = 5
comptime LM_Q_EXPORT_GRADIENTS = 6
comptime LM_Q_EXPORT_STATE = 7
comptime LM_Q_CLOSE = 8
comptime LM_Q_STAGE_REPORT = 9
comptime LM_Q_RUN_METADATA = 10
#: the admit methods (grammar C59: the reader's finals in `call.values`, the array block in `call.arrays`, RESULT
#: fields appended to `call.result_sink`; NN1's appended MemberCall words)
comptime LM_Q_LOAD_STATE = 11
comptime LM_Q_EXPORT_CHECKPOINT = 12
comptime LM_Q_EXPORT_CHECKPOINT_BINARY = 13
#: lane lm2b: the construction's second call when `parameters` is Python's dict of named tensors (the state was made
#: with parameters=None): the dict as the admit method's NAMED array block (`call.array_keys`), trainer and inference
comptime LM_Q_LOAD_PARAMETERS = 14
comptime LM_Q_INF_LOAD_PARAMETERS = 25
comptime LM_Q_INF_LOGITS = 20
comptime LM_Q_INF_LOSS_BITS = 21
comptime LM_Q_INF_LOSS = 22
comptime LM_Q_INF_NEXT_BYTES = 23
comptime LM_Q_INF_SHA256 = 24
comptime LM_Q_CONFIG_DICT = 30
comptime LM_Q_CONFIG_REGISTRY = 31
#: lane w540-p4 (NO_DUPLICATES P4): the devices-only methods of a trainer made with `devices`, numbered as the training
#: cell numbers them (training/cross_vendor_trainer_member.mojo; was the retired multi-device byte LM trainer class's): 41
#: train_step_from (gathered by the cell, stepped here), 44 set_lr, 46 shard_gradient, 47 apply_gradient, 48
#: fold_reset, 49 shard_gradient_fold, 50 fold_add, 51 fold_export, 52 optimizer_ownership, 53 model_ownership
comptime LM_Q_TRAIN_STEP_FROM = 41
comptime LM_Q_DEVICES_FIRST = 41
comptime LM_Q_DEVICES_LAST = 53
comptime LM_Q_DEVICES_CLOSE = 55

#: the MEMBER dtype of a TEXT block: NUL-ended UTF-8 values as MEMBER_U8 bytes, one row (the reader's text block form:
#: schema "text_block": true on an attribute; a RESULT output of dtype TEXT, SHARED NEED of lm2-RESULT.md)
comptime LM_TEXT = MEMBER_U8
#: the export blocks (MEMBER_BLOCK_FAMILY + k), named at `_export`
comptime LM_B_LOSS = 0
comptime LM_B_STEP = 1
comptime LM_B_COMPLETED = 2
comptime LM_B_NEXT_INDEX = 3
comptime LM_B_FLAGS = 4
comptime LM_B_FLAT = 5
comptime LM_B_LOSSES = 6
comptime LM_B_LOGITS = 7
comptime LM_B_NEXT = 8
comptime LM_B_STATE_TEXT = 9
comptime LM_B_PARAMETERS = 10
comptime LM_B_M = 11
comptime LM_B_V = 12
comptime LM_B_STATE_FLAGS = 13
comptime LM_B_REPORT = 14
comptime LM_B_METADATA = 15
comptime LM_B_SCHEDULE = 16
comptime LM_B_BITS = 17
comptime LM_B_SHA256 = 18
comptime LM_B_PROFILE = 19
comptime LM_B_WEIGHT_FORMAT = 20
comptime LM_B_NATIVE_SHAPE = 21
comptime LM_B_NAMES = 22
comptime LM_B_OFFSETS = 23
comptime LM_B_SIZES = 24
comptime LM_B_SHAPES = 25
comptime LM_B_SHAPE_ENDS = 26
comptime LM_B_SPEC = 27
comptime LM_B_PARAMETERS_ATTR = 28
#: the config's `offsets` attribute (parity-main G07): every tensor's start PLUS the total, n_tensors + 1 values, as
#: origin/main's LanguageModelConfig.offsets (python/mojolearn/_byte_lm_config.py:122, "plus the total");
#: parameter_registry's offsets column (FAMILY + 23) stays the per-tensor starts
comptime LM_B_OFFSETS_ATTR = 29
#: to_dict's ten fields: FAMILY + 30 .. 38 the nine dimensions, FAMILY + 39 chunked_lm_head_v2
comptime LM_B_DICT = 30
#: lane w540-p4: `shard_losses_` of a trainer made with devices (float64, one per logical shard of the last step)
comptime LM_B_SHARD_LOSSES = 40
#: the SCALARS words live in the last slot (never a FAMILY block)
comptime LM_B_SCALARS_SLOT = 41
comptime LM_BLOCKS = 42

comptime _CAPS = (MEMBER_CAN_TRANSFORM | MEMBER_CAN_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_STEPS | MEMBER_X_AS_GIVEN
    | MEMBER_IGNORES_Y | MEMBER_GIL_FREE)
comptime _CAPS_CONFIG = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_X_AS_GIVEN | MEMBER_IGNORES_Y | MEMBER_GIL_FREE

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


# ================================================================ the cells

struct LmBlocks(Movable):
    """The export blocks a cell keeps between calls: one byte list a block (its words reused: a block's capacity
    survives, so a repeated call allocates nothing once its sizes are reached) with its rows, cols and dtype."""
    var data: List[List[UInt8]]
    var rows: List[Int]
    var cols: List[Int]
    var dtypes: List[Int]
    var steps: List[Int]

    def __init__(out self):
        self.data = List[List[UInt8]]()
        self.rows = List[Int](length=LM_BLOCKS, fill=0)
        self.cols = List[Int](length=LM_BLOCKS, fill=0)
        self.dtypes = List[Int](length=LM_BLOCKS, fill=MEMBER_F64)
        self.steps = List[Int](length=LM_BLOCKS, fill=0)
        for _ in range(LM_BLOCKS):  # small-loop(the family's block slots, once per state)
            self.data.append(List[UInt8]())

    def sized(mut self, block: Int, rows: Int, cols: Int, dtype: Int, element: Int) -> Int:
        """Block `block` sized for rows x max(cols, 1) elements of `element` bytes (its words kept: resized in place,
        never shrunk below their capacity) and its address. The caller writes every element."""
        var count = rows * (cols if cols > 0 else 1)
        self.data[block].resize(max(count * element, 1), UInt8(0))
        self.rows[block] = rows
        self.cols[block] = cols
        self.dtypes[block] = dtype
        self.steps[block] = 0
        return Int(self.data[block].unsafe_ptr())

    def empty(mut self, block: Int, dtype: Int):
        """A field that is absent for this call (Python's dict has no such key): zero rows."""
        self.rows[block] = 0
        self.cols[block] = 0
        self.dtypes[block] = dtype
        self.steps[block] = 0

    def scalar_f64(mut self, block: Int, value: Float64):
        _F64P(unsafe_from_address=self.sized(block, 1, 0, MEMBER_F64, 8))[unsafe_offset=0] = value

    def scalar_i64(mut self, block: Int, value: Int):
        _I64P(unsafe_from_address=self.sized(block, 1, 0, MEMBER_I64, 8))[unsafe_offset=0] = Int64(value)

    def text(mut self, block: Int, texts: List[String]):
        """TEXT values, each followed by a NUL byte: ONE row of `total` bytes, MEMBER_U8 (the reader's text block form,
        audit-p3-n-surv SN-TEXT: survival/survival_member.mojo `put_text`)."""
        var total = 0
        for i in range(len(texts)):  # small-loop(the values of one text field)
            total += texts[i].byte_length() + 1
        var base = self.sized(block, 1, total, LM_TEXT, 1)
        self.rows[block] = 1
        self.cols[block] = total
        var at = 0
        for i in range(len(texts)):  # small-loop(the values of one text field)
            var view = texts[i].as_bytes()
            for j in range(len(view)):  # small-loop(bytes of one value)
                _U8P(unsafe_from_address=base)[unsafe_offset=at] = view[j]
                at += 1
            _U8P(unsafe_from_address=base)[unsafe_offset=at] = UInt8(0)
            at += 1

    def bytes_text(mut self, block: Int, bytes: List[UInt8]):
        """A method's one text output from its UTF-8 bytes, WITHOUT a NUL: a RESULT field of dtype U8 that a template
        decodes into its language's str or dict (grammar C55 "text": "utf8" / "json")."""
        var base = self.sized(block, 1, len(bytes), LM_TEXT, 1)
        self.rows[block] = 1
        self.cols[block] = len(bytes)
        if len(bytes) > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=base), src=_U8P(unsafe_from_address=Int(bytes.unsafe_ptr())),
                          count=len(bytes))

    def i64_list(mut self, block: Int, values: List[Int]):
        var base = self.sized(block, len(values), 0, MEMBER_I64, 8)
        for i in range(len(values)):  # driver-loop: over one registry list (model structure)
            _I64P(unsafe_from_address=base)[unsafe_offset=i] = Int64(values[i])

    def view(self, block: Int) -> MemberMatrix:
        var cols = self.cols[block]
        var view = MemberMatrix(Int(self.data[block].unsafe_ptr()), self.rows[block], cols if cols > 0 else 1,
                                self.dtypes[block])
        if self.dtypes[block] == LM_TEXT:
            # an absent text (zero rows) is 0 x 0 (Python's None), never a 1 x 0 view of a possibly NULL list
            view.cols = cols
            view.stride = cols
            view.steps = 0
            return view
        # a rank-1 field (cols 0): one column, the member's rank words (core/member_result.mojo rank -2): -1 a vector,
        # -2 a scalar; a rank-3 field: `steps` its middle extent
        view.steps = self.steps[block] if self.steps[block] > 0 else (-1 if cols == 0 and self.rows[block] != 1 else (
            -2 if cols == 0 else 0))
        return view


struct LmTrainerCell(Movable):
    var core: ByteCoreTrainer
    var shape: ByteShape
    var blocks: LmBlocks
    # the int32 ids a call reads when they are not given as dense int32 (logits' cast, ragged padding), the device
    # greedy pick's row lengths, the ragged logits' padded copy: kept, so a repeated call of one size allocates nothing
    var ids: List[Int32]
    var padded: List[Int32]
    var lengths: List[Int32]
    var logits: List[Float32]
    # the per-tensor gradient outputs the entries write beside the flat one (the door's one Array per tensor; the C
    # form serves the flat vector, which holds the same words in registry order): one buffer, kept
    var grads: List[Float32]
    # lane lm2b: made with parameters=None (the C form of Python's dict of named tensors: the dict follows by
    # load_parameters, the construction's second call); every other operation refuses until it has come
    var awaiting: Bool
    # lane lm2b: run_metadata's four library keys (binding_file, binding_sha256, source_sha256, source_scope) as JSON
    # values, computed at the first run_metadata and kept, as the door keeps its `_runtime` (one hash per trainer)
    var library: List[String]
    # lane w540-p4 (module note THE DEVICES): `devices` as admitted (empty: None, the ordinary trainer), the old
    # class's settings, the training cell's address (0 until built), the cell's committed step this trainer's own state
    # last took (`_parallel_sync`; -1 never) with a flag for a rate changed since, and the last step's shard losses
    var devices: List[Int]
    var logical_shards: Int
    var pool: Int
    var schedule: Int
    var parallel: Int
    var synced_step: Int
    var rate_changed: Bool
    var shard_losses: List[Float64]
    var has_shard_losses: Bool

    def __init__(out self, var core: ByteCoreTrainer, var shape: ByteShape):
        self.core = core^
        self.shape = shape^
        self.blocks = LmBlocks()
        self.ids = List[Int32]()
        self.padded = List[Int32]()
        self.lengths = List[Int32]()
        self.logits = List[Float32]()
        self.grads = List[Float32]()
        self.awaiting = False
        self.library = List[String]()
        self.devices = List[Int]()
        self.logical_shards = 1
        self.pool = -1
        self.schedule = 0
        self.parallel = 0
        self.synced_step = -1
        self.rate_changed = False
        self.shard_losses = List[Float64]()
        self.has_shard_losses = False


struct LmInferenceCell(Movable):
    """A model made by LanguageModelTrainer.for_inference (2026-12-17; was LanguageModelInference): its
    parameters and shape, no optimizer state. The CPU column runs the host inference dispatch over them (threaded,
    threads); a GPU column runs the column's trainer dispatch (`entries`) over the same parameters, uploaded once
    per model and kept on the device (`device`: training/byte_lm_inference.mojo, freed with the model): logits,
    next_bytes and the loss on them, only the answer downloaded."""
    var shape: ByteShape
    var parameters: List[Float32]
    var threaded: Int
    var threads: Int
    var profile: String
    var blocks: LmBlocks
    var ids: List[Int32]
    var padded: List[Int32]
    var logits: List[Float32]
    var next: List[Int32]
    # a ragged batch's row lengths as the GPU column's request words (kept: a repeated call allocates nothing)
    var lengths: List[Int32]
    # lane lm2b: parameters=None until load_parameters delivers the dict (as the trainer's), and the format of the
    # tensors given (0 float32, 1 bfloat16, 2 int8, 3 + gemm/mx_cells.mojo's element block-scaled FP8 or FP4:
    # `weight_format`'s codes; the packed forms expanded exactly)
    var awaiting: Bool
    var weight_format: Int
    # the element format of the (codes, scales) pairs load_parameters may be given (NEW word 5; lane w965)
    var element: Int
    # the column's three entries (a GPU column's forward and evaluation; unread on the CPU column)
    var entries: ByteCoreEntries
    # a GPU column's device session of the parameters and its request words (opened at the first call; unused on the
    # CPU column)
    var device: ByteCoreInference

    def __init__(out self, var shape: ByteShape, var parameters: List[Float32], threaded: Int, threads: Int,
                 var profile: String, entries: ByteCoreEntries):
        self.shape = shape^
        self.parameters = parameters^
        self.threaded = threaded
        self.threads = threads
        self.profile = profile^
        self.blocks = LmBlocks()
        self.ids = List[Int32]()
        self.padded = List[Int32]()
        self.logits = List[Float32]()
        self.next = List[Int32]()
        self.lengths = List[Int32]()
        self.awaiting = False
        self.weight_format = 0
        self.element = MX_E4M3
        self.entries = entries
        self.device = ByteCoreInference()

    def __deinit__(deinit self):
        """The device session of the parameters goes with the model (quiet; none on the CPU column)."""
        byte_core_inference_close(self.entries, self.device)


struct LmConfigCell(Movable):
    var shape: ByteShape
    var blocks: LmBlocks

    def __init__(out self, var shape: ByteShape):
        self.shape = shape^
        self.blocks = LmBlocks()


struct ByteLmCell(Movable):
    """What the state word points at: the kind and the address of the kind's cell."""
    var kind: Int
    var address: Int
    # lane w776 (the saved parts): one save's words and text, or a load's parts until the last has come
    var saved_words: List[Int64]
    var saved_text: List[UInt8]
    var saved_rows: List[List[Float32]]

    def __init__(out self, kind: Int, address: Int):
        self.kind = kind
        self.address = address
        self.saved_words = List[Int64]()
        self.saved_text = List[UInt8]()
        self.saved_rows = List[List[Float32]]()


comptime _CellPtr = MutPointer[ByteLmCell, MutUntrackedOrigin]
comptime _TrainerPtr = MutPointer[LmTrainerCell, MutUntrackedOrigin]
comptime _InferencePtr = MutPointer[LmInferenceCell, MutUntrackedOrigin]
comptime _ConfigPtr = MutPointer[LmConfigCell, MutUntrackedOrigin]


def _cell_new(kind: Int, address: Int) -> Int:
    var cell = unsafe_alloc[ByteLmCell](1)
    cell.unsafe_write(ByteLmCell(kind, address))
    return Int(cell)


def byte_lm_trainer_state(var cell: LmTrainerCell) -> Int:
    """A new trainer state word (its cell and object on the heap, freed at MEMBER_OP_FREE)."""
    var owner = unsafe_alloc[LmTrainerCell](1)
    owner.unsafe_write(cell^)
    return _cell_new(LM_KIND_TRAINER, Int(owner))


def _inference_state(var cell: LmInferenceCell) -> Int:
    var owner = unsafe_alloc[LmInferenceCell](1)
    owner.unsafe_write(cell^)
    return _cell_new(LM_KIND_INFERENCE, Int(owner))


def _config_state(var shape: ByteShape) -> Int:
    var owner = unsafe_alloc[LmConfigCell](1)
    owner.unsafe_write(LmConfigCell(shape^))
    return _cell_new(LM_KIND_CONFIG, Int(owner))


def _cell(state: Int) raises -> _CellPtr:
    if state == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a byte-LM member state is 0")
    return _CellPtr(unsafe_from_address=state)


def _trainer(state: Int) raises -> _TrainerPtr:
    var cell = _cell(state)
    if cell[].kind != LM_KIND_TRAINER:
        raise Error("TypeError: the state is not a LanguageModelTrainer")
    return _TrainerPtr(unsafe_from_address=cell[].address)


def _inference(state: Int) raises -> _InferencePtr:
    """The cell of a model made by for_inference (its callers have read the kind)."""
    return _InferencePtr(unsafe_from_address=_cell(state)[].address)


def byte_lm_trainer_state_copy(state_word: Int) raises -> ByteCoreData:
    """`LanguageModelTrainer.state_dict()` of a trainer state of this family, as a detached typed state: an open
    resident session downloads its state once (the device keeps it, as the door's export), a closed trainer's host
    arrays are copied once each. Lane w57-trainer (2026-12-13): this is training/cross_vendor_trainer_member.mojo
    `cross_lm_state_copy`'s body, moved here word for word (it read this module's cell through `_trainer`, which made
    the CrossVendor family's unit compile this whole member); that function now asks for it through
    training/seam_byte_lm_state.mojo, once per devices training cell (lane w540-p4: was a
    the retired multi-device byte LM trainer class) or Worker built from a trainer state. A trainer made with devices answers the
    cell's committed state (`_parallel_sync` first)."""
    var c = _trainer(state_word)
    if c[].parallel != 0:
        _parallel_sync(state_word)
    byte_core_require_live(c[].core)
    var n = c[].core.data.n_total
    var tensors = c[].core.data.n_tensors
    var data = ByteCoreData(c[].core.data.shape.copy(), n, tensors, c[].core.data.has_model_shape,
                            c[].core.data.profile.copy(), c[].core.data.mode, False)
    if c[].core.session_open:
        var kept = c[].core.last_export_step
        byte_core_export(c[].core, Int(data.parameters.unsafe_ptr()), Int(data.m.unsafe_ptr()), Int(data.v.unsafe_ptr()),
                         Int(data.flags.unsafe_ptr()), False)
        c[].core.last_export_step = kept
    else:
        if (len(c[].core.data.parameters) != n or len(c[].core.data.m) != n or len(c[].core.data.v) != n
                or len(c[].core.data.flags) != tensors):
            raise Error("RuntimeError: Byte-LM trainer holds no host state to export")
        if n > 0:
            unsafe_memcpy(dest=data.parameters.unsafe_ptr(), src=c[].core.data.parameters.unsafe_ptr(), count=n)
            unsafe_memcpy(dest=data.m.unsafe_ptr(), src=c[].core.data.m.unsafe_ptr(), count=n)
            unsafe_memcpy(dest=data.v.unsafe_ptr(), src=c[].core.data.v.unsafe_ptr(), count=n)
        if tensors > 0:
            unsafe_memcpy(dest=data.flags.unsafe_ptr(), src=c[].core.data.flags.unsafe_ptr(), count=tensors)
    data.completed = c[].core.data.completed
    data.scalars = c[].core.data.scalars.copy()
    data.kind = c[].core.data.kind
    data.nesterov = c[].core.data.nesterov
    data.schedule = c[].core.data.schedule.copy()
    return data^


def _free(state: Int):
    var cell = _CellPtr(unsafe_from_address=state)
    if cell[].kind == LM_KIND_TRAINER:
        var owner = _TrainerPtr(unsafe_from_address=cell[].address)
        if owner[].parallel != 0:
            _parallel_free(owner[].parallel)  # lane w540-p4: the devices' training cell goes with the trainer
            owner[].parallel = 0
        owner.unsafe_deinit_pointee()
        owner.unsafe_free()
    elif cell[].kind == LM_KIND_INFERENCE:
        var owner = _InferencePtr(unsafe_from_address=cell[].address)
        owner.unsafe_deinit_pointee()
        owner.unsafe_free()
    else:
        var owner = _ConfigPtr(unsafe_from_address=cell[].address)
        owner.unsafe_deinit_pointee()
        owner.unsafe_free()
    cell.unsafe_deinit_pointee()
    cell.unsafe_free()


def _name(kind: Int) -> String:
    if kind == LM_KIND_TRAINER:
        return String("LanguageModelTrainer")
    if kind == LM_KIND_INFERENCE:
        return String("LanguageModelTrainer")  # made by for_inference (was LanguageModelInference)
    return String("LanguageModelConfig")


# ================================================================ construction

def _words(call: _CallPtr) raises -> _F64P:
    if not call[].params or call[].param_count < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a byte-LM member takes its NEW words")
    return _F64P(unsafe_from_address=call[].params)


def _spec_shape(words: _F64P, count: Int, first: Int) raises -> ByteShape:
    """The shape a spec tail carries (`count` words at `first`: the config's kind, then its ten shape words), or the
    default shape when `count` is 0."""
    if count == 0:
        return byte_shape_default()
    if count != LM_SPEC_WORDS or Int(words[unsafe_offset=first]) != LM_KIND_CONFIG:
        raise Error("TypeError: shape must be a LanguageModelConfig")
    var shape_words = List[Int](capacity=10)
    for i in range(10):  # small-loop(the ten shape words)
        shape_words.append(Int(words[unsafe_offset=first + 1 + i]))
    return byte_shape_of_words(shape_words, 0)


def byte_lm_route_entries(route: DeviceRoute) -> ByteCoreEntries:
    """The column's three entries, from the route rows (core/member_route_rows_lm2.mojo: entry sessions, second the
    trainer dispatch, third the glue entry)."""
    return ByteCoreEntries(route.entry, route.second, route.third)


def byte_lm_options_check(resident: Int, step_result: Int) raises -> Bool:
    """The door's `_construction_options` after the reader's kind checks: the default step result ('lean' unless
    resident=False), and 'lean' refused with resident=False. Returns `lean`."""
    var explicit_stateless = resident == 0
    var lean = (step_result == 1) or (step_result < 0 and not explicit_stateless)
    if lean and explicit_stateless:
        raise Error("ValueError: step_result='lean' requires a resident session; resident=False returns the full result")
    return lean


def _source(w: _F64P, count: Int, first: Int, n_bytes: Int) raises -> String:
    """The named constructors' source text (a path, or a checkpoint's bytes), packed eight bytes a word from word
    `first` (training/byte_lm_schema.mojo `byte_lm_source_hook`)."""
    if n_bytes < 0 or count != first + member_words_byte_slots(n_bytes):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a byte-LM restore's NEW words do not hold its source")
    return member_words_take_text(Int(w), first, n_bytes)


def _restore_trainer(call: _CallPtr, w: _F64P, count: Int) raises -> Int:
    """The named constructors of the trainer (grammar C56; NEW word 8 = -1): word 9 the form (1 load(path),
    2 from_checkpoint_binary(path), 3 from_checkpoint_bytes(encoded)), word 10 the source's byte count, the source
    after word 10. The file is read and admitted whole before anything is allocated (the door's `byte_lm_checkpoint`
    restore)."""
    var form = Int(w[unsafe_offset=9])
    var n_bytes = Int(w[unsafe_offset=10])
    # lane lm2b: -2 = a resident that is not a bool, refused AFTER the file is read and admitted (`_trainer_from_data`),
    # the door's order (bindings/byte_lm_trainer_native_door.mojo `byte_lm_checkpoint`: read, unpack, then
    # `_construction_options`); training/byte_lm_schema.mojo `byte_lm_late_option_hook` packs it
    var resident = Int(w[unsafe_offset=6])
    # lane w540-p4: the devices words and their tail after the source (module note THE DEVICES), read and admitted
    # before the file: the restored trainer is then placed on them (`_parallel_settings`, `_parallel_build`)
    var n_devices = Int(w[unsafe_offset=LM_W_DEVICES])
    if n_bytes < 0 or n_devices < 0 or count != LM_TRAINER_WORDS + member_words_byte_slots(n_bytes) + n_devices:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a byte-LM restore's NEW words do not hold its source")
    var devices = _device_tail(w, LM_TRAINER_WORDS + member_words_byte_slots(n_bytes), n_devices)
    _parallel_admit(devices, Int(w[unsafe_offset=LM_W_SHARDS]), Int(w[unsafe_offset=LM_W_POOL]), Int(w[unsafe_offset=LM_W_SCHEDULE]), resident, -1)
    var state = 0
    if form == 3:
        state = byte_lm_trainer_from_checkpoint_bytes(Int(w) + 8 * LM_TRAINER_WORDS, n_bytes, resident, call[].route)
    else:
        var path = _source(w, LM_TRAINER_WORDS + member_words_byte_slots(n_bytes), LM_TRAINER_WORDS, n_bytes)
        if form != 1 and form != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown byte-LM restore form " + String(form))
        state = byte_lm_trainer_from_checkpoint(path, form == 2, resident, call[].route)
    _parallel_settings(state, devices^, w)
    return state


def _new_trainer(call: _CallPtr) raises -> Int:
    var count = call[].param_count
    if count < LM_TRAINER_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LanguageModelTrainer member takes " + String(LM_TRAINER_WORDS) + " NEW words")
    var w = _words(call)
    if Int(w[unsafe_offset=8]) == -1:
        return _restore_trainer(call, w, count)
    var resident = Int(w[unsafe_offset=6])
    var step_result = Int(w[unsafe_offset=7])
    var shape_count = Int(w[unsafe_offset=8])
    var n = Int(w[unsafe_offset=9])
    var schedule_count = Int(w[unsafe_offset=10])
    # lane lm2b: n = -1 is the C form of Python's dict of named tensors (the dict follows by load_parameters, query 14,
    # the construction's second call): no parameter tail
    var awaiting = n == -1
    # n = -2: no parameters and a random_state, its seed the one word in the parameters' place (training/byte_lm_init.mojo)
    var seeded = n == -2
    var slots = 0 if awaiting else (1 if seeded else member_words_f32_slots(n))
    var n_devices = Int(w[unsafe_offset=LM_W_DEVICES])  # lane w540-p4: the device indices are the last tail
    if (shape_count < 0 or n < -2 or schedule_count < 0 or n_devices < 0 or count != LM_TRAINER_WORDS + shape_count
            + slots + member_words_byte_slots(schedule_count) + n_devices):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LanguageModelTrainer member's NEW tails do not add up to its words")
    var devices = _device_tail(w, LM_TRAINER_WORDS + shape_count + slots + member_words_byte_slots(schedule_count),
                               n_devices)
    _parallel_admit(devices, Int(w[unsafe_offset=LM_W_SHARDS]), Int(w[unsafe_offset=LM_W_POOL]), Int(w[unsafe_offset=LM_W_SCHEDULE]), resident, step_result)
    var lean = byte_lm_options_check(resident, step_result)
    var shape = _spec_shape(w, shape_count, LM_TRAINER_WORDS)
    var total = shape.n_total()
    if n != total and not awaiting and not seeded:
        raise Error("ValueError: Byte-LM parameters has an unexpected shape")
    var mode = GLOBAL_NUMERIC_MODE
    var data = ByteCoreData(shape.words(), total, shape.n_tensors(), shape_count > 0, shape.profile(), mode, True)
    var first = LM_TRAINER_WORDS + shape_count
    if seeded:
        # drawn into the n_total buffer ByteCoreData made. The hook checked the seed; a raw mojolearn_member_new caller
        # gets the same refusal here
        var seed = w[unsafe_offset=first]
        if not (seed >= 0.0 and seed <= Float64(BYTE_INIT_SEED_MAX)) or Float64(Int(seed)) != seed:
            raise Error("ValueError: random_state must be an int in [0, 2**32 - 1] or None")
        byte_init_into(shape, UInt32(Int(seed)), data.parameters)
    elif not awaiting:
        # the constructor's one copy of the parameters: the float32 words the schema packed two a Float64 word, as
        # bytes
        data.parameters = member_words_take_f32(Int(w), first, total)
        var dest = _F32P(unsafe_from_address=Int(data.parameters.unsafe_ptr()))
        # the door's `training_words32_into` finite test (the schema hook ran it on the values; a raw
        # mojolearn_member_new caller gets the same refusal here: one parallel scan per construction)
        if all_finite_f32(dest, total) == 0:
            raise Error("ValueError: Byte-LM parameters must be finite float32")
    # (awaiting: `data.parameters` stays the unfilled n_total buffer ByteCoreData made; load_parameters writes every
    # float of it in place, the door's `training_words32_into(..., dest + offset)`, before any operation may run)
    var scalars = List[Float64](capacity=BYTE_CORE_SCALARS)
    var names = [String("lr"), String("beta1"), String("beta2"), String("eps"), String("weight_decay")]
    for i in range(5):  # small-loop(the five optimizer configuration scalars)
        scalars.append(byte_f32_value(w[unsafe_offset=1 + i], "Byte-LM " + names[i]))
    byte_optimizer_check(scalars)
    scalars.append(0.0)
    scalars.append(0.0)
    scalars.append(0.0)
    data.scalars = scalars^
    var schedule = member_words_take_text(Int(w), first + slots, schedule_count)
    # the schedule as the door keeps it (canonical) and its vocabulary against the shape's: the hook's checks again
    # for a raw mojolearn_member_new caller (once per construction; a canonical text is its own canonical form)
    data.schedule = byte_schedule_admit(schedule, shape.vocab())
    var core = ByteCoreTrainer(data^, byte_lm_route_entries(call[].route), resident, lean)
    var cell = LmTrainerCell(core^, shape^)
    cell.awaiting = awaiting
    var state = byte_lm_trainer_state(cell^)
    _parallel_settings(state, devices^, w)
    return state


def _gpu_thread_options(threaded: Int, threads: Int) raises:
    """threaded and threads choose the CPU threads of the host inference; a GPU column runs the forward on the GPU,
    so a setting it would record and not obey is refused in words (2026-12-17: a device setting is a route, never
    only a recorded word). threaded=True (the default) and threads=None are the GPU's own form."""
    comptime if not _CPU_COLUMN:
        if threaded == 0 or threads > 0:
            raise Error("ValueError: threaded=False and threads choose CPU threads; this model runs on the GPU "
                + "(device='gpu'): leave them at their defaults, or make it with device='cpu'")


def _new_inference(call: _CallPtr) raises -> Int:
    """LanguageModelTrainer.for_inference (NEW kind word 1; was LanguageModelInference, the CPU library
    only): a model with its parameters and no optimizer state, on this library's column (CPU or GPU)."""
    var count = call[].param_count
    if count < LM_INFERENCE_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: LanguageModelTrainer.for_inference takes " + String(LM_INFERENCE_WORDS)
            + " NEW words")
    var w = _words(call)
    var threaded = Int(w[unsafe_offset=1])
    var threads = Int(w[unsafe_offset=2])
    if Int(w[unsafe_offset=3]) == -1:
        # LanguageModelTrainer.for_inference_from_checkpoint(path) (grammar C56; NEW word 3 = -1): word 4
        # the path's byte count. threaded / threads are checked after the file is read (the old door's order); their
        # words come from training/byte_lm_schema.mojo `byte_lm_late_option_hook`
        return byte_lm_inference_from_checkpoint(_source(w, count, LM_INFERENCE_WORDS, Int(w[unsafe_offset=4])), threaded, threads,
                                                 call[].route)
    if threads < 0:
        threads = 0  # None: one per physical core (the host dispatch's 0)
    elif threads < 1 or threads > 1024:
        raise Error("ValueError: threads must be in [1, 1024]")
    if Int(w[unsafe_offset=5]) < MX_E4M3 or Int(w[unsafe_offset=5]) > MX_E2M1:
        raise Error("ValueError: element must be 'e4m3', 'e5m2' or 'e2m1'")
    var shape_count = Int(w[unsafe_offset=3])
    var n = Int(w[unsafe_offset=4])
    # lane lm2b: n = -1 is parameters=None (the dict of named tensors, packed low-bit ones included, follows by
    # load_parameters, query 25)
    var awaiting = n == -1
    var slots = 0 if awaiting else member_words_f32_slots(n)
    if shape_count < 0 or n < -1 or count != LM_INFERENCE_WORDS + shape_count + slots:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: LanguageModelTrainer.for_inference NEW tails do not add up to its words")
    var shape = _spec_shape(w, shape_count, LM_INFERENCE_WORDS)
    var total = shape.n_total()
    if n != total and not awaiting:
        raise Error("ValueError: parameters has an unexpected shape")
    var parameters = List[Float32]()
    if not awaiting:
        # the constructor's one copy of the parameters (float32 words packed two a Float64 word, as bytes)
        parameters = member_words_take_f32(Int(w), LM_INFERENCE_WORDS + shape_count, total)
        if all_finite_f32(_F32P(unsafe_from_address=Int(parameters.unsafe_ptr())), total) == 0:
            raise Error("ValueError: parameters must be finite")
    _gpu_thread_options(threaded, threads)
    var profile = _host_profile(shape)
    var cell = LmInferenceCell(shape^, parameters^, threaded, threads, profile^, byte_lm_route_entries(call[].route))
    cell.awaiting = awaiting
    cell.element = Int(w[unsafe_offset=5])
    return _inference_state(cell^)


def _host_profile(shape: ByteShape) raises -> String:
    """The CPU binding's profile of the shape (operation 4 of the host dispatch: `ByteConfig.profile()`, which is the
    shape's base profile and this binary's suffix)."""
    var cfg = ByteConfig(shape.d[0], shape.d[1], shape.d[2], shape.d[3], shape.d[4], shape.d[5], shape.d[6],
                         shape.d[7], shape.d[8], shape.chunked)
    return cfg.profile()


def _new_config(call: _CallPtr) raises -> Int:
    if call[].param_count != LM_CONFIG_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LanguageModelConfig member takes " + String(LM_CONFIG_WORDS) + " NEW words")
    var w = _words(call)
    var words = List[Int](capacity=10)
    for i in range(10):  # small-loop(the ten shape words)
        words.append(Int(w[unsafe_offset=1 + i]))
    return _config_state(byte_shape_of_words(words, 0))


# ================================================================ ids and options

from core.member_call_words import member_option as _option


def _option_lengths(call: _CallPtr, first: Int, batch: Int, length: Int) raises -> List[Int]:
    """The `lengths` option (words first: given, first + 1: count, then the values): `byte_lm_lengths`' refusals, or
    every row at `length` when not given."""
    var sizes = List[Int](length=batch, fill=length)
    if _option(call, first, 0.0) == 0.0:
        return sizes^
    var count = Int(_option(call, first + 1, 0.0))
    if count != batch or call[].param_count < first + 2 + count:
        raise Error("ValueError: one length is required per batch row")
    var words = _F64P(unsafe_from_address=call[].params)
    for i in range(batch):  # small-loop(batch: one admitted length per row)
        var value = words[unsafe_offset=first + 2 + i]
        if value != Float64(Int(value)):
            raise Error("TypeError: lengths entries must be integers")
        var word = Int(value)
        if word < 1 or word > length:
            raise Error("ValueError: lengths must be in [1, L]")
        sizes[i] = word
    return sizes^


def _is_signed(code: Int) -> Bool:
    return code == MEMBER_I32 or code == MEMBER_I64 or code == MEMBER_I8


def _is_integer(code: Int) -> Bool:
    return _is_signed(code) or code == MEMBER_U8 or code == MEMBER_U32


def _item(code: Int) -> Int:
    if code == MEMBER_I64:
        return 8
    if code == MEMBER_I32 or code == MEMBER_U32:
        return 4
    return 1


def _ids_into(x: MemberMatrix, rows: Int, cols: Int, mut dst: List[Int32]) -> Bool:
    """The rows x cols integer ids of `x` (any of its strides and layouts) narrowed into `dst` as C-order int32 words
    (core/admitted_ids.mojo `admitted_ids_i32`, the door's copy, split across the host cores); False when an id lies
    outside int32 (its word saturated, refused by position later)."""
    var code = x.dtype & MEMBER_DTYPE_MASK
    var item = _item(code)
    dst.resize(rows * cols, Int32(0))
    var column_major = (x.dtype & 256) != 0
    var s0 = (x.stride if x.stride > 0 else cols) * item
    var s1 = item
    if column_major:
        s0 = item
        s1 = rows * item
    var first = x.data + x.offset * s0
    return admitted_ids_i32(first, s0, s1, rows, cols, item, _is_signed(code), False,
                            _I32P(unsafe_from_address=Int(dst.unsafe_ptr())))


def _devices_rows_words(shards: Int, batch: Int) -> String:
    """The devices' part of an ids refusal (built only when refusing): a step's rows and each shard's."""
    if shards <= 0:
        return String("")
    return (String(": with devices a step holds logical_shards (") + String(shards) + ") * batch (" + String(batch)
            + ") rows, shard k the rows k * batch to (k + 1) * batch")


def _train_ids(x: MemberMatrix, steps_call: Bool, shape: ByteShape, mut scratch: List[Int32],
               shards: Int) raises -> Tuple[Int, Int]:
    """The door's `_ids` / `_ids_steps`: int32 ids of exactly (rows, length + 1), or (n_steps, rows, length + 1)
    for train_steps; refused in its words. Dense int32 ids are read IN PLACE (the door copies them; the core reads
    them during the call only); any other layout is copied once into the cell's scratch. Returns (address, n_steps).
    `rows` is the model's batch, or logical_shards * batch for a trainer made with devices (`shards` > 0; 0 without),
    whose refusal says so (audit w540-p4a: the ONE ids admission of both; the lane's `_parallel_ids` was a second copy
    of this body; one multiply more per call). A
    strided, Fortran-order or stride-0 caller array reaches here already admitted at the C boundary
    (capi/mojolearn_core_capi.mojo `_strided_in`, core/admission_array.mojo: by pointer when C-dense, else ONE C-order
    copy; a column-major view keeps MEMBER_LAYOUT_COLUMN_MAJOR, which `_ids_into` reads), so no layout is misread."""
    if (x.dtype & MEMBER_DTYPE_MASK) != MEMBER_I32 or x.home != MEMBER_HOME_HOST or not x.given():
        raise Error("TypeError: Byte-LM ids must be a int32 array (a NumPy array, an array.array or a mojolearn Array)")
    var rows = shape.batch() * max(shards, 1)
    var cols = shape.length() + 1
    var n_steps = 1
    if steps_call:
        # rank 3 arrives as rows n_steps x (batch * (length + 1)) (C23); its middle extent is the shape's batch, so
        # `x.steps` (which a caller of rank-2 form leaves 0) is not read
        if x.cols != rows * cols or x.rows < 1 or x.rows > BYTE_CORE_MAX_STEP:
            raise Error("ValueError: Byte-LM train_steps ids requires shape (n_steps, " + String(rows) + ", "
                        + String(cols) + ") with n_steps >= 1" + _devices_rows_words(shards, shape.batch()))
        n_steps = x.rows
    elif x.rows != rows or x.cols != cols or x.steps > 1:
        raise Error("ValueError: Byte-LM ids requires finite shape (" + String(rows) + ", " + String(cols) + ")"
                    + _devices_rows_words(shards, shape.batch()))
    var width = rows * cols if steps_call else cols
    if (x.dtype & 256) == 0 and x.stride == width and x.offset == 0:
        return (x.data, n_steps)
    _ = _ids_into(x, n_steps if steps_call else rows, width, scratch)
    return (Int(scratch.unsafe_ptr()), n_steps)


def _token_refusal(error: Error, vocab: Int) -> Error:
    """One text on every route (the door's lane gs-fix-2 rule)."""
    var text = String(error)
    # audit w452a: the CPU column's host session refuses the same ids (a -100 target too: a training step admits no
    # ignored target on either column) in its own words, "token id outside [0, vocab)"; both now give the one text
    if not text.startswith("ValueError:") and (text.find(BYTE_CORE_TOKEN_REFUSAL) >= 0
                                                or text.find("byte LM: token id outside [0, vocab)") >= 0):
        return Error("ValueError: byte LM: token id outside [0, vocab), vocab = " + String(vocab))
    # the door's ladder answers a bare core text as ValueError (the host session's "byte LM: token id outside
    # [0, vocab)"); a refusal of the C library names its class first
    return byte_value_error(error)


# ================================================================ THE DEVICES (lane w540-p4, NO_DUPLICATES P4)
#
# A trainer made with `devices` (module note THE DEVICES): its training cell is built once and kept; every function
# here runs only for such a trainer (a trainer without devices reaches none of them: one compare of its device count).

def _device_tail(w: _F64P, first: Int, count: Int) raises -> List[Int]:
    """The device indices packed after the tails (training/byte_lm_schema.mojo `_devices_words`): whole, nonnegative.
    Distinctness is the training cell's check (its words), as the old class's."""
    var out = List[Int](capacity=max(count, 0))
    for i in range(count):  # small-loop(the trainer's device indices, once per construction)
        var value = w[unsafe_offset=first + i]
        var index = Int(value)
        if Float64(index) != value or index < 0:
            raise Error("ValueError: devices must be distinct nonnegative integer indices")
        out.append(index)
    return out^


def _parallel_admit(devices: List[Int], shards: Int, pool: Int, schedule: Int, resident: Int,
                    step_result: Int) raises:
    """The settings' cross rules, refused in words, never ignored: logical_shards, pool_optimizer and schedule exist
    with devices only; with devices the training state stays on the devices between steps (resident=False refused) and
    a step answers no pre-update gradient (step_result='full' refused: export_gradients reads the reduced one). The
    old class's own rules (counts, the pooled-optimizer rule, the model-pool rule) are the cell's, at its build."""
    if len(devices) == 0:
        if shards != 1 or pool != -1 or schedule != 0:
            raise Error("ValueError: logical_shards, pool_optimizer and schedule apply with devices only: pass "
                        + "devices=[...] to train on several devices")
        return
    if resident == 0:
        raise Error("ValueError: resident=False is not served with devices: the devices keep the training state "
                    + "between steps")
    if step_result == 0:
        raise Error("ValueError: step_result='full' is not served with devices: export_gradients() returns the "
                    + "reduced gradient of the last step")


def _parallel_settings(state: Int, var devices: List[Int], w: _F64P) raises:
    """Keep a new trainer's devices settings and build its training cell once (a parameters=None trainer builds it
    after load_parameters). A refused build frees the new state and raises in the cell's words (the old class's
    construction refusals: the shard count, the device indices, the pooled optimizer, the model pool)."""
    if len(devices) == 0:
        return
    var c = _trainer(state)
    c[].devices = devices^
    c[].logical_shards = Int(w[unsafe_offset=LM_W_SHARDS])
    c[].pool = Int(w[unsafe_offset=LM_W_POOL])
    c[].schedule = Int(w[unsafe_offset=LM_W_SCHEDULE])
    if c[].awaiting:
        return
    try:
        _parallel_build(state)
    except error:
        _free(state)
        raise error^


def _parallel_build(state: Int) raises:
    """The training cell from this trainer's own state (one copy of it, as the old class's construction made), on its
    devices with its settings. Its session places nothing until the first call that needs it."""
    var c = _trainer(state)
    var words: List[Int] = [BP_NEW, state, c[].logical_shards, 1 if c[].pool >= 0 else 0, 1 if c[].pool == 1 else 0,
                            c[].schedule, len(c[].devices)]
    for i in range(len(c[].devices)):  # small-loop(the trainer's device indices, once per build)
        words.append(c[].devices[i])
    c[].parallel = byte_parallel_call(words)
    c[].synced_step = c[].core.data.completed
    c[].rate_changed = False
    c[].has_shard_losses = False


def _parallel_rebuild(state: Int) raises:
    """load_state_dict / load_parameters of a trainer made with devices: the old cell freed, a new one built from the
    replacement state (its session reopens at the next call)."""
    var c = _trainer(state)
    if c[].parallel != 0:
        _parallel_free(c[].parallel)
        c[].parallel = 0
    _parallel_build(state)


def _parallel_free(cell: Int):
    """The training cell freed (its sessions closed quietly). Never raises."""
    try:
        var words: List[Int] = [BP_FREE, cell]
        _ = byte_parallel_call(words)
    except:
        pass


def _parallel_cell(c: _TrainerPtr) raises -> Int:
    if c[].parallel == 0:
        if c[].awaiting:
            raise Error(_awaiting_text())
        raise Error("RuntimeError: mojolearn core: this LanguageModelTrainer holds no devices training cell")
    return c[].parallel


def byte_lm_parallel_cell_of(state: Int) raises -> Int:
    """The training cell of a trainer made with devices (training/seam_byte_lm_state.mojo `byte_lm_parallel_cell`: a
    cross_vendor.Worker's `trainer`, state_hash(trainer=); was the retired multi-device byte LM trainer class's cell)."""
    var c = _trainer(state)
    if c[].parallel == 0:
        raise Error("ValueError: cross_vendor: trainer must be a LanguageModelTrainer made with devices; Python "
                    + "trainer protocols are not accepted")
    return c[].parallel


def _parallel_sync(state: Int) raises:
    """THIS trainer's own state takes the training cell's committed state (state_dict's export of the one model, then
    the trainer's load_state_dict of it), so every read that runs on it (module note THE DEVICES) answers the model the
    devices trained. Once per committed step or rate change: an unchanged cell costs one word read."""
    var c = _trainer(state)
    if c[].parallel == 0:
        return
    var cell = c[].parallel
    var info: List[Int] = [BP_INFO, cell, BP_INFO_STEP]
    var step = byte_parallel_call(info)
    if step == c[].synced_step and not c[].rate_changed:
        return
    var n = c[].core.data.n_total
    var nt = c[].core.data.n_tensors
    var p = List[Float32](length=n, fill=0.0)
    var m = List[Float32](length=n, fill=0.0)
    var v = List[Float32](length=n, fill=0.0)
    var f = List[Int32](length=nt, fill=0)
    var text = List[UInt8]()
    var words: List[Int] = [BP_STATE, cell, Int(p.unsafe_ptr()), Int(m.unsafe_ptr()), Int(v.unsafe_ptr()),
                            Int(f.unsafe_ptr()), Int(Pointer(to=text))]
    _ = byte_parallel_call(words)
    byte_lm_trainer_load_state(state, _text_of_bytes(text), MemberMatrix(Int(p.unsafe_ptr()), n, 1, MEMBER_F32),
                               MemberMatrix(Int(m.unsafe_ptr()), n, 1, MEMBER_F32),
                               MemberMatrix(Int(v.unsafe_ptr()), n, 1, MEMBER_F32),
                               MemberMatrix(Int(f.unsafe_ptr()), nt, 1, MEMBER_I32))
    # read through their addresses above (AGENTS.md part 6)
    _ = len(p)
    _ = len(m)
    _ = len(v)
    _ = len(f)
    _ = len(text)
    c[].synced_step = step
    c[].rate_changed = False


def _row_weighted_mean(losses: List[Float64], rows_each: Int) -> Float64:
    """THE ONE LOSS of a step with devices (module note THE DEVICES): sum_k(rows_k * loss_k) / sum_k(rows_k) over the
    shards in shard order (every shard holds the model's batch rows, so rows_k = rows_each). Each product is formed
    into its own word before it is added, in a fixed order with no fused multiply-add: the same bits on every column.
    Worked: two shards of one row each with shard losses a and b answer (1 * a + 1 * b) / 2."""
    var total = Float64(0.0)
    var rows = Float64(0.0)
    for k in range(len(losses)):  # small-loop(the step's logical shards)
        # audit w540-p4a: the product PINNED (checks/numerics.mojo `identical_mul64`: no code generator fuses it into
        # the add below), so x86-64 and Arm hosts answer the same bits; a plain `*` was only a separate word by hope
        var product = identical_mul64(Float64(rows_each), losses[k])
        total = total + product
        rows = rows + Float64(rows_each)
    return total / rows


def _parallel_ids(c: _TrainerPtr, x: MemberMatrix, steps_call: Bool) raises -> Tuple[Int, Int]:
    """train_step's ids with devices: int32 of exactly (logical_shards * batch, length + 1) (train_steps: (n_steps,
    logical_shards * batch, length + 1)), refused in words; dense int32 read in place, else copied once into the
    cell's scratch. Returns (address, n_steps). The one ids admission (`_train_ids`) with the devices' row count."""
    return _train_ids(x, steps_call, c[].shape, c[].ids, c[].logical_shards)


def _parallel_steps(c: _TrainerPtr, base: Int, n_steps: Int, steps_call: Bool) raises -> Tuple[Float64, Int]:
    """`n_steps` committed steps on the devices over the rows at `base` (each step's logical_shards * batch rows in
    row order); the shard losses kept (`shard_losses_`), train_steps' per-step losses in its block. (loss, step)."""
    var cell = _parallel_cell(c)
    var shards = c[].logical_shards
    var batch = c[].shape.batch()
    var cells = shards * batch * (c[].shape.length() + 1)
    c[].shard_losses.resize(shards, 0.0)
    var loss_address = 0
    if steps_call:
        loss_address = c[].blocks.sized(LM_B_LOSSES, n_steps, 0, MEMBER_F32, 4)
    var committed = 0
    var loss = Float64(0.0)
    for k in range(n_steps):  # driver-loop: over train_steps' steps (each one committed step on every device)
        var words: List[Int] = [BP_STEP, cell, base + k * cells * 4, Int(c[].shard_losses.unsafe_ptr())]
        try:
            committed = byte_parallel_call(words)
        except error:
            raise _token_refusal(error, c[].shape.vocab())
        loss = _row_weighted_mean(c[].shard_losses, batch)
        if steps_call:
            _F32P(unsafe_from_address=loss_address)[unsafe_offset=k] = Float32(loss)
    c[].has_shard_losses = True
    return (loss, committed)


def _parallel_train(state: Int, call: _CallPtr, steps_call: Bool) raises -> Float64:
    """train_step / train_steps with devices (module note THE DEVICES): the base's outputs, ONE loss a step."""
    var c = _trainer(state)
    var admitted = _parallel_ids(c, call[].x, steps_call)
    var stepped = _parallel_steps(c, admitted[0], admitted[1], steps_call)
    c[].blocks.scalar_f64(LM_B_LOSS, stepped[0])
    c[].blocks.scalar_i64(LM_B_STEP, stepped[1])
    c[].blocks.scalar_i64(LM_B_COMPLETED, stepped[1])
    c[].blocks.scalar_i64(LM_B_NEXT_INDEX, stepped[1])
    c[].blocks.empty(LM_B_FLAGS, MEMBER_I32)
    c[].blocks.empty(LM_B_FLAT, MEMBER_F32)
    return stepped[0]


def _parallel_train_from(state: Int, call: _CallPtr) raises:
    """train_step_from(batches, steps) with devices: the cell gathers one batch per logical shard (steps[k]), then one
    committed step as train_step's; RESULT fields loss (the row-weighted mean) and completed_steps."""
    var c = _trainer(state)
    var cell = _parallel_cell(c)
    var gather: List[Int] = [BP_GATHER, cell, Int(call)]
    var base = byte_parallel_call(gather)
    var stepped = _parallel_steps(c, base, 1, False)
    # two scalar fields (rank 0: rows 1, cols 0), their eight bytes written in place (integration finding 2026-12-20:
    # core/member_result.mojo `member_result_array` pulled about 8,000 core lines of labels, sparse and parallel
    # machinery into the lmbyte unit for two words)
    var loss = List[UInt8](length=8, fill=UInt8(0))
    _F64P(unsafe_from_address=Int(loss.unsafe_ptr()))[unsafe_offset=0] = stepped[0]
    var step = List[UInt8](length=8, fill=UInt8(0))
    _I64P(unsafe_from_address=Int(step.unsafe_ptr()))[unsafe_offset=0] = Int64(stepped[1])
    var sink = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=call[].result_sink)
    sink[].append(ResultArray(String("loss"), MEMBER_F64, 0, 1, 0, loss^))
    sink[].append(ResultArray(String("completed_steps"), MEMBER_I64, 0, 1, 0, step^))


def _parallel_query(state: Int, call: _CallPtr, query: Int) raises -> Tuple[Bool, Float64]:
    """A method of a trainer made with devices (module note THE DEVICES): (True, value) when answered here; (False, 0)
    when the ordinary method runs next (on this trainer's state, synced first, or a load that rebuilds the cell)."""
    var c = _trainer(state)
    if query == LM_Q_TRAIN_STEP:
        return (True, _parallel_train(state, call, False))
    if query == LM_Q_TRAIN_STEPS:
        return (True, _parallel_train(state, call, True))
    if query == LM_Q_EXPORT_GRADIENTS:
        var cell = _parallel_cell(c)
        var flat = c[].blocks.sized(LM_B_FLAT, c[].core.data.n_total, 0, MEMBER_F32, 4)
        var words: List[Int] = [BP_GRADIENTS, cell, flat]
        _ = byte_parallel_call(words)
        return (True, 0.0)
    if query == LM_Q_EXPORT_STATE:
        var cell = _parallel_cell(c)
        var n = c[].core.data.n_total
        var nt = c[].core.data.n_tensors
        var p = c[].blocks.sized(LM_B_PARAMETERS, n, 0, MEMBER_F32, 4)
        var m = c[].blocks.sized(LM_B_M, n, 0, MEMBER_F32, 4)
        var v = c[].blocks.sized(LM_B_V, n, 0, MEMBER_F32, 4)
        var f = c[].blocks.sized(LM_B_STATE_FLAGS, nt, 0, MEMBER_I32, 4)
        var text = List[UInt8]()
        var words: List[Int] = [BP_STATE, cell, p, m, v, f, Int(Pointer(to=text))]
        _ = byte_parallel_call(words)
        c[].blocks.bytes_text(LM_B_STATE_TEXT, text)
        return (True, 0.0)
    if query == LM_Q_CLOSE:
        if c[].parallel != 0:
            var words: List[Int] = [BP_QUERY, c[].parallel, Int(call), LM_Q_DEVICES_CLOSE]
            _ = byte_parallel_call(words)
        byte_core_suspend(c[].core)
        return (True, 0.0)
    if query == LM_Q_LOAD_STATE or query == LM_Q_LOAD_PARAMETERS:
        return (False, 0.0)  # the ordinary load, then `_parallel_rebuild` (`_trainer_query`)
    if query == LM_Q_TRAIN_STEP_FROM:
        _parallel_train_from(state, call)
        return (True, 0.0)
    if query >= LM_Q_DEVICES_FIRST and query <= LM_Q_DEVICES_LAST:
        var cell = _parallel_cell(c)
        var words: List[Int] = [BP_QUERY, cell, Int(call), query]
        _ = byte_parallel_call(words)
        if query == 44:
            c[].rate_changed = True  # set_lr: the next read takes the new rate
        return (True, 0.0)
    _parallel_sync(state)
    return (False, 0.0)


# ================================================================ the trainer's methods

def _step_result(mut c: LmTrainerCell, expected: Int, loss: Float64, full: Bool):
    """PACK of a training step (the door's `_step_result`): loss, step, completed_steps, next_batch_index; the flags
    of a lean step (a copy of n_tensors words into the kept block), or the full step's flat gradient (written in place
    by the step)."""
    c.blocks.scalar_f64(LM_B_LOSS, loss)
    c.blocks.scalar_i64(LM_B_STEP, expected)
    c.blocks.scalar_i64(LM_B_COMPLETED, expected)
    c.blocks.scalar_i64(LM_B_NEXT_INDEX, expected)
    if full:
        c.blocks.empty(LM_B_FLAGS, MEMBER_I32)
    else:
        c.blocks.empty(LM_B_FLAT, MEMBER_F32)
        var tensors = c.core.data.n_tensors
        var base = c.blocks.sized(LM_B_FLAGS, tensors, 0, MEMBER_I32, 4)
        if tensors > 0:
            unsafe_memcpy(dest=_I32P(unsafe_from_address=base), src=_I32P(unsafe_from_address=Int(c.core.data.flags.unsafe_ptr())),
                          count=tensors)


def _named_addresses(c: LmTrainerCell, flat: Int) -> List[Int]:
    """The per-tensor gradient outputs as views into the one flat block (the door allocated one Array per tensor; the
    C form serves the named split as the flat vector and the registry's offsets, module note of lm_byte.json)."""
    var sizes = c.shape.sizes()
    var named = List[Int](capacity=len(sizes))
    var offset = 0
    for i in range(len(sizes)):  # driver-loop: one address per model parameter tensor
        named.append(flat + offset * 4)
        offset += sizes[i]
    return named^


def _train(state: Int, call: _CallPtr, train: Bool, steps_call: Bool) raises -> Float64:
    """train_step / train_steps / evaluate: one native call (the door's `byte_lm_train_step`, `_run_resident`,
    `_run_stateless`, `_run_steps`)."""
    var c = _trainer(state)
    var admitted = _train_ids(call[].x, steps_call, c[].shape, c[].ids, 0)
    var tokens = admitted[0]
    var n_steps = admitted[1]
    var vocab = c[].shape.vocab()
    var full = train and not c[].core.lean
    var named = List[Int]()
    var flat = 0
    var resident = byte_core_is_resident(c[].core)
    if full:
        flat = c[].blocks.sized(LM_B_FLAT, c[].core.data.n_total, 0, MEMBER_F32, 4)
        # CARE (audit-lm, leftovers): the C form serves the flat gradient only. Neither the stateless entry nor the
        # resident step (host and GPU operation 1, named outputs optional since 2026-12-07) needs the per-tensor
        # outputs, so no step scatters a second copy of every gradient word that no caller reads; `named` stays
        # empty (export_gradients(named=True) still writes the named views on request).
    var loss_address = Int(c[].core.loss.unsafe_ptr())
    if steps_call:
        loss_address = c[].blocks.sized(LM_B_LOSSES, n_steps, 0, MEMBER_F32, 4)
    var expected = 0
    try:
        if resident:
            byte_core_require_live(c[].core)
            expected = byte_core_step(c[].core, tokens, n_steps, train, loss_address, flat, named)
        else:
            var kept = train and c[].core.lean
            var sizes = List[Int]()
            if kept:
                sizes = c[].shape.sizes()
            var cells = c[].shape.batch() * (c[].shape.length() + 1)
            for k in range(n_steps):  # driver-loop: over the stateless route's steps (each one whole-state native call, the door's loop)
                expected = byte_core_stateless_step(c[].core, tokens + k * cells * 4, train, kept,
                                                    loss_address + (k * 4 if steps_call else 0), flat, named, sizes)
    except error:
        raise _token_refusal(error, vocab)
    var last = Float64(_F32P(unsafe_from_address=loss_address)[unsafe_offset=n_steps - 1])
    _ = named^
    if not train:
        return last
    _step_result(c[], expected, last, full)
    return last


def _logits(state: Int, call: _CallPtr, next_bytes: Bool) raises:
    """logits / next_bytes (the door's `byte_lm_logits`): the ids cast to int32 (any integer dtype), the bounds, the
    ragged lengths; the resident forward or its device greedy pick, else the stateless forward and the host argmax."""
    var c = _trainer(state)
    var x = call[].x
    var vocab = c[].shape.vocab()
    if not x.given() or x.steps > 1:
        raise Error("ValueError: ids must be [batch, 1.." + String(c[].shape.length()) + "]")
    if not _is_integer(x.dtype & MEMBER_DTYPE_MASK):
        raise Error("TypeError: ids must be an integer array")
    var batch = x.rows
    var length = x.cols
    if batch < 1 or batch > 1024 or length < 1 or length > c[].shape.length() or batch * length > 268435456 // vocab:
        raise Error("ValueError: Byte-LM logits input shape exceeds its admitted bounds")
    _ = _ids_into(x, batch, length, c[].ids)
    var sizes = _option_lengths(call, 0, batch, length)
    var ragged = _option(call, 0, 0.0) != 0.0
    var token_address = Int(c[].ids.unsafe_ptr())
    if ragged:
        c[].padded.resize(batch * length, Int32(0))
        for i in range(batch * length):  # small-loop(the padded ids are zero before the row prefixes)
            c[].padded[i] = Int32(0)
        neural_copy_row_prefixes(Int(c[].padded.unsafe_ptr()), token_address, sizes, batch, length, 1)
        token_address = Int(c[].padded.unsafe_ptr())
    var resident = byte_core_is_resident(c[].core)
    # A GPU column answers on the device (2026-12-17; AGENTS.md "The GPU path"): the next byte is picked there and a
    # ragged batch's logits are masked there, on the resident session (operations 6 and 2 with the row lengths) and
    # on the stateless route alike (operation 7's five-descriptor form); only the answer is downloaded. The CPU
    # column's host session picks the next byte itself (operation 6) and masks the logits here
    var device_answer = not _CPU_COLUMN
    var direct_next = next_bytes and (resident or device_answer)
    var device_mask = ragged and not next_bytes and device_answer
    var lengths_address = 0
    if ragged and (direct_next or device_mask):
        c[].lengths.resize(batch, Int32(0))
        for row in range(batch):  # small-loop(batch: one admitted length per row)
            c[].lengths[row] = Int32(sizes[row])
        lengths_address = Int(c[].lengths.unsafe_ptr())
    var expected = batch if direct_next else batch * length * vocab
    var output = 0
    # CARE (audit-lm): full-batch logits go straight into the kept RESULT block (the old code wrote the kept scratch
    # and copied all b*l*V words into the block once more per call); a GPU column's masked ragged logits too
    var into_block = not next_bytes and (not ragged or device_mask)
    if direct_next:
        output = c[].blocks.sized(LM_B_NEXT, batch, 0, MEMBER_I32, 4)
    elif into_block:
        output = c[].blocks.sized(LM_B_LOGITS, batch, length * vocab, MEMBER_F32, 4)
        c[].blocks.steps[LM_B_LOGITS] = length
    else:
        c[].logits.resize(expected, Float32(0))
        output = Int(c[].logits.unsafe_ptr())
    var written = 0
    if resident:
        written = byte_core_logits(c[].core, token_address, output, lengths_address, direct_next, batch, length)
    else:
        written = byte_core_logits_stateless(c[].core, token_address, output, batch, length, device_answer,
                                             lengths_address,
                                             BYTE_LM_ANSWER_NEXT if direct_next else BYTE_LM_ANSWER_LOGITS)
    if written != expected:
        raise Error("RuntimeError: byte LM returned an unexpected number of logits")
    if next_bytes:
        var indices = byte_core_next_indices(output, direct_next, sizes, batch, length, vocab)
        var base = c[].blocks.sized(LM_B_NEXT, batch, 0, MEMBER_I64, 8)
        unsafe_memcpy(dest=_I64P(unsafe_from_address=base), src=_I64P(unsafe_from_address=Int(indices.unsafe_ptr())),
                      count=batch)
        _ = indices^
        return
    if ragged and not device_mask:
        var base = c[].blocks.sized(LM_B_LOGITS, batch, length * vocab, MEMBER_F32, 4)
        c[].blocks.steps[LM_B_LOGITS] = length
        var dst = _F32P(unsafe_from_address=base)
        for i in range(expected):  # small-loop(padding positions are +0.0 before the row prefixes)
            dst[unsafe_offset=i] = Float32(0)
        neural_copy_row_prefixes(base, output, sizes, batch, length, vocab)


def _export_gradients(state: Int, call: _CallPtr) raises:
    var c = _trainer(state)
    byte_core_gradients_check(c[].core)
    var named = _option(call, 0, 1.0) != 0.0
    var flat = c[].blocks.sized(LM_B_FLAT, c[].core.data.n_total, 0, MEMBER_F32, 4)
    var addresses = List[Int]()
    var sizes = List[Int]()
    if named:
        # the named outputs: views into a second flat buffer the door's per-tensor arrays were (the session writes
        # both; the C form serves the flat vector, which holds the same words in registry order)
        c[].grads.resize(c[].core.data.n_total, Float32(0))
        addresses = _named_addresses(c[], Int(c[].grads.unsafe_ptr()))
        sizes = c[].shape.sizes()
    byte_core_export_gradients(c[].core, flat, addresses, sizes)


def _host_copy(source: Int, n: Int, target: Int, name: String) raises:
    """`_host_copy`: one host state buffer copied with the finite check the export has always applied."""
    if n > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=target), src=_F32P(unsafe_from_address=source), count=n)
        var all_finite = True
        var dst = _F32P(unsafe_from_address=target)
        for i in range(n):  # cpu-route: the export's finite check of one state buffer (the door's training_copy_f32)
            var value = dst[unsafe_offset=i]
            if value != value or value - value != value - value:
                all_finite = False
        if not all_finite:
            raise Error("ValueError: " + name + " must be finite float32")


def byte_lm_export_snapshot(mut c: LmTrainerCell) raises:
    """`export_state()` (the door's `_export_snapshot`): an open session downloads its state into the four blocks (one
    export, the device keeps its state); a closed trainer's buffers are copied once each. The metadata as canonical
    JSON text in the `state` block."""
    byte_core_require_live(c.core)
    var n = c.core.data.n_total
    var tensors = c.core.data.n_tensors
    var p = c.blocks.sized(LM_B_PARAMETERS, n, 0, MEMBER_F32, 4)
    var m = c.blocks.sized(LM_B_M, n, 0, MEMBER_F32, 4)
    var v = c.blocks.sized(LM_B_V, n, 0, MEMBER_F32, 4)
    var f = c.blocks.sized(LM_B_STATE_FLAGS, tensors, 0, MEMBER_I32, 4)
    if c.core.session_open:
        var flags = _I32P(unsafe_from_address=f)
        for i in range(tensors):  # small-loop(the flags start at zero: the export writes the session's own count)
            flags[unsafe_offset=i] = Int32(0)
        byte_core_export(c.core, p, m, v, f, False)
    else:
        _host_copy(Int(c.core.data.parameters.unsafe_ptr()), n, p, "parameters")
        _host_copy(Int(c.core.data.m.unsafe_ptr()), n, m, "m")
        _host_copy(Int(c.core.data.v.unsafe_ptr()), n, v, "v")
        if tensors > 0:
            unsafe_memcpy(dest=_I32P(unsafe_from_address=f), src=_I32P(unsafe_from_address=Int(c.core.data.flags.unsafe_ptr())),
                          count=tensors)
    c.blocks.bytes_text(LM_B_STATE_TEXT, byte_state_text(c.core.data, c.shape, False, 0, 0, 0, 0))


def _parameters_attribute(mut c: LmTrainerCell) raises:
    """`parameters_`: an open session's download (an export of the whole state, as the door's), else the host copy;
    a lost session refuses."""
    if c.core.session_open:
        byte_lm_export_snapshot(c)
        var n = c.core.data.n_total
        var base = c.blocks.sized(LM_B_PARAMETERS_ATTR, n, 0, MEMBER_F32, 4)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=base),
                      src=_F32P(unsafe_from_address=Int(c.blocks.data[LM_B_PARAMETERS].unsafe_ptr())), count=n)
        return
    if c.core.lost:
        raise Error("RuntimeError: Byte-LM session lost; restore state before exporting parameters")
    var n = c.core.data.n_total
    var base = c.blocks.sized(LM_B_PARAMETERS_ATTR, n, 0, MEMBER_F32, 4)
    _host_copy(Int(c.core.data.parameters.unsafe_ptr()), n, base, "parameters")


def _json_text_value(text: String) -> String:
    var out = List[UInt8]()
    json_escape_into(out, text)
    var value = String(StringSlice(unsafe_from_utf8=Span(out)))
    _ = len(out)
    return value^


def _stage_report(mut c: LmTrainerCell) raises:
    """`attention_stage_report()` (the door's `_attention_stage_report`) as canonical JSON text (keys sorted); an
    empty block is Python's None."""
    var info = byte_core_stage_info(c.core)
    if len(info) < 10:
        c.blocks.empty(LM_B_REPORT, LM_TEXT)
        return
    var keys = List[String]()
    var values = List[String]()
    var fwd = info[4]
    var aexp = info[5]
    var bwd = info[6]
    keys.append("forward_eager_cells")
    values.append(String(fwd))
    keys.append("forward_aexp_cells")
    values.append(String(aexp))
    keys.append("backward_eager_cells")
    values.append(String(bwd))
    keys.append("forward_eager_bytes")
    values.append(String(fwd * 4))
    keys.append("forward_aexp_bytes")
    values.append(String(aexp * 4))
    keys.append("backward_eager_bytes")
    values.append(String(bwd * 4))
    keys.append("eager_bytes")
    values.append(String((fwd + bwd) * 4))
    keys.append("total_bytes")
    values.append(String((fwd + aexp + bwd) * 4))
    keys.append("layers_grown_forward")
    values.append(String(info[7]))
    keys.append("layers_grown_backward")
    values.append(String(info[8]))
    keys.append("layers_full_aexp")
    values.append(String(info[9]))
    var layers = c.shape.layers()
    keys.append("layers")
    values.append(String(layers))
    if len(info) >= 12:
        var forward = info[10]
        var backward = info[11]
        keys.append("stage_lists")
        values.append("[" + String(forward) + "," + String(backward) + "]")
        layers = min(layers, min(forward, backward))
    if len(info) >= 12 + 3 * layers:
        var names = [String("NOT_ATTEMPTED"), String("FUSED_RAN"), String("FUSED_REFUSED_REGIME"),
                     String("FUSED_CORNER"), String("FUSED_SKIPPED_STICKY")]
        for offset in range(2):  # driver-loop: over forward and backward status fields
            var list = String("[")
            var counts = List[Int](length=5, fill=0)
            for layer in range(layers):  # driver-loop: over admitted layer metadata
                var code = info[12 + 3 * layer + offset]
                if layer:
                    list += ","
                list += String(code)
                if code >= -1 and code <= 3:
                    counts[code + 1] += 1
            # the counts dictionary with its keys in sorted order
            var mapped = String("{\"FUSED_CORNER\":" + String(counts[3]) + ",\"FUSED_RAN\":" + String(counts[1])
                + ",\"FUSED_REFUSED_REGIME\":" + String(counts[2]) + ",\"FUSED_SKIPPED_STICKY\":" + String(counts[4])
                + ",\"NOT_ATTEMPTED\":" + String(counts[0]) + "}")
            _ = names[0]
            var key = String("forward_status" if offset == 0 else "backward_status")
            keys.append(key)
            values.append(list + "]")
            keys.append(key + "_counts")
            values.append(mapped)
        var materialized = String("[")
        for layer in range(layers):  # driver-loop: over admitted layer metadata
            if layer:
                materialized += ","
            materialized += "true" if info[14 + 3 * layer] != 0 else "false"
        keys.append("attn_materialized")
        values.append(materialized + "]")
    if len(info) > 12 + 3 * layers:
        keys.append("exact_tail_guard")
        values.append("true" if info[12 + 3 * layers] != 0 else "false")
    if len(info) > 14 + 3 * layers:
        keys.append("release_eager")
        values.append("true" if info[13 + 3 * layers] != 0 else "false")
        keys.append("released_eager_bytes")
        values.append(String(info[14 + 3 * layers] * 4))
    if len(info) >= 16 + 4 * layers:
        keys.append("sticky_eager")
        values.append("true" if info[15 + 3 * layers] != 0 else "false")
        var preferred = String("[")
        for layer in range(layers):  # driver-loop: over admitted layer metadata
            if layer:
                preferred += ","
            preferred += "true" if info[16 + 3 * layers + layer] != 0 else "false"
        keys.append("layers_prefer_eager")
        values.append(preferred + "]")
    if len(info) >= 17 + 5 * layers:
        keys.append("repair_masked_tail")
        values.append("true" if info[16 + 4 * layers] != 0 else "false")
        var sites = String("[")
        for layer in range(layers):  # driver-loop: over admitted layer metadata
            if layer:
                sites += ","
            sites += String(info[17 + 4 * layers + layer])
        keys.append("backward_repair_sites")
        values.append(sites + "]")
    c.blocks.bytes_text(LM_B_REPORT, _sorted_object(keys, values))


def _sorted_object(keys: List[String], values: List[String]) -> List[UInt8]:
    """{key: value, ...} with the keys in sorted order (values already JSON text). Insertion sort over at most a
    few dozen keys, once per report."""
    var order = List[Int]()
    for k in range(len(keys)):  # small-loop(the report's keys)
        var at = len(order)
        order.append(k)
        while at > 0 and keys[order[at - 1]] > keys[k]:  # small-loop(insertion)
            order[at] = order[at - 1]
            at -= 1
        order[at] = k
    var out = List[UInt8]()
    out.append(UInt8(123))
    for i in range(len(order)):  # small-loop(the report's keys)
        if i:
            out.append(UInt8(44))
        json_escape_into(out, keys[order[i]])
        out.append(UInt8(58))
        var view = values[order[i]].as_bytes()
        for j in range(len(view)):  # small-loop(bytes of one value)
            out.append(view[j])
    out.append(UInt8(125))
    return out^


def _library_keys(mut c: LmTrainerCell) raises:
    """run_metadata's four keys that the door fills from the files of its image (bindings/byte_lm_trainer_native_door
    .mojo `_runtime_metadata`: `binding_file` the loaded binary's path, `binding_sha256` its SHA-256, `source_sha256`
    the inventory {file: SHA-256}, `source_scope` what the inventory covers), here from the file of the C library
    itself (lane lm2b; Andrew's word through the orchestrator: "filled from the file hash of the C library itself"):
    the library's path (dladdr of the trainer's glue entry, which this library carries), its SHA-256, the inventory
    {its file name: that SHA-256}. Hashed once per trainer at its first run_metadata and kept (the door hashes its
    binding once per trainer and keeps `_runtime`); never in a loop."""
    if len(c.library) == 4:
        return
    var entry = c.core.entries.glue.call
    var code = Pointer(to=entry).unsafe_bitcast[Int]()[]
    _ = entry
    var info = Array[Int, 4](uninitialized=True)  # Dl_info: dli_fname, dli_fbase, dli_sname, dli_saddr
    var found = external_call["dladdr", c_int](_U8P(unsafe_from_address=code), info.unsafe_ptr())
    if found == 0 or info[0] == 0:
        raise Error("RuntimeError: Byte-LM run_metadata: the C library's own file could not be located (dladdr)")
    var path = _c_string(info[0])
    var digest = sha256_file(path)
    var name = path
    var slash = path.rfind("/")
    if slash >= 0:
        name = String(path[byte=slash + 1 : path.byte_length()])
    var inventory_keys: List[String] = [name]
    var inventory_values: List[String] = [_json_text_value(digest)]
    c.library = [_json_text_value(path), _json_text_value(digest),
                 _text_of_bytes(_sorted_object(inventory_keys, inventory_values)),
                 _json_text_value("the loaded C library file; binding SHA identifies the compiled artifact")]


def _run_metadata(mut c: LmTrainerCell) raises:
    """`run_metadata()` (the door's `_runtime_metadata`) as canonical JSON text: the library's profile, vendor and
    mode words, the build's attention and step-glue arms (the glue entry's read-backs), the run's fields, and (lane
    lm2b) the door's four image keys `binding_file`, `binding_sha256`, `source_sha256` and `source_scope`, filled from
    the C library's own file (`_library_keys`)."""
    var keys = List[String]()
    var values = List[String]()
    _library_keys(c)
    var library_names = [String("binding_file"), String("binding_sha256"), String("source_sha256"),
                         String("source_scope")]
    for i in range(4):  # small-loop(the four library keys, kept since the first read)
        keys.append(library_names[i])
        values.append(c.library[i].copy())
    var gl = c.core.entries.glue
    keys.append("schema")
    values.append(_json_text_value("small-byte-lm.run-metadata.v1"))
    keys.append("qualification")
    values.append(_json_text_value("authored/unqualified"))
    keys.append("profile")
    values.append(_json_text_value(c.core.data.profile))
    keys.append("native_profile")
    values.append(_json_text_value(c.core.data.profile))
    keys.append("native_numeric_mode")
    values.append(String(c.core.data.mode))
    # lane nn-gaps (checks-a PRODUCT GAP, old test_byte_lm_device_boundary.py:68/75, test_byte_lm_surface.py:318): the
    # door's admitted snapshot carried `native_vendor`, the vendor the trainer's glue entry answers (e8b04101e1^
    # bindings/byte_lm_trainer_native_door.mojo `_load_snapshot` :343-347, BG_VENDOR): 'cpu' for the host glue (a
    # device='cpu' trainer, the CPU column), 'cuda' / 'hip' / 'metal' for the device glue. Read here, once per
    # run_metadata call (never in a loop); an image without the entry answers null
    var vendor = byte_lm_glue_read_text(gl, BG_VENDOR, List[Int]())
    keys.append("native_vendor")
    values.append(_json_text_value(vendor.value()) if vendor else String("null"))
    keys.append("device_state_lifetime")
    values.append(_json_text_value("resident" if byte_core_is_resident(c.core) else "call"))
    keys.append("step_result")
    values.append(_json_text_value("lean" if c.core.lean else "full"))
    keys.append("last_export_step")
    values.append(String(c.core.last_export_step))
    keys.append("config")
    values.append(byte_config_text(c.core.data))
    keys.append("data_schedule")
    values.append(c.core.data.schedule.copy())
    keys.append("completed_steps")
    values.append(String(c.core.data.completed))
    keys.append("next_batch_index")
    values.append(String(c.core.data.completed))
    var attention = String("null")
    var arm = byte_lm_glue_read_text(gl, BG_ATTENTION_ARM, [0])
    if arm:
        var akeys = List[String]()
        var avalues = List[String]()
        akeys.append("arm")
        avalues.append(_json_text_value(arm.value()))
        var default_arm = byte_lm_glue_read_text(gl, BG_ATTENTION_ARM, [1])
        akeys.append("default")
        avalues.append(_json_text_value(default_arm.value() if default_arm else String("")))
        akeys.append("trial_build")
        avalues.append("true" if byte_lm_glue_read_int(gl, BG_ATTENTION_ARM, [2]) != 0 else "false")
        var resolved = byte_lm_glue_read_text(gl, BG_ATTENTION_ARM, [3])
        akeys.append("resolved_hd64")
        avalues.append(_json_text_value(resolved.value() if resolved else String("")))
        var profile_words: List[Int] = [0]
        profile_words.extend(c.shape.words())
        var memory = byte_lm_glue_read_text(gl, BG_MEMORY_PROFILE, profile_words^)
        if memory:
            var bytes_words: List[Int] = [1]
            bytes_words.extend(c.shape.words())
            akeys.append("memory_profile")
            avalues.append(_json_text_value(memory.value()))
            akeys.append("retained_exp_bytes_per_layer")
            avalues.append(String(byte_lm_glue_read_int(gl, BG_MEMORY_PROFILE, bytes_words^)))
        attention = _text_of_bytes(_sorted_object(akeys, avalues))
    keys.append("native_attention_arm")
    values.append(attention)
    var glue = String("null")
    var glue_name = byte_lm_glue_read_text(gl, BG_STEP_GLUE_ARM, [0])
    if glue_name:
        var gkeys = List[String]()
        var gvalues = List[String]()
        gkeys.append("arm")
        gvalues.append(_json_text_value(glue_name.value()))
        gkeys.append("trial_build")
        gvalues.append("true" if byte_lm_glue_read_int(gl, BG_STEP_GLUE_ARM, [1]) != 0 else "false")
        glue = _text_of_bytes(_sorted_object(gkeys, gvalues))
    keys.append("native_step_glue_arm")
    values.append(glue)
    c.blocks.bytes_text(LM_B_METADATA, _sorted_object(keys, values))


def _text_of_bytes(bytes: List[UInt8]) -> String:
    var text = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)
    return text^


def _trainer_query(state: Int, call: _CallPtr, query: Int) raises -> Float64:
    var c = _trainer(state)
    if len(c[].devices) > 0:
        # lane w540-p4: a trainer made with devices (module note THE DEVICES); one compare for every other trainer
        var answered = _parallel_query(state, call, query)
        if answered[0]:
            return answered[1]
    if query == LM_Q_TRAIN_STEP:
        return _train(state, call, True, False)
    if query == LM_Q_TRAIN_STEPS:
        return _train(state, call, True, True)
    if query == LM_Q_EVALUATE:
        return _train(state, call, False, False)
    if query == LM_Q_LOGITS:
        _logits(state, call, False)
    elif query == LM_Q_NEXT_BYTES:
        _logits(state, call, True)
    elif query == LM_Q_EXPORT_GRADIENTS:
        _export_gradients(state, call)
    elif query == LM_Q_EXPORT_STATE:
        byte_lm_export_snapshot(c[])
    elif query == LM_Q_CLOSE:
        byte_core_suspend(c[].core)
    elif query == LM_Q_STAGE_REPORT:
        _stage_report(c[])
    elif query == LM_Q_RUN_METADATA:
        _run_metadata(c[])
    elif query == LM_Q_LOAD_STATE:
        var views = List[MemberMatrix]()
        var names = [String("Byte-LM parameters"), String("Byte-LM m"), String("Byte-LM v"), String("Byte-LM flags")]
        for i in range(4):  # small-loop(the four state arrays of the method's array block)
            views.append(_admit_array(call, i, names[i]))
        byte_lm_trainer_load_state(state, _admit_text(call, 0, "state"), views[0], views[1], views[2], views[3])
        if len(c[].devices) > 0:
            _parallel_rebuild(state)  # lane w540-p4: the devices train the replacement state
    elif query == LM_Q_LOAD_PARAMETERS:
        byte_lm_trainer_load_parameters(state, call)
        if len(c[].devices) > 0:
            _parallel_rebuild(state)  # lane w540-p4: a parameters=None trainer's cell is built now, once
    elif query == LM_Q_INF_LOSS_BITS:
        # loss_bits (2026-12-17, moved from LanguageModelInference): evaluate's float32 loss as its IEEE-754 bits
        var loss = Float32(_train(state, call, False, False))
        c[].blocks.scalar_i64(LM_B_BITS, Int(bitcast[DType.uint32](loss)))
    elif query == LM_Q_INF_SHA256:
        # parameters_sha256 (2026-12-17, moved from LanguageModelInference): the SHA-256 of the current flat float32
        # parameters (an open session downloads them, as parameters_ does)
        _parameters_attribute(c[])
        var n = c[].core.data.n_total
        var digest = sha256_hex_addr(Int(c[].blocks.data[LM_B_PARAMETERS_ATTR].unsafe_ptr()), n * 4)
        var bytes = List[UInt8](capacity=digest.byte_length())
        var view = digest.as_bytes()
        for i in range(len(view)):  # small-loop(the 64 hex digits)
            bytes.append(view[i])
        c[].blocks.bytes_text(LM_B_SHA256, bytes)
    elif query == LM_Q_EXPORT_CHECKPOINT:
        byte_lm_trainer_export_checkpoint(state, _admit_text(call, 0, "path"))
    elif query == LM_Q_EXPORT_CHECKPOINT_BINARY:
        var digest = byte_lm_trainer_export_checkpoint_binary(state, _admit_text(call, 0, "path"))
        var bytes = List[UInt8](capacity=digest.byte_length())
        var view = digest.as_bytes()
        for i in range(len(view)):  # small-loop(the 64 hex digits)
            bytes.append(view[i])
        var count = len(bytes)
        MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=call[].result_sink)[].append(
            ResultArray(String("sha256"), MEMBER_U8, 1, count, 0, bytes^))
    else:
        if query >= LM_Q_DEVICES_FIRST and query <= LM_Q_DEVICES_LAST:
            # lane w540-p4: train_step_from, set_lr, shard_gradient, apply_gradient, the fold and ownership methods
            raise Error("ValueError: this method trains on devices: make the LanguageModelTrainer with devices=[...] "
                        + "to call it")
        raise Error("AttributeError: LanguageModelTrainer has no query " + String(query))
    return 0.0


def _admit_text(call: _CallPtr, at: Int, name: String) raises -> String:
    """The admit method's TEXT final `at` (grammar C59: the reader's finals, `call.values`, in the method's order;
    C58's empty / NUL refusals already ran)."""
    if call[].values == 0 or call[].value_count <= at:
        raise Error("TypeError: mojolearn core C API: " + name + " is required")
    # lane wire-core (docs/plans/WIRE_WAVE1_CONTRACT.md A2, lane NN1's ONE form): `values` is the address of the
    # finals' ELEMENTS (a `SchemaValue` array of `value_count`), not of the List
    var value = MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=call[].values).unsafe_offset(at)
    if value[].kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + name + " must be a str")
    return value[].text.copy()


def _admit_array(call: _CallPtr, at: Int, name: String) raises -> MemberMatrix:
    """Array `at` of the admit method's array block (grammar C54: `call.arrays`, `call.array_ranks`,
    `call.array_shapes`, `call.array_dtypes`, the caller's words borrowed for the call) as a dense host vector view:
    the door's rank check ("<name> has an unexpected shape" for any rank but 1)."""
    if call[].arrays == 0 or call[].array_count <= at:
        raise Error("TypeError: mojolearn core C API: " + name + " is required")
    var data = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[unsafe_offset=at]
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_ranks)[unsafe_offset=at])
    var dtype = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_dtypes)[unsafe_offset=at])
    if rank != 1:
        raise Error("ValueError: " + name + " has an unexpected shape")
    var extents = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].array_shapes)[unsafe_offset=at]
    var count = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=extents)[unsafe_offset=0])
    return MemberMatrix(data, count, 1, dtype)


# ================================================================ parameters as named tensors (lane lm2b)
#
# Python's `parameters` may be a dict of named tensors (the registry's names) and, for a model made by for_inference, packed
# low-bit tensors (mojolearn.lowbit BF16Weight / Int8Weight). Its C form: the state is made with parameters=None, then
# the admit method `load_parameters` (query 14 trainer, 25 inference) takes the dict as its NAMED array block, one
# entry per tensor under its name in its own dtype; a BF16Weight is one MEMBER_BF16 (uint16 bits) entry, an
# Int8Weight two entries under its name, the int8 codes then the int32 exponents. The door's checks, in its order and
# words: the trainer bindings/byte_lm_trainer_native_door.mojo:748-760 (`training_words32_into` per tensor), the
# inference bindings/byte_lm_host_trainer_native_door.mojo `_inference_parameters` (the key sets, the formats, then
# each tensor expanded exactly by the linalg kernels' host bodies and admitted). Once per construction: the tensors are
# written straight into the state's own buffer (one copy, the door's), the names matched in registry order with one
# compare each when given in that order.

comptime _COLUMN_MAJOR = 256  # MEMBER_LAYOUT_COLUMN_MAJOR (core/member_host_door.mojo), the dtype word's layout bit

def _awaiting_text() -> String:
    return String("RuntimeError: Byte-LM parameters were not given: a state made for a dict of named tensors takes them "
                  + "through load_parameters before any other call")


def _given_once_text() -> String:
    return String("RuntimeError: Byte-LM parameters are given once, at construction: load_parameters delivers the "
                  + "dict of a state made for one (load_state_dict replaces a trainer's state)")


def _c_string(address: Int) -> String:
    """A NUL-ended C text at `address` (a caller's array name, a library path), at most 4096 bytes."""
    var out = List[UInt8]()
    if address == 0:
        return String("")
    var p = _U8P(unsafe_from_address=address)
    var i = 0
    while i < 4096 and p[unsafe_offset=i] != 0:  # small-loop(bytes of one name)
        out.append(p[unsafe_offset=i])
        i += 1
    return _text_of_bytes(out)


struct LmNamedBlock(Movable):
    """The admit call's named array block, read once: each entry's name, address, extents and dtype word."""
    var keys: List[String]
    var data: List[Int]
    var dims: List[List[Int]]
    var dtypes: List[Int]

    def __init__(out self, call: _CallPtr) raises:
        self.keys = List[String]()
        self.data = List[Int]()
        self.dims = List[List[Int]]()
        self.dtypes = List[Int]()
        var n = call[].array_count
        if call[].arrays == 0 or n <= 0:
            raise Error("TypeError: mojolearn core C API: load_parameters takes the parameters as named arrays")
        if call[].array_keys == 0:
            raise Error("TypeError: mojolearn core C API: load_parameters takes its arrays by name (array_keys): "
                        + "the parameter dict's names")
        var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)
        var names = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].array_keys)
        var ranks = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_ranks)
        var shapes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].array_shapes)
        var dtypes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_dtypes)
        for i in range(n):  # driver-loop: over the given tensors (model structure)
            self.keys.append(_c_string(names[unsafe_offset=i]))
            self.data.append(addresses[unsafe_offset=i])
            var rank = Int(ranks[unsafe_offset=i])
            var extents = List[Int](capacity=max(rank, 0))
            var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shapes[unsafe_offset=i])
            for k in range(rank):  # small-loop(one tensor's extents)
                extents.append(Int(words[unsafe_offset=k]))
            self.dims.append(extents^)
            self.dtypes.append(Int(dtypes[unsafe_offset=i]))

    def matrix_bytes(self, j: Int) -> Span[UInt8, MutUntrackedOrigin]:
        """The bytes of entry `j`, a row-major uint8 matrix the call lends, as long as its own extents say. Untracked: the
        memory is the C caller's, lent for this call alone."""
        return Span(unsafe_ptr=_U8P(unsafe_from_address=self.data[j]), length=self.dims[j][0] * self.dims[j][1])


def _find(keys: List[String], name: String, hint: Int) -> Int:
    """The index of `name` in `keys` (-1 none): `hint` first (a dict given in registry order matches at once), then a
    scan."""
    if hint >= 0 and hint < len(keys) and keys[hint] == name:
        return hint
    for j in range(len(keys)):  # small-loop(the given names, only when not in registry order)
        if keys[j] == name:
            return j
    return -1


def _cast_kind(code: Int, mut item: Int) -> Int:
    """The CastIn kind and item size of a numeric MEMBER dtype (-1: not numeric): admit_nd_owned_f32's cast rule."""
    if code == MEMBER_F32 or code == MEMBER_F64:
        item = 4 if code == MEMBER_F32 else 8
        return CAST_KIND_FLOAT
    if code == MEMBER_I32 or code == MEMBER_I64 or code == MEMBER_I8:
        item = 4 if code == MEMBER_I32 else (8 if code == MEMBER_I64 else 1)
        return CAST_KIND_SIGNED
    if code == MEMBER_U8 or code == MEMBER_U32:
        item = 1 if code == MEMBER_U8 else 4
        return CAST_KIND_UNSIGNED
    item = 0
    return -1


def byte_lm_tensor_into(address: Int, dims: List[Int], word: Int, item: Int, kind: Int, dst: Int) raises -> Bool:
    """The tensor at `address` (extents `dims`, row-major, or column-major when `word` carries the layout bit and the
    rank is 2) as float32 into `dst`, C order, through the core's one admission cast (core/admitted_input.mojo
    `admitted_cast_f32`: split over the host's cores); True when every word written is finite."""
    var rank = len(dims)
    var rows = 1
    var cols = 1
    if rank == 1:
        rows = dims[0]
    elif rank >= 2:
        cols = dims[rank - 1]
        for k in range(rank - 1):  # small-loop(the leading extents)
            rows *= dims[k]
    if rows * cols == 0:
        return True
    var s0 = cols * item
    var s1 = item
    if (word & _COLUMN_MAJOR) != 0 and rank == 2:
        s0 = item
        s1 = rows * item
    return admitted_cast_f32(address, s0, s1, rows, cols, item, kind, _F32P(unsafe_from_address=dst))


def _count(dims: List[Int]) -> Int:
    var count = 1
    for k in range(len(dims)):  # small-loop(one tensor's rank)
        count *= dims[k]
    return count


def byte_lm_trainer_load_parameters(state: Int, call: _CallPtr) raises:
    """LanguageModelTrainer(parameters={name: tensor}) in C (module note above): the door's checks
    (bindings/byte_lm_trainer_native_door.mojo:748-760), each tensor admitted straight into the state's buffer at its
    registry offset (exact float32, its shape, finite: `training_words32_into`'s words with the tensor's name)."""
    var c = _trainer(state)
    if not c[].awaiting:
        raise Error(_given_once_text())
    var block = LmNamedBlock(call)
    var dest = Int(c[].core.data.parameters.unsafe_ptr())
    if len(block.keys) == 1 and block.keys[0] == "parameters":
        # w5-python: the FLAT form, one array under the parameter's own name (python_capi `_delivered_block` of an
        # array: {"parameters": its length}), the registry's n_total floats in registry order, as the C's NEW tail takes
        # the same vector (`_new_trainer`); float32 or float64 cast once by the one admission cast. Was refused "named
        # parameters must contain the exact configured tensor registry"
        var total = c[].core.data.n_total
        var item = 0
        var kind = _cast_kind(block.dtypes[0] & MEMBER_DTYPE_MASK, item)
        if kind != CAST_KIND_FLOAT or (total > 0 and block.data[0] == 0):
            raise Error("TypeError: Byte-LM parameters must be a float32 buffer")
        if _count(block.dims[0]) != total:
            raise Error("ValueError: Byte-LM parameters has an unexpected shape")
        var flat_dims: List[Int] = [total]
        if not byte_lm_tensor_into(block.data[0], flat_dims, block.dtypes[0], item, kind, dest):
            raise Error("ValueError: Byte-LM parameters must be finite float32")
        c[].awaiting = False
        return
    var names = c[].shape.names()
    var shapes = c[].shape.shapes()
    if len(block.keys) != len(names):
        raise Error("ValueError: Byte-LM named parameters must contain the exact configured tensor registry")
    var offset = 0
    for i in range(len(names)):  # driver-loop: admit each configured parameter tensor once (model structure)
        var j = _find(block.keys, names[i], i)
        if j < 0:
            raise Error("ValueError: Byte-LM named parameters must contain the exact configured tensor registry")
        var what = "Byte-LM " + names[i]
        if (block.dtypes[j] & MEMBER_DTYPE_MASK) != MEMBER_F32:
            raise Error("TypeError: " + what + " must be a float32 buffer")
        if not same_ints(block.dims[j], shapes[i]):
            raise Error("ValueError: " + what + " has an unexpected shape")
        var count = _count(shapes[i])
        if count > 0 and block.data[j] == 0:
            raise Error("TypeError: " + what + " must be a float32 buffer")
        if not byte_lm_tensor_into(block.data[j], shapes[i], block.dtypes[j], 4, CAST_KIND_FLOAT, dest + offset * 4):
            raise Error("ValueError: " + what + " must be finite float32")
        offset += count
    c[].awaiting = False


def _py_repr_list(items: List[String]) -> String:
    """Python's repr of a list of str (the door's `repr(missing)` / `repr(unknown)`)."""
    var out = String("[")
    for i in range(len(items)):  # small-loop(the names listed in one refusal)
        if i:
            out += ", "
        var quote = String("\"") if (items[i].find("'") >= 0 and items[i].find("\"") < 0) else String("'")
        var body = items[i].replace("\\", "\\\\")
        if quote == "'":
            body = body.replace("'", "\\'")
        out += quote + body + quote
    return out + "]"


def byte_lm_inference_load_parameters(state: Int, call: _CallPtr) raises:
    """LanguageModelTrainer.for_inference(parameters={name: tensor or packed tensor}) in C (module note above): the door's
    `_inference_parameters` (bindings/byte_lm_host_trainer_native_door.mojo:133-204) in its order: the key sets
    (missing in registry order, unknown in the order given), the packed formats (one per model), then each tensor
    expanded exactly (bfloat16 widened, int8 as codes * 2**exponent: the linalg kernels' host bodies
    decomposition/linalg_host_impl.mojo, the same bodies `family_lin_from_bf16` / `family_lin_dequantize_int8` run on
    the host) or cast once, its shape and finiteness admitted under its name. Sets `weight_format`.
    BLOCK-SCALED FP8 AND FP4 (lane w965; linalg.to_mxfp8, linalg.to_mxfp4): a tensor of rows x cols as two uint8 arrays under
    its name, the element codes (rows x gemm/mx_words.mojo `mx_code_bytes`), then the block scales (rows x `mx_blocks`),
    every one in the element format the model was made with (NEW word 5). The CPU column decodes them into the float32
    parameters its inference reads (training/seam_mx_unpack.mojo: gemm/host/mx_host.mojo). A GPU column takes one copy of
    every tensor as given (`packed`: the caller's arrays are lent for this call alone), decodes it on the device when its
    session opens, which is here, and holds no float32 parameters on the host. Both numeric modes run this one load: the
    decoding is integer arithmetic on the words, and nothing here reads the mode."""
    var cell = _cell(state)
    var c = _InferencePtr(unsafe_from_address=cell[].address)
    if not c[].awaiting:
        raise Error(_given_once_text())
    var block = LmNamedBlock(call)
    var names = c[].shape.names()
    var shapes = c[].shape.shapes()
    # which registry tensor each entry names (-1: unknown); an Int8Weight's two entries name the same tensor
    var owner = List[Int](length=len(block.keys), fill=-1)
    var first = List[Int](length=len(names), fill=-1)
    var second = List[Int](length=len(names), fill=-1)
    var extra = List[Int](length=len(names), fill=0)
    var unknown = List[String]()
    var hint = 0
    for j in range(len(block.keys)):  # driver-loop: over the given entries (model structure)
        var i = _find(names, block.keys[j], hint)
        if i < 0 and hint > 0:
            i = _find(names, block.keys[j], hint - 1)
        owner[j] = i
        if i < 0:
            var seen = False
            for k in range(len(unknown)):  # small-loop(the unknown names found so far)
                seen = seen or unknown[k] == block.keys[j]
            if not seen:
                unknown.append(block.keys[j])
            continue
        if first[i] < 0:
            first[i] = j
        elif second[i] < 0:
            second[i] = j
        else:
            extra[i] = 1
        hint = i + 1
    var missing = List[String]()
    for i in range(len(names)):  # driver-loop: over the registry (model structure)
        if first[i] < 0:
            missing.append(names[i])
    if len(missing) != 0 or len(unknown) != 0:
        raise Error("ValueError: mojolearn.LanguageModelTrainer.for_inference: parameter dict mismatch; missing "
                    + _py_repr_list(missing) + ", unknown " + _py_repr_list(unknown))
    # the formats (the door's packed-class loop), before anything is allocated
    var tags = List[Int](length=len(names), fill=0)
    var format = 0
    for i in range(len(names)):  # driver-loop: over packed storage tags before allocating model state
        if extra[i] != 0:
            raise Error("TypeError: mojolearn core C API: LanguageModelTrainer.load_parameters: '" + names[i]
                        + "' is given more than twice (an Int8Weight is two arrays under its name: codes, then "
                        + "exponents; a block-scaled tensor its codes, then its scales)")
        var j = first[i]
        var code = block.dtypes[j] & MEMBER_DTYPE_MASK
        var column = (block.dtypes[j] & _COLUMN_MAJOR) != 0
        var tag = 0
        if second[i] >= 0 and code == MEMBER_U8:
            tag = 3 + c[].element
            _block_scaled_check(names[i], shapes[i], block, j, second[i], c[].element)
        elif second[i] >= 0:
            tag = 2
            if code != MEMBER_I8 or len(block.dims[j]) != 2 or column:
                raise Error("TypeError: mojolearn.lowbit.Int8Weight: codes must be a 2-D int8 array")
            var e = second[i]
            if ((block.dtypes[e] & MEMBER_DTYPE_MASK) != MEMBER_I32 or len(block.dims[e]) != 1
                    or block.dims[e][0] != block.dims[j][0]):
                raise Error("TypeError: mojolearn.lowbit.Int8Weight: exponents must be int32 of shape (rows,)")
        elif code == MEMBER_BF16:
            tag = 1
            if len(block.dims[j]) != 2 or column:
                raise Error("TypeError: mojolearn.lowbit.BF16Weight: bits must be a 2-D uint16 array")
        tags[i] = tag
        if tag != 0:
            if format != 0 and format != tag:
                var mixed: List[String] = [_format_name(min(format, tag)), _format_name(max(format, tag))]
                raise Error("ValueError: mojolearn.lowbit: weights mix formats " + _py_repr_list(mixed)
                            + "; store a model one way")
            format = tag
    var total = c[].shape.n_total()
    var keeps_packed = False  # a GPU column's block-scaled model: every tensor as given, decoded on the device
    comptime if not _CPU_COLUMN:
        keeps_packed = format >= 3
    var room = 0
    if keeps_packed:
        for i in range(len(names)):  # driver-loop: over the registry (the packed parameters' bytes)
            var rows = shapes[i][0] if len(shapes[i]) == 2 else 1
            room += byte_packed_bytes(c[].element if tags[i] >= 3 else BYTE_PACKED_F32, rows, shapes[i][len(shapes[i]) - 1])
    var packed = BytePacked(room)
    var parameters = List[Float32](unsafe_uninit_length=0 if keeps_packed else total)
    var base = Int(parameters.unsafe_ptr())
    var offset = 0
    var offsets = List[Int](capacity=len(names))
    for i in range(len(names)):  # driver-loop: over admitted named tensors, not model arithmetic
        var j = first[i]
        var dims = block.dims[j].copy()
        if tags[i] < 3 and not same_ints(dims, shapes[i]):
            raise Error("ValueError: " + names[i] + " has an unexpected shape")
        var count = _count(shapes[i])
        offsets.append(offset)
        var dst = base + offset * 4
        var finite = True
        if count > 0 and (block.data[j] == 0 or (second[i] >= 0 and block.data[second[i]] == 0)):
            raise Error("TypeError: parameters must be a float array")
        if keeps_packed and tags[i] < 3:
            var rows = shapes[i][0] if len(shapes[i]) == 2 else 1
            dst = packed.add_numbers(rows, shapes[i][len(shapes[i]) - 1])  # (written below, before the next tensor)
        if tags[i] >= 3:
            var rows = shapes[i][0]
            var cols = shapes[i][1]
            comptime if _CPU_COLUMN:
                seam_mx_unpack_host(dst, block.data[j], block.data[second[i]], rows, cols, c[].element)
                finite = all_finite_f32(_F32P(unsafe_from_address=dst), count) != 0
            else:
                # as given: its values are read, and refused when one is not finite, on the device (below)
                # (`_block_scaled_check` held both arrays' extents to the registry's)
                packed.add_packed(c[].element, rows, cols, block.matrix_bytes(j), block.matrix_bytes(second[i]))
        elif tags[i] == 1:
            from_bf16_host_run(_F32P(unsafe_from_address=dst), block.data[j], count)
            finite = all_finite_f32(_F32P(unsafe_from_address=dst), count) != 0
        elif tags[i] == 2:
            _ = dequantize_int8_host_run(_F32P(unsafe_from_address=dst), block.data[j], block.data[second[i]],
                                         dims[0], dims[1])
            finite = all_finite_f32(_F32P(unsafe_from_address=dst), count) != 0
        else:
            var item = 0
            var kind = _cast_kind(block.dtypes[j] & MEMBER_DTYPE_MASK, item)
            if kind < 0:
                raise Error("TypeError: parameters must be a float array")
            finite = byte_lm_tensor_into(block.data[j], dims, block.dtypes[j], item, kind, dst)
        if not finite:
            raise Error("ValueError: " + names[i] + " must be finite")
        offset += count
    # a GPU column's kept copy of older parameters goes (none while awaiting: no call has opened one)
    byte_core_inference_close(c[].entries, c[].device)
    if keeps_packed:
        c[].device.packed = packed^
        var bad = -1
        try:
            bad = byte_core_inference_open_packed(c[].entries, c[].device, c[].shape.words())
        except error:
            c[].device.packed = BytePacked()
            raise error^
        if bad >= 0:
            c[].device.packed = BytePacked()
            var which = len(names) - 1
            while which > 0 and offsets[which] > bad:  # small-loop(the registry, on the refusal)
                which -= 1
            raise Error("ValueError: " + names[which] + " must be finite")
    c[].parameters = parameters^
    c[].weight_format = format
    c[].awaiting = False


def _format_name(code: Int) -> String:
    """`weight_format`'s word of a code (core/schema/lm_byte.json `text_codes`)."""
    if code >= 3:
        return byte_packed_element_name(code - 3)
    return String("int8") if code == 2 else (String("bfloat16") if code == 1 else String("float32"))


def _block_scaled_check(name: String, shape: List[Int], block: LmNamedBlock, codes: Int, scales: Int,
                        element: Int) raises:
    """The two arrays of a block-scaled tensor against its registry shape, in words (lane w965). Once a tensor."""
    var whole = ((block.dtypes[scales] & MEMBER_DTYPE_MASK) == MEMBER_U8 and len(block.dims[codes]) == 2
                 and len(block.dims[scales]) == 2 and ((block.dtypes[codes] | block.dtypes[scales]) & _COLUMN_MAJOR) == 0)
    if not whole:
        raise Error("TypeError: " + name + ": a block-scaled tensor is two row-major uint8 matrices, its codes, then its "
                    + "scales (linalg.to_mxfp8, linalg.to_mxfp4)")
    if len(shape) != 2:
        raise Error("ValueError: " + name + " is a vector: only a matrix may be given block-scaled")
    var code_dims: List[Int] = [shape[0], mx_code_bytes(element, shape[1])]
    var scale_dims: List[Int] = [shape[0], mx_blocks(shape[1])]
    if not same_ints(block.dims[codes], code_dims) or not same_ints(block.dims[scales], scale_dims):
        raise Error("ValueError: " + name + " has an unexpected shape: a tensor of (" + String(shape[0]) + ", "
                    + String(shape[1]) + ") in " + byte_packed_element_name(element) + " has codes of ("
                    + String(code_dims[0]) + ", " + String(code_dims[1]) + ") and scales of (" + String(scale_dims[0])
                    + ", " + String(scale_dims[1]) + "), got (" + String(block.dims[codes][0]) + ", "
                    + String(block.dims[codes][1]) + ") and (" + String(block.dims[scales][0]) + ", "
                    + String(block.dims[scales][1]) + ")")


def _inference_parameters(c: _InferencePtr, mut held: List[Float32]) raises -> Int:
    """The address of the model's n_total float32 parameters: its own, or, a GPU column's model given block-scaled
    tensors holding none on the host, a copy read back from the device into `held` (the caller names it after its last
    read). For a digest, `parameters_` and a save; no call of the model comes here."""
    if not c[].device.packed.given():
        return Int(c[].parameters.unsafe_ptr())
    held = List[Float32](unsafe_uninit_length=c[].shape.n_total())
    var at = Int(held.unsafe_ptr())
    byte_core_inference_parameters(c[].entries, c[].device, c[].shape.words(), at)
    return at


def _require_given(state: Int) raises:
    """Every call of a state made with parameters=None refuses until load_parameters has delivered them (one compare
    per call)."""
    var cell = _cell(state)
    if cell[].kind == LM_KIND_TRAINER:
        if _TrainerPtr(unsafe_from_address=cell[].address)[].awaiting:
            raise Error(_awaiting_text())
    elif cell[].kind == LM_KIND_INFERENCE:
        if _InferencePtr(unsafe_from_address=cell[].address)[].awaiting:
            raise Error(_awaiting_text())


# ================================================================ a model made by for_inference (was LanguageModelInference)

comptime _NO_OPTIMIZER = (" needs a trainer: this LanguageModelTrainer was made by for_inference and holds no "
    + "optimizer state (make it with LanguageModelTrainer(...) or LanguageModelTrainer.load to train)")


def _inference_method(state: Int, call: _CallPtr, query: Int) raises -> Float64:
    """The trainer's methods on a model made by for_inference (2026-12-17, one name per feature): evaluate (the
    loss), logits, next_bytes, loss_bits, parameters_sha256 and load_parameters run its inference bodies; a method
    that needs an optimizer (train_step, train_steps, export_gradients, export_state, ...) is refused in words."""
    if query == LM_Q_EVALUATE:
        return _inference_query(state, call, LM_Q_INF_LOSS)
    if query == LM_Q_LOGITS:
        return _inference_query(state, call, LM_Q_INF_LOGITS)
    if query == LM_Q_NEXT_BYTES:
        return _inference_query(state, call, LM_Q_INF_NEXT_BYTES)
    if query == LM_Q_LOAD_PARAMETERS:
        return _inference_query(state, call, LM_Q_INF_LOAD_PARAMETERS)
    if query == LM_Q_INF_LOSS_BITS or query == LM_Q_INF_SHA256:
        return _inference_query(state, call, query)
    if query == LM_Q_CLOSE:
        # audit w452a: a GPU column keeps the parameters on the device (training/byte_lm_inference.mojo); close
        # releases them, as a trainer's close releases its session, and the next call uploads them once again (was
        # "nothing is open", which the kept parameters made untrue). Nothing on the CPU column
        var c = _inference(state)
        byte_core_inference_close(c[].entries, c[].device)
        return 0.0
    raise Error("AttributeError: query " + String(query) + _NO_OPTIMIZER)


# `_gpu_loss` (a for_inference model's loss on a GPU column as one stateless evaluation: a whole trainer, two zero
# moment vectors and the step's scratch built and freed per call) deleted 2026-12-17: its one caller,
# `_inference_query`, runs the loss on the parameters kept on the device (`byte_core_inference_loss`).


def _inference_query(state: Int, call: _CallPtr, query: Int) raises -> Float64:
    """The inference bodies of a model made by for_inference (the old door's `byte_lm_host_infer` /
    `byte_lm_host_metadata`), on either column: the CPU column runs the host dispatch on the model's threaded /
    threads settings, a GPU column the column's trainer dispatch on the parameters it keeps on the device
    (training/byte_lm_trainer_core.mojo `byte_core_inference_logits`, `byte_core_inference_loss`). Call
    options as the trainer's methods take them: logits / next_bytes [0] lengths given, [1] their count, then the
    lengths. (LanguageModelInference's per-call threaded / threads overrides are gone with it: a model's threads
    are its construction's.)"""
    var c = _inference(state)
    if query == LM_Q_INF_LOAD_PARAMETERS:
        byte_lm_inference_load_parameters(state, call)
        return 0.0
    if query == LM_Q_INF_SHA256:
        var held = List[Float32]()
        var digest = sha256_hex_addr(_inference_parameters(c, held), c[].shape.n_total() * 4)
        _ = len(held)
        var bytes = List[UInt8](capacity=digest.byte_length())
        var view = digest.as_bytes()
        for i in range(len(view)):  # small-loop(the 64 hex digits)
            bytes.append(view[i])
        c[].blocks.bytes_text(LM_B_SHA256, bytes)
        return 0.0
    var threaded = c[].threaded
    var threads = c[].threads
    var shape = c[].shape.copy()
    var is_loss = query == LM_Q_INF_LOSS_BITS or query == LM_Q_INF_LOSS
    var x = call[].x
    if not x.given() or x.steps > 1:
        raise Error("ValueError: ids must be a two-dimensional array")
    if not _is_integer(x.dtype & MEMBER_DTYPE_MASK):
        raise Error("TypeError: ids must be an integer array")
    var batch = x.rows
    var length = x.cols
    var vocab = shape.vocab()
    if is_loss:
        if batch != shape.batch() or length != shape.length() + 1:
            raise Error("ValueError: ids must be [" + String(shape.batch()) + ", " + String(shape.length() + 1) + "]")
    elif batch < 1 or batch > 1048576 or length < 1 or length > shape.length():
        raise Error("ValueError: ids must be [batch, 1.." + String(shape.length()) + "]")
    _ = _ids_into(x, batch, length, c[].ids)
    var token_address = Int(c[].ids.unsafe_ptr())
    var ragged = not is_loss and _option(call, 0, 0.0) != 0.0
    var sizes = List[Int](length=batch, fill=length)
    if ragged:
        sizes = _option_lengths(call, 0, batch, length)
        c[].padded.resize(batch * length, Int32(0))
        for i in range(batch * length):  # small-loop(the padded ids are zero before the row prefixes)
            c[].padded[i] = Int32(0)
        neural_copy_row_prefixes(Int(c[].padded.unsafe_ptr()), token_address, sizes, batch, length, 1)
        token_address = Int(c[].padded.unsafe_ptr())
    var bad = neural_first_bad_id(_I32P(unsafe_from_address=token_address), batch, length, vocab,
                                  length - 1 if is_loss else -1, -100)
    if bad >= 0:
        var found = Int(_I32P(unsafe_from_address=token_address)[unsafe_offset=bad])
        raise Error("ValueError: ids must be byte values in [0, " + String(vocab) + "); got " + String(found)
                    + " at row " + String(bad // length) + ", position " + String(bad % length))
    var words = shape.words()
    words.append(threaded)
    words.append(threads)
    words.append(batch)
    words.append(length)
    words.append(0)
    var addresses: List[Int] = [Int(c[].parameters.unsafe_ptr()), token_address]
    var result = 0.0
    if is_loss:
        var bits = 0
        comptime if _CPU_COLUMN:
            bits = byte_host_operation(2, addresses, words, List[Float64]())
        else:
            # the loss on the kept device parameters: a forward and the loss, no moments (operation 15)
            bits = Int(bitcast[DType.uint32](byte_core_inference_loss(
                c[].entries, c[].device, words, Int(c[].parameters.unsafe_ptr()), token_address)))
        # audit w452a (Andrew, 2026-12-17): a NaN loss (every target ignored, or a non-finite forward) is an answer on
        # every column, as PyTorch's; its word is the one NaN word (core/nan_canon.mojo), in loss_bits too (an integer
        # the publishing pass never reads). One compare a loss
        comptime if NAN_CANON_ON:
            if (UInt32(bits) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
                bits = Int(NAN_CANON_BITS)
        if query == LM_Q_INF_LOSS:
            result = Float64(bitcast[DType.float32](UInt32(bits)))
        else:
            c[].blocks.scalar_i64(LM_B_BITS, bits)
        return result
    comptime if _CPU_COLUMN:
        if query == LM_Q_INF_NEXT_BYTES and not ragged and threaded == 1:
            c[].next.resize(batch, Int32(0))
            addresses.append(Int(c[].next.unsafe_ptr()))
            var written_next = byte_host_operation(1, addresses, words, List[Float64]())
            if written_next != batch:
                raise Error("RuntimeError: byte LM host wrote an unexpected number of next bytes")
            var base_next = c[].blocks.sized(LM_B_NEXT, batch, 0, MEMBER_I64, 8)
            for row in range(batch):  # small-loop(batch: the native greedy output as int64)
                _I64P(unsafe_from_address=base_next)[unsafe_offset=row] = Int64(c[].next[row])
            return result
    if batch * length > 268435456 // vocab:
        raise Error("ValueError: byte LM: logits exceed the admitted span")
    var expected = batch * length * vocab
    comptime if not _CPU_COLUMN:
        # THE GPU (2026-12-17; AGENTS.md "The GPU path"): the forward on the parameters kept on the device
        # (operation 14), and only the answer comes back: each row's next byte picked on the device, or the logits
        # (a ragged batch's masked there) straight into the kept RESULT block. Was a host argmax and a host row copy
        # over the downloaded logits, with every parameter uploaded per call
        var lengths_address = 0
        if ragged:
            c[].lengths.resize(batch, Int32(0))
            for row in range(batch):  # small-loop(batch: one admitted length per row, the request's words)
                c[].lengths[row] = Int32(sizes[row])
            lengths_address = Int(c[].lengths.unsafe_ptr())
        if query == LM_Q_INF_NEXT_BYTES:
            c[].next.resize(batch, Int32(0))
            var picked = byte_core_inference_logits(c[].entries, c[].device, words, Int(c[].parameters.unsafe_ptr()),
                                                    token_address, Int(c[].next.unsafe_ptr()), lengths_address,
                                                    BYTE_LM_ANSWER_NEXT, batch, length)
            if picked != batch:
                raise Error("RuntimeError: byte LM wrote an unexpected number of next bytes")
            # audit w452a (hot path): the picked int32 words widened straight into the kept block (was a List[Int64]
            # built per call by `byte_core_next_indices`, then copied into the block)
            var base_next = c[].blocks.sized(LM_B_NEXT, batch, 0, MEMBER_I64, 8)
            for row in range(batch):  # small-loop(batch: the device's greedy output as int64)
                _I64P(unsafe_from_address=base_next)[unsafe_offset=row] = Int64(c[].next[row])
            return result
        var block = c[].blocks.sized(LM_B_LOGITS, batch, length * vocab, MEMBER_F32, 4)
        c[].blocks.steps[LM_B_LOGITS] = length
        var wrote = byte_core_inference_logits(c[].entries, c[].device, words, Int(c[].parameters.unsafe_ptr()),
                                               token_address, block, lengths_address, BYTE_LM_ANSWER_LOGITS, batch,
                                               length)
        if wrote != expected:
            raise Error("RuntimeError: byte LM wrote an unexpected number of logits")
        return result
    comptime if _CPU_COLUMN:
        # THE CPU COLUMN: the host dispatch
        # CARE (audit-lm): full-batch logits are written straight into the kept RESULT block (the old code wrote the
        # kept scratch, then copied all b*l*V words into the block); ragged and next_bytes still read the scratch
        var direct = query != LM_Q_INF_NEXT_BYTES and not ragged
        var target: Int
        if direct:
            target = c[].blocks.sized(LM_B_LOGITS, batch, length * vocab, MEMBER_F32, 4)
            c[].blocks.steps[LM_B_LOGITS] = length
        else:
            c[].logits.resize(expected, Float32(0))
            target = Int(c[].logits.unsafe_ptr())
        addresses.append(target)
        var written = byte_host_operation(0, addresses, words, List[Float64]())
        if written != expected:
            raise Error("RuntimeError: byte LM wrote an unexpected number of logits")
        # audit w452a: a non-finite logit is refused, as every GPU route refuses it (its device scan of the whole
        # [batch, length, vocab] before the answer, training/byte_lm_logits.mojo `_logits_answer`) and as the CPU
        # column's trainer dispatch refuses it; was answered here, so the columns differed. The same text and flat
        # index. A scan over the host's cores, then a walk for the index on the refusal path only
        if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=target), expected):
            var logits_at = _F32P(unsafe_from_address=target)
            for i in range(expected):  # small-loop(refusal path only: the first non-finite logit's index)
                if (bitcast[DType.uint32](logits_at[unsafe_offset=i]) & UInt32(0x7F800000)) == UInt32(0x7F800000):
                    raise Error(byte_nonfinite_logit_text(i))  # (the GPU routes' bare text)
        if query == LM_Q_INF_NEXT_BYTES:
            var indices = byte_core_next_indices(Int(c[].logits.unsafe_ptr()), False, sizes, batch, length, vocab)
            var base = c[].blocks.sized(LM_B_NEXT, batch, 0, MEMBER_I64, 8)
            unsafe_memcpy(dest=_I64P(unsafe_from_address=base),
                          src=_I64P(unsafe_from_address=Int(indices.unsafe_ptr())), count=batch)
            _ = indices^
            return result
        if ragged:
            var base = c[].blocks.sized(LM_B_LOGITS, batch, length * vocab, MEMBER_F32, 4)
            c[].blocks.steps[LM_B_LOGITS] = length
            var dst = _F32P(unsafe_from_address=base)
            for i in range(expected):  # small-loop(padding positions are +0.0 before the row prefixes)
                dst[unsafe_offset=i] = Float32(0)
            neural_copy_row_prefixes(base, Int(c[].logits.unsafe_ptr()), sizes, batch, length, vocab)
        return result
    return result  # (each column's branch above has answered)


# ================================================================ LanguageModelConfig

def _config_query(state: Int, call: _CallPtr, query: Int) raises:
    var cell = _cell(state)
    var c = _ConfigPtr(unsafe_from_address=cell[].address)
    var shape = c[].shape.copy()
    if query == LM_Q_CONFIG_DICT:
        for i in range(9):  # small-loop(the nine dimensions: FAMILY + 30 + i)
            c[].blocks.scalar_i64(LM_B_DICT + i, shape.d[i])
        c[].blocks.scalar_i64(LM_B_DICT + 9, Int(shape.chunked))  # Python's bool as 0 / 1 (the field's doc)
        return
    if query == LM_Q_CONFIG_REGISTRY:
        _registry_blocks(c[].blocks, shape)
        return
    raise Error("AttributeError: LanguageModelConfig has no query " + String(query))


def byte_lm_config_shape(state: Int) raises -> ByteShape:
    """The shape of a LanguageModelConfig state word (lane lm2b: the function
    LanguageModelTrainer.parameter_registry(shape), training/byte_lm_fn_entry.mojo); another kind is refused
    in the door's words (`_shape_argument`)."""
    var cell = _cell(state)
    if cell[].kind != LM_KIND_CONFIG:
        raise Error("TypeError: shape must be a LanguageModelConfig")
    return _ConfigPtr(unsafe_from_address=cell[].address)[].shape.copy()


def _registry_blocks(mut blocks: LmBlocks, shape: ByteShape):
    """`parameter_registry(shape)`: one record per tensor ({name, shape, offset, size}) as columns: names (text),
    offsets, sizes, and the ragged shapes as their flat words and each tensor's end in them."""
    var names = shape.names()
    blocks.text(LM_B_NAMES, names)
    var offsets = shape.offsets()
    _ = offsets.pop()
    blocks.i64_list(LM_B_OFFSETS, offsets)
    blocks.i64_list(LM_B_SIZES, shape.sizes())
    var shapes = shape.shapes()
    var flat = List[Int]()
    var ends = List[Int]()
    for i in range(len(shapes)):  # driver-loop: over the parameter tensors (model structure)
        for j in range(len(shapes[i])):  # small-loop(one tensor's shape words)
            flat.append(shapes[i][j])
        ends.append(len(flat))
    blocks.i64_list(LM_B_SHAPES, flat)
    blocks.i64_list(LM_B_SHAPE_ENDS, ends)


# ================================================================ export (the attributes and the RESULT fields)

def _scalars(state: Int) raises -> List[Float64]:
    """MEMBER_BLOCK_SCALARS of a kind: the trainer [0] step_, [1] n_total, [2] n_tensors; a model made by for_inference
    [0] step_ (0: it trains no step), [1] n_total, [2] n_tensors, [3] threaded, [4] threads (0 None), so the
    trainer's step_ reads it; the config [0] n_tensors, [1] n_total, [2 .. 10] its nine
    dimensions, [11] chunked_lm_head_v2."""
    var cell = _cell(state)
    var out = List[Float64]()
    if cell[].kind == LM_KIND_TRAINER:
        var c = _TrainerPtr(unsafe_from_address=cell[].address)
        if c[].parallel != 0:
            # lane w540-p4: step_ of a trainer made with devices is its training cell's committed step
            var info: List[Int] = [BP_INFO, c[].parallel, BP_INFO_STEP]
            out.append(Float64(byte_parallel_call(info)))
        else:
            out.append(Float64(c[].core.data.completed))
        out.append(Float64(c[].core.data.n_total))
        out.append(Float64(c[].core.data.n_tensors))
    elif cell[].kind == LM_KIND_INFERENCE:
        var c = _InferencePtr(unsafe_from_address=cell[].address)
        out.append(0.0)
        out.append(Float64(c[].shape.n_total()))
        out.append(Float64(c[].shape.n_tensors()))
        out.append(Float64(c[].threaded))
        out.append(Float64(c[].threads))
    else:
        var c = _ConfigPtr(unsafe_from_address=cell[].address)
        out.append(Float64(c[].shape.n_tensors()))
        out.append(Float64(c[].shape.n_total()))
        for i in range(9):  # small-loop(the nine dimensions)
            out.append(Float64(c[].shape.d[i]))
        out.append(Float64(Int(c[].shape.chunked)))
    return out^


def _blocks_of(state: Int) raises -> MutPointer[LmBlocks, MutUntrackedOrigin]:
    var cell = _cell(state)
    if cell[].kind == LM_KIND_TRAINER:
        return MutPointer[LmBlocks, MutUntrackedOrigin](
            unsafe_from_address=Int(Pointer(to=_TrainerPtr(unsafe_from_address=cell[].address)[].blocks)))
    if cell[].kind == LM_KIND_INFERENCE:
        return MutPointer[LmBlocks, MutUntrackedOrigin](
            unsafe_from_address=Int(Pointer(to=_InferencePtr(unsafe_from_address=cell[].address)[].blocks)))
    return MutPointer[LmBlocks, MutUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=_ConfigPtr(unsafe_from_address=cell[].address)[].blocks)))


def _attribute_blocks(state: Int, block: Int) raises:
    """The attribute blocks filled at their read: the trainer's parameters_ (FAMILY + 28: an open session downloads),
    data_schedule (FAMILY + 16), profile (FAMILY + 19); the inference's profile (FAMILY + 19), weight_format
    (FAMILY + 20: code 0 'float32'), shape (FAMILY + 27: a new config state's spec words, decision (d)); the config's
    native_shape (FAMILY + 21), profile (FAMILY + 19), parameter_names / offsets / sizes / shapes (FAMILY + 22 .. 26:
    `_registry_blocks`), its spec words (FAMILY + 27)."""
    var cell = _cell(state)
    var kind = cell[].kind
    if kind == LM_KIND_TRAINER:
        var c = _TrainerPtr(unsafe_from_address=cell[].address)
        if block == LM_B_SHARD_LOSSES:
            # lane w540-p4: the last step's shard losses of a trainer made with devices (module note THE DEVICES)
            if len(c[].devices) == 0 or not c[].has_shard_losses:
                raise Error("AttributeError: 'LanguageModelTrainer' object has no attribute 'shard_losses_'")
            var count = len(c[].shard_losses)
            var base = c[].blocks.sized(LM_B_SHARD_LOSSES, count, 0, MEMBER_F64, 8)
            for k in range(count):  # small-loop(the last step's logical shards)
                _F64P(unsafe_from_address=base)[unsafe_offset=k] = c[].shard_losses[k]
        elif block == LM_B_PARAMETERS_ATTR:
            _require_given(state)
            if c[].parallel != 0:
                _parallel_sync(state)  # lane w540-p4: the model the devices trained
            _parameters_attribute(c[])
        elif block == LM_B_SCHEDULE:
            var texts: List[String] = [c[].core.data.schedule.copy()]
            c[].blocks.text(LM_B_SCHEDULE, texts)
        elif block == LM_B_PROFILE:
            var texts: List[String] = [c[].core.data.profile.copy()]
            c[].blocks.text(LM_B_PROFILE, texts)
        elif block == LM_B_WEIGHT_FORMAT:
            c[].blocks.scalar_f64(LM_B_WEIGHT_FORMAT, 0.0)  # a trainer's parameters are float32
        elif block == LM_B_SPEC or block == LM_B_NATIVE_SHAPE or (block >= LM_B_NAMES and block <= LM_B_SHAPE_ENDS) or (
                block == LM_B_OFFSETS_ATTR):
            # `shape` (2026-12-17, moved from LanguageModelInference) and the shape's readings: the shared tail below
            _shape_blocks(c[].blocks, c[].shape.copy(), c[].core.data.profile.copy(), block)
        return
    var shape = ByteShape(List[Int](), False)
    var blocks = _blocks_of(state)
    var profile = String("")
    if kind == LM_KIND_INFERENCE:
        var c = _InferencePtr(unsafe_from_address=cell[].address)
        shape = c[].shape.copy()
        profile = c[].profile.copy()
        if block == LM_B_PARAMETERS_ATTR:
            # parameters_ (the trainer's attribute): a copy of the model's flat float32 parameters
            _require_given(state)
            var n = c[].shape.n_total()
            var base = c[].blocks.sized(LM_B_PARAMETERS_ATTR, n, 0, MEMBER_F32, 4)
            var held = List[Float32]()
            _host_copy(_inference_parameters(c, held), n, base, "parameters")
            _ = len(held)
            return
        if block == LM_B_SCHEDULE:
            raise Error("AttributeError: this LanguageModelTrainer was made by for_inference and holds no "
                + "data_schedule")
        if block == LM_B_WEIGHT_FORMAT:
            # lane lm2b: the format of the tensors given (text_codes float32 / bfloat16 / int8), as the door's
            # `weight_format` field
            blocks[].scalar_f64(LM_B_WEIGHT_FORMAT, Float64(c[].weight_format))
            return
    else:
        var c = _ConfigPtr(unsafe_from_address=cell[].address)
        shape = c[].shape.copy()
        profile = shape.profile_base()
    _shape_blocks(blocks[], shape^, profile^, block)


def _shape_blocks(mut blocks: LmBlocks, var shape: ByteShape, var profile: String, block: Int):
    """The shape's attribute readings of any kind (profile, native_shape, the spec words of `shape`, the registry,
    offsets): one body for the trainer, a model made by for_inference and the config."""
    if block == LM_B_PROFILE:
        var texts: List[String] = [profile^]
        blocks.text(LM_B_PROFILE, texts)
    elif block == LM_B_NATIVE_SHAPE:
        var native = shape.words()
        if not shape.chunked:
            _ = native.pop()
        blocks.i64_list(LM_B_NATIVE_SHAPE, native)
    elif block == LM_B_SPEC:
        var spec = List[Float64](capacity=LM_SPEC_WORDS)
        spec.append(Float64(LM_KIND_CONFIG))
        var words = shape.words()
        for i in range(10):  # small-loop(the ten shape words)
            spec.append(Float64(words[i]))
        var base = blocks.sized(LM_B_SPEC, 1, LM_SPEC_WORDS, MEMBER_F64, 8)
        for i in range(LM_SPEC_WORDS):  # small-loop(the spec words)
            _F64P(unsafe_from_address=base)[unsafe_offset=i] = spec[i]
    elif block >= LM_B_NAMES and block <= LM_B_SHAPE_ENDS:
        _registry_blocks(blocks, shape)
    elif block == LM_B_OFFSETS_ATTR:
        blocks.i64_list(LM_B_OFFSETS_ATTR, shape.offsets())


def _is_attribute_block(index: Int) -> Bool:
    """The blocks an attribute read fills at its export (`_attribute_blocks`); every other block is a method's output,
    exported as its call left it."""
    return (index == LM_B_SCHEDULE or index == LM_B_PROFILE or index == LM_B_WEIGHT_FORMAT
            or index == LM_B_NATIVE_SHAPE or (index >= LM_B_NAMES and index <= LM_B_SHAPE_ENDS) or index == LM_B_SPEC
            or index == LM_B_PARAMETERS_ATTR or index == LM_B_OFFSETS_ATTR or index == LM_B_SHARD_LOSSES)


def _export(state: Int, call: _CallPtr) raises:
    """A view of one block the cell owns until its next call or free (module note)."""
    var index: Int
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        index = call[].block
    elif call[].block == MEMBER_BLOCK_SCALARS:
        index = -1
    else:
        index = call[].block - MEMBER_BLOCK_FAMILY
    if index == -1:
        var cell = _cell(state)
        var words = _scalars(state)
        var blocks = _blocks_of(state)
        # the scalars live in the cell's last block slot's words (never a FAMILY block)
        var base = blocks[].sized(LM_B_SCALARS_SLOT, 1, len(words), MEMBER_F64, 8)
        for i in range(len(words)):  # small-loop(the kind's scalar words)
            _F64P(unsafe_from_address=base)[unsafe_offset=i] = words[i]
        call[].dst = MemberMatrix(base, 1, len(words), MEMBER_F64)
        call[].block = MEMBER_BLOCK_SCALARS
        call[].out_cols = LM_BLOCKS
        _ = cell
        return
    if index < 0 or index >= LM_B_SCALARS_SLOT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a byte-LM member has no block " + String(call[].block))
    if _is_attribute_block(index):
        _attribute_blocks(state, index)
    var blocks = _blocks_of(state)
    call[].dst = blocks[].view(index)
    call[].block = MEMBER_BLOCK_FAMILY + index
    call[].out_cols = LM_BLOCKS


# ================================================================ the saved parts (lane w776; core/saved_parts.mojo)
#
#   a trainer                 part 0 int64 [0, resident, step_result lean, logical_shards, pool, schedule, the devices];
#                             part 1 text, export_state's metadata; then parameters, m, v, and int32 flags
#   a model of for_inference  part 0 int64 [1, threaded, threads, the ten shape words]; then its parameters
# A LanguageModelConfig is its settings. The load is load_state_dict's own, so it admits what that admits.

def _export_saved(state: Int, call: _CallPtr) raises:
    """The saved parts of a trainer or of a model made by for_inference (section note). A trainer's state comes down from
    its device, or its devices, once, at part 0."""
    var cell = _cell(state)
    var kind = cell[].kind
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        var holds = False
        if kind == LM_KIND_TRAINER:
            holds = not _trainer(state)[].awaiting
        elif kind == LM_KIND_INFERENCE:
            holds = not _inference(state)[].awaiting
        call[].out_cols = 1 if holds else 0
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        cell[].saved_words = List[Int64]()
        cell[].saved_text = List[UInt8]()
        cell[].saved_rows = List[List[Float32]]()
        return
    var part = saved_part(call[])
    if kind == LM_KIND_INFERENCE:
        var c = _inference(state)
        call[].out_cols = 2
        if part == 0:
            var words: List[Int64] = [Int64(1), Int64(c[].threaded), Int64(c[].threads)]
            var shape = c[].shape.words()
            for i in range(len(shape)):  # small-loop(the ten shape words)
                words.append(Int64(shape[i]))
            swap(cell[].saved_words, words)
            call[].dst = saved_row_i64(cell[].saved_words)
        elif c[].device.packed.given():
            # lane w965: a model that holds none on the host: read back for the save, kept until its RELEASE
            var held = List[Float32]()
            _ = _inference_parameters(c, held)
            cell[].saved_rows = List[List[Float32]]()
            cell[].saved_rows.append(held^)
            call[].dst = walk_row_f32(cell[].saved_rows[0])
        else:
            call[].dst = walk_row_f32(c[].parameters)
        return
    var c = _trainer(state)
    call[].out_cols = 6
    if part == 0:
        _require_given(state)
        if c[].parallel != 0:
            _parallel_sync(state)  # the model the devices trained
        byte_lm_export_snapshot(c[])
        var words: List[Int64] = [Int64(0), Int64(c[].core.resident), Int64(1 if c[].core.lean else 0),
                                  Int64(c[].logical_shards), Int64(c[].pool), Int64(c[].schedule)]
        for i in range(len(c[].devices)):  # small-loop(the trainer's device indices)
            words.append(Int64(c[].devices[i]))
        swap(cell[].saved_words, words)
        call[].dst = saved_row_i64(cell[].saved_words)
    elif part == 1:
        var text: List[String] = [_text_of_bytes(c[].blocks.data[LM_B_STATE_TEXT])]
        cell[].saved_text = saved_texts(text)
        call[].dst = saved_row_u8(cell[].saved_text)
    else:
        if part > 5:
            raise saved_part_refused("LanguageModelTrainer", part, 6)
        var blocks: List[Int] = [LM_B_PARAMETERS, LM_B_M, LM_B_V, LM_B_STATE_FLAGS]
        call[].dst = c[].blocks.view(blocks[part - 2])


def _import_saved(state: Int, call: _CallPtr) raises:
    """The saved parts into the state the load made (section note): kept as they come, taken with the last."""
    var cell = _cell(state)
    var owner = String("LanguageModelTrainer")
    if cell[].kind == LM_KIND_CONFIG:
        raise saved_damaged("LanguageModelConfig", "it holds nothing beside its settings")
    var part = saved_part(call[])
    var last = (call[].flags & MEMBER_IMPORT_DONE) != 0
    if part == 0:
        cell[].saved_words = walk_take_i64(call[].x, owner, "words")
        cell[].saved_rows = List[List[Float32]]()
        if len(cell[].saved_words) < 6:
            raise saved_damaged(owner, "its words are short")
    if len(cell[].saved_words) < 6:
        raise saved_damaged(owner, "its words are missing")
    var inference = cell[].saved_words[0] != 0
    if last != (part == (1 if inference else 5)):
        raise saved_damaged(owner, "it has not its parts")
    if inference:
        if last:
            _inference_from_saved(state, walk_take_f32(call[].x, owner, "parameters"), call[].route)
        return
    if part == 1:
        cell[].saved_text = saved_take_u8(call[].x, owner, "metadata")
    elif part > 1 and not last:
        cell[].saved_rows.append(walk_take_f32(call[].x, owner, "state"))
    if not last:
        return
    var c = _trainer(state)
    var texts = saved_take_texts(saved_row_u8(cell[].saved_text), owner, "metadata")
    if len(texts) != 1 or len(cell[].saved_rows) != 3:
        raise saved_damaged(owner, "it has not its parts")
    var words = cell[].saved_words.copy()
    var devices = List[Int]()
    for i in range(6, len(words)):  # small-loop(the trainer's device indices)
        devices.append(Int(words[i]))
    if words[1] < -1 or words[1] > 1 or words[5] < 0 or words[5] > 2:
        raise saved_damaged(owner, "its settings are no settings of it")
    _parallel_admit(devices, Int(words[3]), Int(words[4]), Int(words[5]), Int(words[1]), -1)
    byte_lm_trainer_load_state(state, texts[0], walk_row_f32(cell[].saved_rows[0]), walk_row_f32(cell[].saved_rows[1]),
                               walk_row_f32(cell[].saved_rows[2]), call[].x)
    c[].core.resident = Int(words[1])
    c[].core.lean = words[2] != 0
    c[].logical_shards = Int(words[3])
    c[].pool = Int(words[4])
    c[].schedule = Int(words[5])
    c[].devices = devices^
    c[].awaiting = False
    cell[].saved_words = List[Int64]()
    cell[].saved_text = List[UInt8]()
    cell[].saved_rows = List[List[Float32]]()
    if len(c[].devices) > 0:
        _parallel_rebuild(state)


def _inference_from_saved(state: Int, var parameters: List[Float32], route: DeviceRoute) raises:
    """The state the load made becomes a model of for_inference (a new model's cell, exchanged with the empty one, which
    is freed)."""
    var cell = _cell(state)
    var owner = String("LanguageModelTrainer")
    if len(cell[].saved_words) != 13:
        raise saved_damaged(owner, "its words are " + String(len(cell[].saved_words)))
    var words = List[Int](capacity=10)
    for i in range(10):  # small-loop(the ten shape words)
        words.append(Int(cell[].saved_words[3 + i]))
    var threaded = 1 if cell[].saved_words[1] != 0 else 0
    var threads = Int(cell[].saved_words[2])
    if threads < 0 or threads > 1024:
        raise saved_damaged(owner, "its thread count is " + String(threads))
    _gpu_thread_options(threaded, threads)
    var shape = byte_shape_of_words(words, 0)
    if shape.n_total() != len(parameters):
        raise saved_damaged(owner, "its parameters are not of its shape")
    var profile = _host_profile(shape)
    var made = _inference_state(LmInferenceCell(shape^, parameters^, threaded, threads, profile^,
                                                byte_lm_route_entries(route)))
    var other = _cell(made)
    swap(cell[], other[])
    _free(made)


def _new_blank(call: _CallPtr) raises -> Int:
    """An empty trainer of the default small shape its saved parts replace (MEMBER_NEW_BLANK): it waits as one made with
    parameters=None does."""
    var shape = byte_shape_default()
    var data = ByteCoreData(shape.words(), shape.n_total(), shape.n_tensors(), False, shape.profile(), GLOBAL_NUMERIC_MODE,
                            True)
    var core = ByteCoreTrainer(data^, byte_lm_route_entries(call[].route), -1, True)
    var made = LmTrainerCell(core^, shape^)
    made.awaiting = True
    return byte_lm_trainer_state(made^)


# ================================================================ the entry

def _byte_lm_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _CAPS
        return _CAPS_CONFIG if _cell(call[].state)[].kind == LM_KIND_CONFIG else _CAPS
    if operation == MEMBER_OP_NEW:
        var kind = Int(_words(call)[unsafe_offset=0])
        var blank_asked = (call[].flags & MEMBER_NEW_BLANK) != 0
        if blank_asked and kind != LM_KIND_CONFIG:
            call[].state = _new_blank(call)
        elif kind == LM_KIND_TRAINER:
            call[].state = _new_trainer(call)
        elif kind == LM_KIND_INFERENCE:
            call[].state = _new_inference(call)
        elif kind == LM_KIND_CONFIG:
            call[].state = _new_config(call)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown byte-LM member kind " + String(kind))
        return 0
    if operation == MEMBER_OP_FREE:
        if call[].state != 0:
            _free(call[].state)
        call[].state = 0
        return 0
    var state = call[].state
    var kind = _cell(state)[].kind
    if operation == MEMBER_OP_OUTPUTS:
        call[].out_cols = 1
        call[].out_dtype = MEMBER_DTYPE_UNSAID
        return 0
    if operation == MEMBER_OP_EXPORT:
        if call[].block >= MEMBER_BLOCK_SAVED:
            _export_saved(state, call)
        else:
            _export(state, call)
        return 0
    if operation == MEMBER_OP_IMPORT and call[].block >= MEMBER_BLOCK_SAVED:
        _import_saved(state, call)
        return 0
    if ((operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_SCORE or operation == MEMBER_OP_PREDICT)
            and (call[].flags & MEMBER_FAMILY_QUERY) != 0):
        var query = call[].block
        var value = 0.0
        if kind != LM_KIND_CONFIG and query != LM_Q_LOAD_PARAMETERS and query != LM_Q_INF_LOAD_PARAMETERS:
            _require_given(state)  # lane lm2b: a parameters=None state waits for load_parameters (one compare)
        if kind == LM_KIND_TRAINER:
            value = _trainer_query(state, call, query)
        elif kind == LM_KIND_INFERENCE:
            value = _inference_method(state, call, query)
        else:
            _config_query(state, call, query)
        if operation == MEMBER_OP_SCORE:
            call[].value = value
        return 0
    member_unsupported(_name(kind), operation)
    return 0


def byte_lm_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the LM_BYTE family (schema `MEMBER_ABI`)."""
    try:
        var word = _byte_lm_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# ================================================================ the digests (the door's own walk; WIRING)

def byte_lm_member_digest(state: Int, training: Bool) raises -> String:
    """`digest_` (or `training_digest_`) of a trainer or a for_inference state, the Python package's own walk
    (training/byte_lm_checkpoint_codec.mojo `byte_model_digest`): the same 64 hex digits as Python's for the same
    model. An open resident session downloads its state once into scratch buffers and keeps it on the device; the read
    is not an export (`last_export_step` unchanged). Lane lm2b checked this walk against the Python door's
    (bindings/byte_lm_trainer_native_door.mojo `_trainer_digest` / `byte_lm_model_digest`, :1818-1903; the host door's
    "digest", bindings/byte_lm_host_trainer_native_door.mojo:290): the same members (`parameters` <f4 and `shape` the
    ten <i8 words; `completed_steps` <i8, `m`, `v` <f4 under "#training"), the same class word, the same mode refusal
    and lost-session refusal, so the C digests equal Python's; a parameters=None state refuses until load_parameters."""
    _require_given(state)
    var cell = _cell(state)
    if cell[].kind == LM_KIND_INFERENCE:
        if training:
            raise Error("AttributeError: this LanguageModelTrainer was made by for_inference and has no training_digest_ (it holds no optimizer state)")
        var c = _InferencePtr(unsafe_from_address=cell[].address)
        var held = List[Float32]()
        var digest = byte_model_digest(_inference_parameters(c, held), c[].shape.n_total(), c[].shape.words())
        _ = len(held)
        return digest^
    if cell[].kind != LM_KIND_TRAINER:
        raise Error("AttributeError: 'LanguageModelConfig' object has no attribute 'digest_'")
    var c = _TrainerPtr(unsafe_from_address=cell[].address)
    if c[].parallel != 0:
        _parallel_sync(state)  # lane w540-p4: a trainer made with devices digests the model the devices trained
    if c[].core.data.mode != 1:
        raise Error("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, so a "
                    + "fast model has no digest")
    byte_core_require_live(c[].core)
    var n = c[].core.data.n_total
    var p = List[Float32]()
    var m = List[Float32]()
    var v = List[Float32]()
    var flags = List[Int32]()
    var pa = Int(c[].core.data.parameters.unsafe_ptr())
    var ma = Int(c[].core.data.m.unsafe_ptr())
    var va = Int(c[].core.data.v.unsafe_ptr())
    if c[].core.session_open:
        p = List[Float32](unsafe_uninit_length=n)
        m = List[Float32](unsafe_uninit_length=n)
        v = List[Float32](unsafe_uninit_length=n)
        flags = List[Int32](length=c[].core.data.n_tensors, fill=0)
        pa = Int(p.unsafe_ptr())
        ma = Int(m.unsafe_ptr())
        va = Int(v.unsafe_ptr())
        var kept = c[].core.last_export_step
        byte_core_export(c[].core, pa, ma, va, Int(flags.unsafe_ptr()), False)
        c[].core.last_export_step = kept
    elif len(c[].core.data.parameters) != n or len(c[].core.data.m) != n or len(c[].core.data.v) != n:
        raise Error("RuntimeError: Byte-LM trainer holds no host state to digest")
    var text = String("")
    if training:
        text = byte_training_digest(c[].core.data.completed, ma, va, n)
    else:
        text = byte_model_digest(pa, n, c[].shape.words())
    # the scratch buffers (and the host state) are read by address above: named again so they outlive the hash
    _ = p^
    _ = m^
    _ = v^
    _ = flags^
    return text^


# ================================================================ checkpoints, restore and model files (WIRING)

def _trainer_from_data(var data: ByteCoreData, route: DeviceRoute, resident: Int) raises -> Int:
    """A trainer state from a restored typed state (the door's `byte_lm_checkpoint` restore tail: the schedule's
    vocabulary, the options with step_result None, the state's own shape). The file was read and its state admitted
    before this: lane lm2b moved the `resident` check here, the door's order (read, unpack, shape, then
    `_construction_options`, then the schedule's vocabulary); -2 = given and not a bool."""
    var shape = byte_shape_of_data(data)
    if resident == -2:
        raise Error("TypeError: resident must be a bool")
    var lean = byte_lm_options_check(resident, -1)
    _ = byte_schedule_admit(data.schedule, shape.vocab())
    var core = ByteCoreTrainer(data^, byte_lm_route_entries(route), resident, lean)
    return byte_lm_trainer_state(LmTrainerCell(core^, shape^))


def byte_lm_trainer_from_checkpoint(path: String, binary: Bool, resident: Int, route: DeviceRoute) raises -> Int:
    """`load(path, resident=, device=)` (JSON) and `from_checkpoint_binary(path, ...)`: the file read and
    admitted whole before anything is allocated, then a new trainer state word on `route`'s library."""
    var data = byte_binary_checkpoint_read_path(path, GLOBAL_NUMERIC_MODE) if binary else byte_json_checkpoint_read_path(
        path, GLOBAL_NUMERIC_MODE)
    return _trainer_from_data(data^, route, resident)


def byte_lm_trainer_from_checkpoint_bytes(bytes: Int, length: Int, resident: Int, route: DeviceRoute) raises -> Int:
    """`from_checkpoint_bytes(encoded, resident=, device=)`: the same checks as load without a file (also
    `mojolearn_model_load` of a JSON checkpoint: `byte_lm_model_load`)."""
    var data = byte_json_checkpoint_read(bytes, length, GLOBAL_NUMERIC_MODE)
    return _trainer_from_data(data^, route, resident)


def _snapshot_addresses(mut c: LmTrainerCell) raises -> List[Int]:
    byte_lm_export_snapshot(c)
    return [Int(c.blocks.data[LM_B_PARAMETERS].unsafe_ptr()), Int(c.blocks.data[LM_B_M].unsafe_ptr()),
            Int(c.blocks.data[LM_B_V].unsafe_ptr()), Int(c.blocks.data[LM_B_STATE_FLAGS].unsafe_ptr())]


def byte_lm_model_save(state: Int) raises -> List[UInt8]:
    """The JSON checkpoint's BYTES of a trainer (`save`'s file, format "mojolearn.small-byte-lm-json-
    checkpoint.v1"): `mojolearn_model_save` and the data form of save."""
    var c = _trainer(state)
    _require_given(state)
    if c[].parallel != 0:
        _parallel_sync(state)  # lane w540-p4: the model the devices trained (a no-op when already taken)
    byte_json_size_check(c[].shape)
    var a = _snapshot_addresses(c[])
    return byte_json_checkpoint_bytes(c[].core.data, c[].shape, a[0], a[1], a[2], a[3])


def byte_lm_trainer_export_checkpoint(state: Int, path: String) raises:
    """`save(path)` (lane w685: one name; export_checkpoint and save_checkpoint removed): the JSON checkpoint written
    atomically."""
    var encoded = byte_lm_model_save(state)
    byte_json_checkpoint_write_path(path, encoded)


def byte_lm_trainer_export_checkpoint_binary(state: Int, path: String) raises -> String:
    """`export_checkpoint_binary(path)`: the streamed binary archive, written atomically; its SHA-256."""
    var c = _trainer(state)
    if c[].parallel != 0:
        _parallel_sync(state)  # lane w540-p4: the model the devices trained (a no-op when already taken)
    var a = _snapshot_addresses(c[])
    return byte_binary_checkpoint_write(path, c[].core.data, c[].shape, a[0], a[1], a[2], a[3])


# `byte_lm_model_format_is`: moved unchanged to training/byte_lm_format.mojo (lane split-build round 2; imported above)


def byte_lm_trainer_load_state(state: Int, metadata: String, p: MemberMatrix, m: MemberMatrix, v: MemberMatrix,
                               flags: MemberMatrix) raises:
    """`load_state_dict(state)` in its C form: the state's metadata (export_state's `state` text: every field but the
    four arrays) and the four arrays (float32 parameters, m, v; int32 flags; vectors). Validated whole before
    anything changes; a refused state leaves the trainer untouched. Any resident session is released without export
    and the next call opens one from the replacement."""
    var c = _trainer(state)
    var names = [String("Byte-LM parameters"), String("Byte-LM m"), String("Byte-LM v")]
    var views = [p, m, v]
    for i in range(3):  # small-loop(the three float32 arrays)
        if not views[i].dense_host(MEMBER_F32):
            raise Error("TypeError: " + names[i] + " must be a float32 buffer")
    if not flags.dense_host(MEMBER_I32):
        raise Error("TypeError: Byte-LM flags must be a int32 buffer")
    var doc = JsonDoc()
    var root = -1
    var raw = List[UInt8](capacity=metadata.byte_length())
    var bytes = metadata.as_bytes()
    for i in range(len(bytes)):  # small-loop(bytes of the bounded metadata text)
        raw.append(bytes[i])
    try:
        # lane lm2b: the text form of Python's state dict; a member named twice is no dict (refused in the same words)
        root = json_parse_unique(doc, raw)
    except:
        raise Error("ValueError: Byte-LM state has missing or unknown fields")
    byte_state_fields_check(doc, root, False)
    var replacement = byte_state_from_doc(doc, root, c[].core.data.mode, p.data, m.data, v.data, flags.data,
                                          p.rows * p.cols, m.rows * m.cols, v.rows * v.cols, flags.rows * flags.cols)
    byte_core_close_forget(c[].core)
    byte_core_replace(c[].core, replacement^)
    c[].shape = byte_shape_of_data(c[].core.data)


def byte_lm_inference_from_checkpoint(path: String, threaded: Int, threads: Int, route: DeviceRoute) raises -> Int:
    """`LanguageModelTrainer.for_inference_from_checkpoint(path, threaded=, threads=, device=)` (was
    LanguageModelInference.from_checkpoint, the CPU library only): the trainer's JSON checkpoint with the trainer's
    own integrity checks (the whole state validated), then the parameters alone, on `route`'s column."""
    var data = byte_json_checkpoint_read_path(path, 1)
    var shape = byte_shape_of_data(data)
    # lane lm2b: the door's order (bindings/byte_lm_host_trainer_native_door.mojo `byte_lm_host_inference_checkpoint`:
    # the file read and admitted, then the construction's `threaded` bool check, then `_host_threads`); the words
    # from training/byte_lm_schema.mojo `byte_lm_late_option_hook`: threaded -2 not a bool; threads -1 None, -2 not
    # an int, 0 an int outside [1, 1024]
    if threaded == -2:
        raise Error("TypeError: threaded must be a bool")
    if threads == -2:
        raise Error("TypeError: threads must be an int or None")
    if threads == 0 or threads > 1024:
        raise Error("ValueError: threads must be in [1, 1024]")
    var count = 0 if threads < 0 else threads
    _gpu_thread_options(threaded, count)
    var parameters = List[Float32]()
    swap(parameters, data.parameters)
    var profile = _host_profile(shape)
    return _inference_state(LmInferenceCell(shape^, parameters^, threaded, count, profile^,
                                            byte_lm_route_entries(route)))
