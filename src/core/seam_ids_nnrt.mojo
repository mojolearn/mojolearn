# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NN STACK UNIT'S SEAM WORDS (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; seam ids 100-199): the
numbers a family unit's call into the neural stack (autograd / training runtime and the sequence, mamba, transformer
and x_cnn kernels it dispatches) carries through `core/split_unit.mojo` SPLIT_OP_SEAM to the neural stack units. Which
units these are: capi/split/unit_nnrt.mojo THE NEURAL STACK UNITS;
capi/split/front/autograd/seam_nnrt_entries.mojo names the unit of each entry. Constants only, no import: the single
forms (autograd/seam_nnrt_*.mojo), their split forms (capi/split/front/autograd/seam_nnrt_*.mojo) and the unit roots
import it; it is never overlaid.

THE RULE (split-stack.md): a family's COARSE call into the stack (a route's entry, a whole fit, a whole inference, a
batch source opened or moved once per fit) is one of these seams, resolved once per that coarse operation; a HOT inner
call (per row, element, step, token, batch) is a LEAF the family links directly (a small module with no heavy import).
"""

# ---- the seams (ints[0] of SPLIT_OP_SEAM)

#: A route's entry (a member's kernel table, a function table, a member entry): ints[1] one of the NNRT_ENTRY_* words
#: below, addresses[0] an Int the unit sets to the entry's code address. Once per route (a state's construction) or per
#: function plan (once per function per process); every later call goes through the plan's EntryRef as before.
comptime SEAM_NNRT_ENTRY = 100
#: SCVI.train (autograd/scvi_model.mojo `scvi_fit` on this library's column): once per fit.
comptime SEAM_NNRT_SCVI_FIT = 101
#: one SCVI inference method over every cell (autograd/scvi_model.mojo `scvi_infer`): once per inference call.
comptime SEAM_NNRT_SCVI_INFER = 102
#: a BatchSource state read by another family's fit (autograd/session_member.mojo `session_batch_source_*`): once
#: per fit call each.
comptime SEAM_NNRT_SOURCE_OPEN = 103
comptime SEAM_NNRT_SOURCE_MOVED = 104
comptime SEAM_NNRT_SOURCE_SPEC = 105
comptime SEAM_NNRT_SOURCE_OPEN_AT = 106
comptime SEAM_NNRT_SOURCE_POSITION_OUT = 107
#: the byte-LM schedule session's destruction entry (training/byte_lm_door_run.mojo
#: `byte_lm_schedule_session_release_v1`; lane w58-finish, 2026-12-13): addresses[0] an Int the unit sets to its code
#: address. Not an NNRT_ENTRY_* word: those are descriptor entries (a status and an error sink); this one takes the
#: session's address and cannot refuse (core/byte_lm_schedule_cell_words.mojo `ByteScheduleRelease` and the
#: ownership contract). Once per LanguageModelTrainer(devices=) training cell (lane w540-p4: was per
#: the retired multi-device byte LM trainer class construction); the cell keeps it for its one free.
comptime SEAM_NNRT_BYTE_SCHEDULE_RELEASE = 108
#: the recipe tools' calls into NnSequential (sequence/seam_nn_sequential.mojo), answered by the unit that holds the
#: NnSequential family (the nnlayer unit, not the stack unit): once per recipe / verify_recipe call.
#: addresses [0] the JsonDoc; ints [1] the Sequential's member state, [2] the recipe's node (INTO) or spec (LOAD).
comptime SEAM_NN_SEQ_RECIPE_INTO = 110
comptime SEAM_NN_SEQ_RECIPE_LOAD = 111
#: verify_model's report of a Sequential file (sequence/sequential_member.mojo `sequential_file_report`), answered by
#: the nnlayer unit: once per verify_model call. addresses [0] the DeviceRoute, [1] path, [2] sha256, [3] the execution
#: device (Strings), [4] the VerifyGiven, [5] the caller's String answer; ints [1] nbytes, [2] seed, [3] rows asked,
#: [4] id range asked, [5] graph nodes asked, [6] graph edges asked.
comptime SEAM_NN_SEQ_FILE_REPORT = 112

# ---- the entries (ints[1] of SEAM_NNRT_ENTRY): each the column's entry (host on the CPU library, device on a GPU one)

#: sequence/model_host_dispatch.mojo / sequence/model_device_dispatch.mojo `model_native_v1`
comptime NNRT_ENTRY_SEQ_MODEL = 0
#: sequence/xseq_glue_host.mojo `x_sequence_glue_host_v1` / sequence/xseq_glue_device.mojo `x_sequence_glue_device_v1`
comptime NNRT_ENTRY_XSEQ_GLUE = 1
#: x_cnn/host/entry_runs_host.mojo `x_cnn_host_entry_v1` / x_cnn/entry_runs.mojo `x_cnn_entry_v1`
comptime NNRT_ENTRY_XCNN = 2
#: mamba/host/native_block_dispatch.mojo `mamba_host_state_v1` / mamba/native_state_dispatch.mojo `mamba_state_v1`
comptime NNRT_ENTRY_MAMBA_STATE = 3
#: training/byte_lm_host_session_entry.mojo `byte_lm_host_sessions_v1` / byte_lm_session_entry.mojo `byte_lm_sessions_v1`
comptime NNRT_ENTRY_BYTE_LM_SESSIONS = 4
#: training/byte_lm_host_trainer_dispatch.mojo `host_trainer_native_v1` / byte_lm_native_dispatch.mojo `byte_lm_native_v1`
comptime NNRT_ENTRY_BYTE_LM_TRAINER = 5
#: training/byte_lm_host_glue_entry.mojo `byte_lm_host_glue_v1` / training/byte_lm_glue_entry.mojo `byte_lm_glue_v1`
comptime NNRT_ENTRY_BYTE_LM_GLUE = 6
#: training/host/native_primitive_dispatch.mojo `host_primitive_v1` / training/native_primitive_dispatch.mojo
#: `native_primitive_v1`
comptime NNRT_ENTRY_TRAIN_PRIMITIVE = 7
#: training/host/optimizer_native.mojo `optimizer_host_v1` / training/optimizer_native_gpu.mojo `optimizer_gpu_v1`
comptime NNRT_ENTRY_OPTIMIZER = 8
#: training/fn_entry_nn2b.mojo `nn2b_fn_entry_v1` (both columns)
comptime NNRT_ENTRY_NN2B_FN = 9
#: autograd/import_entry_nn2b2.mojo `nn2b2_import_entry_v1` (both columns)
comptime NNRT_ENTRY_NN2B2_IMPORT = 10
#: autograd/hf_catalog_verify.mojo `hf_catalog_verify_v1` (both columns)
comptime NNRT_ENTRY_HF_CATALOG = 11
#: autograd/session_member.mojo `session_member_v2` (NnSession's member entry: the program runtime's own face)
comptime NNRT_ENTRY_SESSION_MEMBER = 12
#: autograd/session_member.mojo `nn1_gradcheck_entry_v1`
comptime NNRT_ENTRY_NN1_GRADCHECK = 13
#: autograd/session_member.mojo `nn1_seal_entry_v1`
comptime NNRT_ENTRY_NN1_SEAL = 14
#: autograd/model_verify_entry.mojo `model_verify_fn_entry_v1` (`mojolearn.model_verify.v1`; both columns)
comptime NNRT_ENTRY_MODEL_VERIFY = 15
#: training/byte_lm_door_run.mojo `byte_lm_schedule_v1` (lane w57-trainer, 2026-12-13: the cooperative multi-GPU byte-LM
#: schedule table, both columns compile the one entry; asked by training/seam_byte_schedule.mojo once per
#: LanguageModelTrainer(devices=) training cell (lane w540-p4: was the retired multi-device byte LM trainer class), then called
#: through the cell's descriptor record as before)
comptime NNRT_ENTRY_BYTE_LM_SCHEDULE = 16
#: training/byte_lm_door_run.mojo `byte_lm_schedule_cell_v1` (lane w57-trainer: the schedule session's NEW, once per
#: trainer construction; its destruction is SEAM_NNRT_BYTE_SCHEDULE_RELEASE above)
comptime NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL = 17
#: sequence/seq_member_store.mojo `seq_member_store_v1` (lane w75-seq-rows, 2026-12-14: the x_sequence member device
#: store of a GPU column, the `fifth` slot of the MLP / Sequence / CNN route rows, sequence/member_route_rows_fam2g.mojo;
#: what bindings/_mojolearn_x_sequence.mojo published as entry 1 of its table before e8b04101e1). GPU column only: the
#: host column refuses (split_not_here); its rows never ask.
comptime NNRT_ENTRY_SEQ_MEMBER_STORE = 18
#: lane w981 (2026-12-28): the sequence model table is three entries by group of operations
#: (sequence/neural_model_ops.mojo THE TABLE'S THREE GROUPS). NNRT_ENTRY_SEQ_MODEL above is `model_native_v1`, a
#: Sequential's whole-model engine (unit nnseq). The two below are the estimators' fits and their consumed outputs,
#: sequence/fits_host_dispatch.mojo / fits_device_dispatch.mojo `fits_native_v1` (the MLP, Sequence and CNN routes; unit
#: nnfits), and the layer operations, sequence/layer_ops_host_dispatch.mojo / layer_ops_device_dispatch.mojo
#: `layer_ops_native_v1` (the LayerNorm and MoE layer routes and the training functions' companion; unit nnops). Each
#: asked once per route or function plan, as the one table was.
comptime NNRT_ENTRY_SEQ_FITS = 19
comptime NNRT_ENTRY_SEQ_OPS = 20
#: (lane w981: the words 10, 11 and 15, NN2B2_IMPORT, HF_CATALOG and MODEL_VERIFY, are unchanged; the unit that answers
#: them is nnimport, which the split form names)
#: audit w981a (2026-12-28): the session member's parts (autograd/session_parts.mojo), the second, third and fourth
#: entries of the NnSession route: autograd/session_program_member.mojo `session_program_v1` (unit nnprogram),
#: autograd/session_fit_member.mojo `session_fit_v1` (unit nnprogfit), autograd/session_owned_member.mojo
#: `session_owned_v1` (unit nnowned). Both columns compile the one entry each; asked once per route
comptime NNRT_ENTRY_SESSION_PROGRAM = 21
comptime NNRT_ENTRY_SESSION_FIT = 22
comptime NNRT_ENTRY_SESSION_OWNED = 23
#: audit w981a: the block layers' kernel tables an NN_BLOCK state and a CausalLM hold (mamba/nn_block_entries.mojo;
#: unit nnblocks), each asked once per block construction or model build. The host column's / a GPU column's:
#: mamba/host/native_block_dispatch.mojo `mamba_host_block_v1` / mamba/native_block_dispatch.mojo `mamba_block_v1`
comptime NNRT_ENTRY_MAMBA_BLOCK = 24
#: transformer/host/native_block_dispatch.mojo `transformer_host_block_v1` / transformer/native_block_dispatch.mojo
#: `transformer_block_v1`
comptime NNRT_ENTRY_TRANSFORMER_BLOCK = 25
#: training/neural_host_dispatch.mojo families 2 (the fixed15_v1 Transformer layer) and 0 (the CausalLM's embedding,
#: RMSNorm and linear primitives): the host column only, a GPU column's unit refuses
comptime NNRT_ENTRY_HOST_LAYER15 = 26
comptime NNRT_ENTRY_HOST_PRIMITIVE = 27
#: transformer/causal_session_entry.mojo `causal_sessions_transformer_v1`, mamba/causal_session_entry.mojo
#: `causal_sessions_mamba_v1`: a GPU column only, the host column's unit refuses
comptime NNRT_ENTRY_SESSIONS_TRANSFORMER = 28
comptime NNRT_ENTRY_SESSIONS_MAMBA = 29
#: lane w1083 (2026-12-28): mamba/native_decode_dispatch.mojo `mamba_decode_sessions_v1`, the resident decode sessions of
#: a Mamba block (unit nnblocks): a GPU column only, the host column's unit refuses. Asked once per block construction or
#: model build (mamba/nn_block_entries.mojo `decode`) and held
comptime NNRT_ENTRY_MAMBA_DECODE = 30
#: audit w1083a: the same file's token entries, `mamba{1,2,3}_decode_step_v1` at STEP + kind and
#: `mamba{1,2,3}_decode_run_v1` at RUN + kind (kind 0 Mamba1, 1 Mamba2, 2 Mamba3): a GPU column only. A session asks for
#: its two once at its open and holds them
comptime NNRT_ENTRY_MAMBA_DECODE_STEP = 31
comptime NNRT_ENTRY_MAMBA_DECODE_RUN = 34
#: lane S7 (2027-01-01): autograd/network_entry.mojo `network_fn_entry_v1` (`mojolearn.neuralops.network.v1`: PINN, DeepONet, PINO; both
#: columns; unit nnprogfit, which holds the training loop it calls)
comptime NNRT_ENTRY_NETWORK_FN = 37
#: The split form's shared slot holds a list of this length: a change of it moves that slot's name and version
#: (capi/split/front/autograd/seam_nnrt_entries.mojo SplitNnrtEntries)
comptime NNRT_ENTRY_COUNT = 38
