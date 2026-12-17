# THE C LIBRARY, PASS 3: THE NEURAL AND LANGUAGE-MODEL SURFACE (lane NN0 NN-DESIGN, 2026-12-06)

The design asked for by docs/plans/C_LIBRARY_PASS3_SPEC.md section 5.2 and question Q4: how the 120 public names of
the NN (82) and LM (38) rows of that spec's section 1.6 reach every language through the one C library, from the
same data, with no call from the core into any language (AGENTS.md:212-225). It is written so that the wave-2 lanes
NN1, NN2a, NN2b, NN3, LM1, LM2, LM3 (section 14) can work from it alone. It decides nothing that is Andrew's: section
15 lists those decisions, each with a recommendation; the first is Q4 itself.

Nothing was run. Every fact below was read with git and rg at lane/p3-nn0 = lane/pass3 2e6eff8076 and carries its
file:line; where a fact could not be established by reading it says so. Paths of the Python package are under
bindings/mojolearn/ unless they start with bindings/ or another top directory.

Sources read: AGENTS.md (Care, parts 1, 2, 5, 6 headings), ~/mojolearn-evidence/briefs-20261205/_common.md and
pass3-common.md, docs/plans/C_LIBRARY_PASS3_SPEC.md (sections 1.2-1.7, 2.6, 3.3, 4, 5, 6, 7, 8),
docs/plans/SCHEMA_READER_SPEC.md (grammar table and C-list), docs/plans/PYTHON_OUT_OF_CORE.md:30-106,
capi/mojolearn_core.h (whole), core/member_state_table.mojo (whole), autograd/ops_api.mojo (header, codes, session
store, `op_packed`, `capture`, `step`), autograd/autograd_ops_frontend_run.mojo, autograd/model_descriptor.mojo
(whole), autograd/model.mojo:150-530, sequence/model_host_dispatch.mojo:1-140, the Python files of every NN / LM
name (structure by rg), bindings/autograd_ops_frontend_pyapi_door.mojo:1473-1514, bindings/sequential_description_
pack.mojo (function list), the core entries named in section 2, checks/oracle_fixtures/{blocks,cnn,sequence,training,
generator}, the 0.9.1 table of public names (NN / LM rows; deleted 2026-12-16, in git at
7a341c3efd:tools/oracle/endpoint_map.tsv).

---------------------------------------------------------------------------------------------------------------------

## 1. THE DECISION (Q4) IN ONE TABLE

| question | answer (recommended; Andrew decides, section 15 QN1) |
|---|---|
| one handle mechanism or a second? | ONE: every NN / LM object with state is a MEMBER STATE of the C state table (core/member_state_table.mojo:97 `member_state_mint`, :132 `member_state_at`), made by `mojolearn_estimator_new_named`, used through the member calls of ABI 8 / 9, freed by `mojolearn_member_free`. A second handle surface would be a second mechanism (spec 5.1; AGENTS.md:94-104). |
| the PROGRAM handle of spec 5.2 (a) | KEPT, as the session's own form: `ops.Session` is a member (family 62); every operation of the session is a METHOD of that member, described by the schema with named parameters; tensors, session optimizers, captured programs, scan cells and custom ops are SESSION-RELATIVE ids the core already mints and checks (autograd/ops_api.mojo:13-14: `(generation << 24) | (slot + 1)`; programs :4787-4799). `ops.Program`'s methods are session methods taking `program`. This is option (a) of spec 5.2 delivered through the generic member calls instead of seven bespoke `mojolearn_program_*` functions. |
| Sequential, UNet, LanguageModel | a member (family 63) built by its LAYER METHODS, as in Python (`Sequential().linear(16).relu()`, _x_sequence_model.py:317-336): each layer is a schema method of Sequential with its own named parameters, output SELF. Sequential is NOT lowered to an ops Program: it has its own description words (autograd/model.mojo:232-236 SPEC2) and its own fused trainer (autograd/model_execution.mojo, `model_fit_native`), which a refactor keeps (AGENTS.md:314-318, :355-356). UNet and LanguageModel are named constructors of the same family. |
| standalone layers, blocks, optimizers, schedules, tokenizers, trainers, Hugging Face models | members per kind (option (b) of spec 5.2), because each is a standalone object with weights, forward / backward / step methods and its own state in Python today (section 2), as in PyTorch; serving them as session programs would change their API (AGENTS.md:140-163). |
| user code | captured programs only (spec 5.3, Q2): `custom_op`, `scan`, `checkpoint`, `gradcheck`, `run_if` / `while_loop` / `fit_if` conditions take Program ids; no function pointer, no callback (AGENTS.md:214-216). |
| what the C ABI gains | four deltas on ABI 9's `mojolearn_member_call_named` (section 6.2: positional values, an array block of rank 0-8, state outputs, the TENSORS value kind), two dtypes (F16, BF16), deferred free of held states (section 3.3). No new function per NN class. |
| scope | every name of the NN and LM rows, the Hugging Face loaders and the byte-LM trainers included (AGENTS.md:226-228 "every algorithm and public operation"); the exceptions are the 2 + 1 exception classes (AO) and GPT2Tokenizer (Q15). |

Rejected: (b) everywhere (a member per op: ~200 families of one method each, a state per op, the graph lost); a
dedicated `mojolearn_program_*` / `mojolearn_layer_*` surface (a second handle table, second refusal path, second
lifetime rule, second generator template; everything it would carry the member calls already carry once section 6.2
is in).

---------------------------------------------------------------------------------------------------------------------

## 2. THE INVENTORY (120 names)

Columns: the public name; its kind (spec 1.2); its Python definition; how Python reaches the core today (the door
under bindings/); where the computation lives in core (file:line of the Python-free entry or body); its C form
(family.kind or function file, section 8 / 7); the owning lane (section 14). "R" in the core column: Python-free
bodies exist but the sequence that calls them lives in the door (the door's logic must move to core first).

### 2.1 The session, programs and import (NN1; NN2b for the import functions)

| name | kind | Python definition | Python reaches core | core computation | C form | lane |
|---|---|---|---|---|---|---|
| ops.Session | NM | ops.py:147 (methods :244-3849) | `_SESSION_CALL` ops.py:4430 = `ops_session_call` of `_mojolearn_x_sequence` (bindings/autograd_session_frontend_pyapi_door.mojo, bindings/autograd_ops_frontend_pyapi_door.mojo: per-op admission, e.g. linear / conv2d :1473-1500) | `OpsSession[E]` autograd/ops_api.mojo:454 (op :1757, upload :666, download :1013, backward :1113, optimizer :1351, step :1563, capture :4715, run_program :4932); open / find / close :5816-5889; opened by sequence/model_host_dispatch.mojo:85-96 (SESSION_OPEN) | 62.0 NN_SESSION; ops = methods | NN1 |
| ops.Program | NM | ops.py:3850 (methods :3890-4214) | `_PROGRAM_CALL` ops.py:4432 = `ops_program_public_call` (bindings/autograd_program_public_dispatch_pyapi_unpack.mojo, autograd_program_pyapi_door.mojo) | `OpsProgram` autograd/program.mojo; replay autograd/program_executor.mojo; fit `ops_program_fit_native` (ops.py:4381); save / load autograd/model_checkpoint.mojo:791, :810 | session-relative id; its methods are 62.0 methods taking `program` | NN1 |
| ops.BatchSource | NM | ops.py:4217 | `_BATCH_SOURCE_CALL` ops.py:4436 (bindings/batch_source_pyapi_door.mojo, batch_source_class_door.mojo) | autograd/batch_source.mojo (`BATCH_SOURCE_FIT_WORDS`, read by autograd/model_descriptor.mojo:20, :198-207) | 62.1 | NN1 |
| ops.gradcheck | FN | _gradcheck.py:30 | the session calls of _gradcheck.py (lines not traced) | autograd/nn_gradcheck.mojo | function `ops.gradcheck` (core/schema/functions/nn_ops.json) | NN1 |
| ops.GradcheckError | AO | _gradcheck.py:11 | exception class | - | refusal text with its class word; each adapter raises its own | - |
| import_model | FN | importers/_program.py:84 | `_IMPORT_NATIVE` importers/_program.py:133-135 (bindings/autograd_import_frontend_pyapi_door.mojo) | `program_import_request` via sequence/model_host_dispatch.mojo:58-62 (PROGRAM_IMPORT); autograd/import_lower.mojo, import_resolve.mojo | function; output a state 62.2 ImportedProgram | NN2b |
| importers.supported_ops | FN | importers/__init__.py:21 | native (line not traced) | autograd/import_api.mojo (table: not traced) | function | NN2b |
| importers.onnx.read | FN | importers/onnx.py:30 | `_READER_NATIVE` (importers/_graph.py; bindings/autograd_reader_frontend_pyapi_door.mojo) | autograd/import_reader_dispatch.mojo:58 (`ONNX_READER_ABI` :12) | function; output a state 62.3 GraphIR | NN2b |
| importers.UnsupportedModel | AO | importers/_graph.py:42 | exception class | - | refusal text | - |

### 2.2 Sequential and its layers (NN2a)

| name | kind | Python definition | Python reaches core | core computation | C form | lane |
|---|---|---|---|---|---|---|
| Sequential | NM | _x_sequence_model.py:145 (layer methods :311-2385, compile :2393, fit :2747, train_step :2861, train_steps :2910, loss_and_grads :2955, apply_gradients :2992, forward :3022, evaluate :3055, next_tokens :3085, state_dict / load_state_dict :3183 / :3121, save_checkpoint :3251, export :3286, from_checkpoint :3318, load :3344, sliding_window_inference :3370, predict :3516, predict_proba :3581) | `_SEQUENTIAL_ENTRY` :3761; the description is BUILT in the door: bindings/sequential_description_pack.mojo (1,942 lines, Python objects: `sequential_add` :363, `_sequential_add_named` :374, containers :1328-1424, `sequential_compile` :1424, `sequential_native_description` :1556), sequential_description_unpack.mojo `SequentialDescription` :34 | R for the description (the words' validator is core: autograd/model.mojo:378 `parse_model`, :476 `parse_model_v2`); E for fit / predict / step: sequence/model_host_dispatch.mojo:24 `model_native_v1` -> autograd/model_descriptor.mojo:290 `model_request_execute` (fit :303, step :316, predict :322); checkpoint autograd/model_checkpoint.mojo:359 / :561 | 63.0 NN_SEQUENTIAL | NN2a |
| UNet | NM | _x_sequence_unet.py:13 (a function returning a Sequential) | as Sequential (bindings/sequential_unet_unpack.mojo) | as Sequential | named constructor `UNet` of 63.0 | NN2a |
| LanguageModel | NM | _x_sequence_language_model.py:17 (as UNet) | as Sequential (bindings/sequential_language_model_unpack.mojo) | as Sequential | named constructor `LanguageModel` of 63.0 | NN2a |
| Conv3d | NM | _x_sequence_layers.py:14 | a layer object given to `Sequential.add` (its native entry was `_SEQUENTIAL_ENTRY`; its invariant check checks/native_tests/nn_conv3d.mojo, reference torch 2.15.0 torch.nn.Conv3d) | layer code 73 (_x_sequence_model.py:48), autograd/nn_conv3d_layers.mojo | 64.17 layer spec | NN2a |
| ConvTranspose2d | NM | _x_sequence_layers.py:59 | as Conv3d | layer code 57 (_x_sequence_model.py:31) | 64.18 layer spec | NN2a |
| ConvTranspose3d | NM | _x_sequence_layers.py:105 | as Conv3d | layer code 79 (:51), autograd/nn_layers3d.mojo | 64.19 layer spec | NN2a |
| Upsample | NM | _x_sequence_layers.py:151 | as Conv3d | layer code 65 / 80 (:35, :51) | 64.20 layer spec | NN2a |
| AFNO2D | NM | _x_sequence_layers.py:188 | as Conv3d | layer code 82 (:57), autograd/nn_afno.mojo | 64.21 layer spec | NN2a |
| Conv2d | NM | _cnn_layers.py:31 | bindings/xcnn_conv_native_door.mojo | x_cnn/host/entry_runs_host.mojo:641 (host); device entry not traced | 64.0 | NN2a |
| Conv1d | NM | _cnn_layers.py:173 | as Conv2d | as Conv2d | 64.1 | NN2a |
| MaxPool2d | NM | _cnn_layers.py:230 | bindings/xcnn_pool_native_door.mojo | as Conv2d | 64.2 | NN2a |
| AvgPool2d | NM | _cnn_layers.py:276 | as MaxPool2d | as Conv2d | 64.3 | NN2a |
| MaxPool1d | NM | _cnn_layers.py:319 | as MaxPool2d | as Conv2d | 64.4 | NN2a |
| AvgPool1d | NM | _cnn_layers.py:336 | as MaxPool2d | as Conv2d | 64.5 | NN2a |
| BatchNorm2d | NM | _cnn_layers.py:377 | bindings/xcnn_bn_native_door.mojo | as Conv2d | 64.6 | NN2a |
| BatchNorm1d | NM | _cnn_layers.py:509 | as BatchNorm2d | as Conv2d | 64.7 | NN2a |
| Dropout2d | NM | _cnn_layers.py:521 | bindings/xcnn_common_door.mojo (native entry `_XCNN`; its invariant check checks/native_tests/cnn_blocks.mojo, reference torch 2.15.0 torch.nn.Dropout2d) | as Conv2d | 64.8 | NN2a |
| AdaptiveAvgPool2d | NM | _cnn_layers.py:630 | xcnn_pool_native_door.mojo | as Conv2d | 64.9 | NN2a |
| AdaptiveMaxPool2d | NM | _cnn_layers.py:650 | as above | as Conv2d | 64.10 | NN2a |
| BasicBlock | NM | _cnn_layers.py:672 | bindings/xcnn_*_door.mojo (which file: not traced) | as Conv2d | 64.11 | NN2a |
| GCNConv | NM | _cnn_graph.py:19 | bindings/xcnn_graph_native_door.mojo | as Conv2d (graph runs; the operation codes not traced) | 64.12 | NN2a |
| SAGEConv | NM | _cnn_graph.py:116 | as GCNConv | as GCNConv | 64.13 | NN2a |
| LayerNorm | NM | _x_sequence_norm.py:141 | bindings/sequence_layers_native_door.mojo | sequence/sequence_ops_dispatch.mojo via sequence/model_host_dispatch.mojo:47-56 (host serves LayerNorm and MoE) | 64.14 | NN2a |
| MoEBlock | NM | _x_sequence_moe.py:50 | bindings/sequence_moe_native_door.mojo | as LayerNorm | 64.15 | NN2a |
| Embedding | NM | embedding.py:39 (format "mojolearn-embedding-1" :20) | bindings/embedding_layer_native_door.mojo (`entry_ref_call`, :32) | the training primitives PRIM_EMBED_FORWARD 0 / BACKWARD 1 (core/native_descriptor_abi.mojo, training/host/native_primitive_dispatch.mojo:74); which entry the door resolves: not traced | 64.16 | NN2a |
| SCVI | NM | _scvi.py:44 | `scvi_call` (_scvi.py:25, :35; bindings/scvi_pyapi_door.mojo:540 `scvi_call_py`) | autograd/scvi_model.mojo; no typed entry found (R) | 69.0 NN_SCVI | NN2a |

### 2.3 Optimizers, schedules, generator, training functions (NN2b)

| name | kind | Python definition | Python reaches core | core computation | C form | lane |
|---|---|---|---|---|---|---|
| SGD | NM | _training_impl.py:430 (init :502; step :393, step_device :344, step_accumulated :412, state_dict :361, load_state_dict :374, zero_grad :386, io :309-342) | `_OPT_NATIVE` _training_impl.py:1583 (bindings/optimizer_public_door.mojo; refusal policy training/optimizer_config.mojo, optimizer_input_plan.mojo per :153-154) | training/host/optimizer_native.mojo:12 (host), training/optimizer_native_gpu.mojo:12 (device) | 66.0 NN_OPTIM | NN2b |
| Adam | NM | _training_impl.py:514 | as SGD | as SGD | 66.1 | NN2b |
| AdamW | NM | _training_impl.py:602 | as SGD | as SGD | 66.2 | NN2b |
| RMSprop | NM | _x_sequence_optim.py:95 | `_SeqOptimizer` :82 / `_ResidentState` :27 (step :77; image `_mojolearn_x_sequence` `optimizer_resident_*`) | sequence/opt_entry_host.mojo:54 (host); the device form: the x_sequence image's resident steps (file not traced) | 66.3 | NN2b |
| Adagrad | NM | _x_sequence_optim.py:165 | as RMSprop | as RMSprop | 66.4 | NN2b |
| Lion | NM | _x_sequence_optim.py:231 | as RMSprop | as RMSprop | 66.5 | NN2b |
| Adafactor | NM | _x_sequence_optim.py:410 | `_ResidentState` (`adafactor_resident_*`) | as RMSprop | 66.6 | NN2b |
| LAMB | NM | _x_sequence_optim.py:449 | `lamb_resident_*` | as RMSprop | 66.7 | NN2b |
| Adamax | NM | _x_sequence_optim.py:292 | as RMSprop | as RMSprop | 66.8 | NN2b |
| NAdam | NM | _x_sequence_optim.py:348 | as RMSprop | as RMSprop | 66.9 | NN2b |
| StepLR | NM | _x_sequence_sched.py:60 (`_LrTable` _training_impl.py:859: lr_at :868, lr_values :872, bits_at :876) | bindings/optimizer_schedule_native_door.mojo, lr_schedule_block_door.mojo | sequence/lr_table.mojo (`LrSpec`, `lr_spec_fill`; training/optimizer_schedule_plan.mojo:9) | 67.0 NN_SCHEDULE | NN2b |
| ExponentialLR | NM | _x_sequence_sched.py:111 | as StepLR | as StepLR | 67.1 | NN2b |
| OneCycleLR | NM | _x_sequence_sched.py:157 | as StepLR | as StepLR | 67.2 | NN2b |
| training.ConstantLR | NM | _training_impl.py:913 | as StepLR | as StepLR | 67.3 | NN2b |
| training.WarmupLinearLR | NM | _training_impl.py:956 | as StepLR | as StepLR | 67.4 | NN2b |
| training.WarmupCosineLR | NM | _training_impl.py:1004 | as StepLR | as StepLR | 67.5 | NN2b |
| training.Generator | NM | _training_impl.py:1122 (uniform :1178, normal :1192, kaiming / xavier :1208-1233, dropout :1237, dropout_backward :1263, state_dict :1151) | `_native_generator_bridge` (_training_impl.py:105) | training/host/native_primitive_dispatch.mojo op 6 `neural_rng_host_into` (training/mojolearn_training_host_impl.mojo:120); device training/neural_rng_dev_run.mojo:35 | 68.0 NN_GENERATOR | NN2b |
| clip_grad_norm_ | FN | _training_impl.py:650 | `_mojolearn_training` (door not traced) | training/ (the clip of the optimizer contract; entry not traced) | function | NN2b |
| cross_entropy | FN | _training_impl.py:717 | bindings/training_cross_entropy_native_door.mojo | primitive op 8 `ce_loss_host_into` (training/host/native_primitive_dispatch.mojo:46) | function | NN2b |
| layer_norm_forward | FN | _x_sequence_norm.py:51 | bindings/sequence_layers_native_door.mojo | as LayerNorm | function | NN2b |
| layer_norm_backward | FN | _x_sequence_norm.py:95 | as above | as LayerNorm | function | NN2b |
| training.numeric_mode_used | FN | _training_impl.py:778 | `training_numeric_mode` | the library's mode (capi/mojolearn_core.h:375-378 `mojolearn_core_column`) | function (answers the library's column) | NN2b |
| training.vendor_used | FN | _training_impl.py:795 | `training_vendor` | as above | function | NN2b |
| training.accumulate_grads | FN | _training_impl.py:1073 | `accumulate` | `accumulate_host_into` (training/host/native_primitive_dispatch.mojo imports) | function | NN2b |
| training.accumulation_is_aligned | FN | _training_impl.py:1050 | `accumulation_is_aligned` | training/ (body not traced) | function | NN2b |
| training.embedding_forward | FN | _training_impl.py:1282 | bindings/training_embedding_native_door.mojo | PRIM_EMBED_FORWARD 0 | function | NN2b |
| training.embedding_backward | FN | _training_impl.py:1305 | as above | PRIM_EMBED_BACKWARD 1 | function | NN2b |
| training.rms_norm_forward | FN | _training_impl.py:1332 | bindings/training_rms_native_unpack.mojo | PRIM_NORM_FORWARD 2 | function | NN2b |
| training.rms_norm_backward | FN | _training_impl.py:1357 | as above | PRIM_NORM_BACKWARD 3 | function | NN2b |
| training.linear_forward | FN | _training_impl.py:1427 | bindings/training_linear_native_unpack.mojo | PRIM_LINEAR_FORWARD 4 | function | NN2b |
| training.linear_backward | FN | _training_impl.py:1454 | as above | PRIM_LINEAR_BACKWARD 5 | function | NN2b |
| training.chunked_lm_head_loss | FN | _training_impl.py:1495 | `chunked_lm_head_v2_loss` / `_train` | `chunked_lm_head_v2_loss_host_into` (native_primitive_dispatch.mojo imports) | function | NN2b |
| training.mlp_inference_sessions | FN | _training_impl.py:1543 | `small_mlp_program` (x_sequence image) | autograd/small_mlp_program.mojo | function | NN2b |
| training.residual_dropout | FN | _residual_dropout_impl.py:6 | door not traced | body not traced | function | NN2b |
| training.residual_dropout_backward | FN | _residual_dropout_impl.py:25 | as above | as above | function | NN2b |

### 2.4 Mamba and Transformer blocks and their decode sessions (NN3)

| name | kind | Python definition | Python reaches core | core computation | C form | lane |
|---|---|---|---|---|---|---|
| Mamba1Block | NM | _mamba_impl.py:383 (base `_MambaBase` :191: state_dict :243, load_state_dict :258, backward :328; forward :481, step :508, allocate_state :466, decode_session :528) | bindings/mamba_public_native_door.mojo (image `_mojolearn_mamba`: mamba1_forward / _backward / _decode_step / _session_*) | mamba/host/native_block_dispatch.mojo:58 and :111 (host); `mamba_block_api_v1` of the device image | 65.0 NN_BLOCK | NN3 |
| Mamba2Block | NM | _mamba_impl.py:686 | as Mamba1Block | as Mamba1Block | 65.1 | NN3 |
| Mamba3Block | NM | _mamba_impl.py:1055 | as Mamba1Block (+ mamba3 tape: bindings/mamba3_prefill_session_pyapi_door.mojo) | as Mamba1Block | 65.2 | NN3 |
| TransformerBlock | NM | _transformer_impl.py:289 (state_dict :471, load_state_dict :486, allocate_state :577, forward :643, step :671, backward :694, decode_session :725) | bindings/transformer_public_native_door.mojo | transformer/host/native_block_dispatch.mojo:63; `transformer_block_api_v1` | 65.3 | NN3 |
| mamba.Mamba1DecodeSession | NM | _mamba_impl.py:560 (step :607, decode :622, sync_state :646, load_state :651, close :656) | mamba1_session_* | mamba/causal_session_entry.mojo:21 (registries named per tier :17) | 65.4 | NN3 |
| mamba.Mamba2DecodeSession | NM | _mamba_impl.py:869 | mamba2_session_* | as above | 65.5 | NN3 |
| mamba.Mamba3DecodeSession | NM | _mamba_impl.py:1241 | mamba3_session_* | as above | 65.6 | NN3 |
| transformer.TransformerDecodeSession | NM | _transformer_impl.py:774 (step :819, forward :829, decode :838, sync_state :855, load_state :860, close :866, discard :874) | transformer_decode_session_* | transformer/causal_session_entry.mojo:235 (DECODE_SESSIONS :38-39) | 65.7 | NN3 |
| Mamba1State | CU | _mamba_impl.py:135 | made by allocate_state | the session's state buffers | 65.8 (a state record; attributes) | NN3 |
| Mamba2State | CU | _mamba_impl.py:160 | as above | as above | 65.9 | NN3 |
| Mamba3State | CU | _mamba_impl.py:989 | as above | as above | 65.10 | NN3 |
| TransformerState | CU | _transformer_impl.py:195 (keys :250, values :261) | as above | as above | 65.11 | NN3 |

### 2.5 Tokenizers and corpora (LM1)

| name | kind | Python definition | Python reaches core | core computation | C form | lane |
|---|---|---|---|---|---|---|
| BpeTokenizer | NM | tokenizer.py:127 (from_ranks_file :178, from_token_bytes :199, from_files :219, encode_bytes :281, encode :297, encode_batch :320, decode_bytes :342, decode :357, decode_bytes_batch :372, decode_batch :384) | `_TOKENIZER_NATIVE` tokenizer.py:583 (bindings/tokenizer_public_native_door.mojo, p3_lm_tokenizer_cpython_unpack.mojo) | Python-free bodies tokenizer/encoding.mojo, vocab.mojo, impl/, fast/; GPU tokenizer/gpu/bpe_gpu_entry.mojo; no typed host entry (R) | 70.0 LM_TOKENIZER | LM1 |
| GPT2Tokenizer | NM | __init__.py:632-635 (deprecated name of BpeTokenizer) | as BpeTokenizer | as BpeTokenizer | not offered outside Python (Q15) | - |
| tokenizer.BpeVocabularyTrainer | NM | tokenizer.py:492 (train :533) | as BpeTokenizer | tokenizer/train/ | 70.1 | LM1 |
| tokenizer.TrainedBpeVocabulary | NM | tokenizer.py:392 (render_ranks :426, write_ranks :436, write_tokenizer_json :440, tokenizer :449) | as BpeTokenizer | as above | 70.2 | LM1 |
| lm_corpus.prepare | FN | lm_corpus.py:151 | `_NATIVE` lm_corpus.py:386 (bindings/lm_corpus_public_native_door.mojo, lm_corpus_files_door.mojo) | GPU corpus tokenizer/gpu/corpus_gpu.mojo:353-355; core/lm_batch_run.mojo | function; output a state 70.3 | LM1 |
| lm_corpus.TokenizedCorpus | NM | lm_corpus.py:103 (batches :135) | as prepare | as prepare | 70.3 | LM1 |
| lm_corpus.TokenBatches | NM | lm_corpus.py:221 (ids :254, prefetch :271, describe :295, data_schedule :299) | as prepare | core/lm_batch_run.mojo | 70.4 | LM1 |
| lm_corpus.require_vocabulary | FN | lm_corpus.py:320 | as prepare | as prepare | function (ESTIMATOR values) | LM1 |
| lm_corpus.tokenizer_for | FN | lm_corpus.py:344 | as prepare | as prepare | function; output a state 70.0 | LM1 |

### 2.6 The byte language model (LM2)

| name | kind | Python definition | Python reaches core | core computation | C form | lane |
|---|---|---|---|---|---|---|
| SmallByteLanguageModelTrainer | NM | _byte_lm_impl.py:211 (init :303; train_step :554, train_steps :577, evaluate :612, logits :658, next_bytes :694, state_dict :385, load_state_dict :510, export_gradients :410, save_checkpoint :714, export_checkpoint :718, export_checkpoint_binary :755, from_checkpoint_binary :776, from_checkpoint :799, from_checkpoint_bytes :818) | bindings/byte_lm_trainer_native_door.mojo, byte_lm_trainer_native_run.mojo, byte_lm_json_checkpoint_pyapi_door.mojo; image `_mojolearn_byte_lm` | training/byte_lm_session_entry.mojo:79, training/byte_lm_native_dispatch.mojo:143 (device); host training/byte_lm_host_trainer_dispatch.mojo:247 (`BYTE_HOST_TRAINER_ABI` :15), training/byte_lm_host_session_entry.mojo:64 | 71.0 LM_BYTE | LM2 |
| LanguageModelTrainer | NM | language_model.py:39 (an alias of the trainer) | as above | as above | the alias name of 71.0 (schema `alias`, SCHEMA_READER_SPEC C9) | LM2 |
| LanguageModelInference | NM | _byte_lm_host.py:82 (from_checkpoint :126, logits :175, loss_bits :199, loss :219, next_bytes :223, digest_ :164) | `_mojolearn_byte_lm_host` (_byte_lm_host.py:42-55; bindings/byte_lm_host_compat_pyapi_door.mojo) | training/byte_lm_host_dispatch.mojo:57 (`BYTE_HOST_NATIVE_ABI` :11, 5 operations :12) | 71.1 (CPU library only) | LM2 |
| ByteLanguageModelConfig | CU | _byte_lm_config.py:16 | Python dataclass; native shape :97 | the config words read by the entries | 71.2 spec value (role "spec") | LM2 |
| LanguageModelConfig | CU | language_model.py:38 | alias | - | the alias name of 71.2 | LM2 |

### 2.7 Hugging Face models (LM3)

| name | kind | Python definition | Python reaches core | core computation | C form | lane |
|---|---|---|---|---|---|---|
| models.CausalLM | NM | models/causal_lm.py:121 (init :137, load :150, forward :238, step :257, allocate_state :249, reset_state :253, generate :261, stream :287, generate_text :299, stream_text :311, resume_generation :323, check :327, state_dict :199, load_state_dict :226, digest_ :208) | `_NATIVE` (bindings/causal_lm_public_door.mojo 4,906 lines, causal_lm_construct_door.mojo 1,377, causal_lm_construct_run.mojo) | transformer/causal_session_entry.mojo:235 (LM sessions :40-41), mamba/causal_session_entry.mojo:21; the generation driver: which part is in the door and which in core is NOT established by reading (LM3's first item) | 72.0 LM_CAUSAL | LM3 |
| models.CausalLMState | CU | models/causal_lm.py:108 | `causal_state_init` | as CausalLM | 72.1 state record | LM3 |
| models.GenerationStream | NM | models/causal_lm.py:388 (read :391, info :395) | `causal_lm_read` | as CausalLM | 72.2 | LM3 |
| models.Checkpoint | NM | models/safetensors.py:128 (open :137, names :146, info :149, read :155) | `_NATIVE` models/safetensors.py:15 | the safetensors reader (file not traced; its native entries were checkpoint_open, checkpoint_read, checkpoint_close and the rest of checkpoint_*, with no outside reference and no invariant check in 0.9.1) | 72.3 | LM3 |
| models.SafetensorsFile | NM | models/safetensors.py:86 (names :95, info :98, read :108) | as Checkpoint | as Checkpoint | 72.4 | LM3 |
| models.Tokenizer | NM | models/tokenizer.py:71 (from_pretrained :100, encode :141, decode :153, pretokenize :124) | `_NATIVE` models/tokenizer.py:15 | tokenizer/ bodies (R) | 72.5 | LM3 |
| models.HFConfig | CU | models/config.py:76 | Python class holding the JSON dict | - (a config record) | 72.6 record | LM3 |
| models.ModelPlan | CU | models/config.py:111 | made by `plan_for` | the plan words | 72.7 record | LM3 |
| models.safetensors.TensorInfo | CU | models/safetensors.py:32 | a record | - | 72.8 record | LM3 |
| models.ParallelCausalLM | NM | models/parallel_causal_lm.py:90 | worker processes today (`_RemoteBlock` :52, `_rpc` :118; bindings/parallel_causal_native_door.mojo, parallel_causal_native_run.mojo) | as CausalLM per layer | 72.9; c_pending until Q5 (section 11) | LM3 |
| models.catalog | FN | models/_catalog.py:23 | `catalog_public_call` (bindings/model_catalog_native_door.mojo) | reads bindings/mojolearn/models/catalog.json (models/_catalog.py:20, :49) | function | LM3 |
| models.plan_for | FN | models/config.py:247 | `model_plan_for` with Python tables as context (models/config.py:253-260 `_NATIVE_CONTEXT`: FAMILIES, INTERFACE_DEFAULTS, layer tables) | bindings/causal_model_config_door.mojo, causal_model_config_run.mojo: the tables are PYTHON DATA today | function; output a 72.7 record | LM3 |
| models.verify_catalog_entry | FN | models/_catalog.py:28 | `catalog_public_call("verify", ...)` | import + run (as import_model) | function | LM3 |
| models.tokenizer.pattern_name | FN | models/tokenizer.py:33 | `_NATIVE` | tokenizer/ | function | LM3 |
| models.tokenizer.pretokenize | FN | models/tokenizer.py:44 | `_NATIVE` | tokenizer/ (R) | function | LM3 |
| models.FAMILIES | CONST | models/config.py:227 | - | Python data | manifest constant (names and notes; spec 5.5) | LM3 (data), R2 (manifest form) |
| models.PATTERNS | CONST | models/tokenizer.py:25 | - | - | manifest constant | LM3 |
| models.config.POSITION_CEILING | CONST | models/config.py:48 | - | - | manifest constant | LM3 |
| models.config.INTERFACE_DEFAULTS | CONST | models/config.py:52 | - | - | manifest constant | LM3 |
| models.config.FIXED_TODAY | CONST | models/config.py:64 | - | - | manifest constant | LM3 |
| models.safetensors.DTYPES | CONST | models/safetensors.py:20 | - | - | manifest constant | LM3 |
| models.safetensors.INDEX_NAME | CONST | models/safetensors.py:28 | - | - | manifest constant | LM3 |
| models.safetensors.SINGLE_NAME | CONST | models/safetensors.py:29 | - | - | manifest constant | LM3 |
| models.UnsupportedModel | AO | models/config.py:72 | exception class | - | refusal text | - |

Count: NN 82 (NM 54, CU 4, FN 22, AO 2) + LM 38 (NM 15, CU 6, FN 8, CONST 8, AO 1) = 120, the rows of spec 1.6.
Product data that is PYTHON today and must move into core before C serves it: the layer argument admission of
Sequential (bindings/sequential_description_pack.mojo), the Session per-op admission
(bindings/autograd_ops_frontend_pyapi_door.mojo, e.g. :1473-1514: code chosen by argument form, enum words, refusal
texts), the Hugging Face tables of models/config.py:48-70 and :227-260 (passed to the native planner as context, :253), ByteLanguageModelConfig's shape rules
(_byte_lm_config.py:84-140). Each is its lane's first item.

---------------------------------------------------------------------------------------------------------------------

## 3. HANDLE KINDS AND LIFETIMES

### 3.1 The kinds

| handle kind | what it is in C | minted by | freed by | checked by |
|---|---|---|---|---|
| member state (every NM above, the CU state records, the spec values) | the opaque int64 of core/member_state_table.mojo:11 `(generation << 32) \| (slot + 1)`; the entry's state word holds the object's core address (an `OpsSession` pointer, a description record, a decode-session lease), resolved ONCE at mint | `mojolearn_estimator_new_named` (a class or a named constructor), or a method / function whose output kind is "state" (section 6.2 D3) | `mojolearn_member_free` (a held state: 3.3) | `member_state_at` (no lock), refused in its words (member_state_table.mojo:92-94) |
| tensor | a session-relative int64 (autograd/ops_api.mojo:13-14) | a session method (tensor, ids, any op) | session `free` (memory reused at `reset`), `reset` (computed tensors), `close` / member free | the session's slot + generation check (ops_api.mojo:585 `_slot`) |
| session optimizer | a session-relative int (index of `opts`, ops_api.mojo:1351-1386, `_opt_index` :1469) | `optimizer`, `param_group_optimizer` | the session's close | `_opt_index` |
| captured program | a session-relative int >= 1 (ops_api.mojo:4787-4805) | `capture`, `load_program`, `load_training`, `load_control` | `program_free` (ops.py:4212) or the session's close | `_program_index` :4796 |
| scan cell, custom op, checkpoint segment | session-relative ints (ops_api.mojo:3597 `_scan_cell`, :4014 `_ckpt_seg`; nn_cbw) | `scan`, `custom_op`, `checkpoint` | the session's close | their own tables |
| result | a RESULT handle (spec 4.2, 2.6): data-sized outputs (state_dict, inspect, gradient_report, decode tokens, encode_batch ids, text) | any method / function with a "data" output | `mojolearn_result_free` | the result table (F0, spec 7.0) |

An adapter's Program, Tensor or Optimizer object is the pair (session handle, id); its destructor calls the session
method that frees the id (`free`, `program_free`) and must not outlive the session object (each adapter keeps the
session alive from the pair: R external pointer protection, Rust lifetime, C++ shared ownership, Julia / Go a field
reference). A freed session refuses every id in words (`ops: session ... is not open`, ops_api.mojo:5842-5845, and
the member state table's text before it).

### 3.2 Lifetimes of the session's contents (the Python rules, kept)

| content | lives until | file:line |
|---|---|---|
| an uploaded tensor (`tensor`, `ids`, `load_*`) | `free` (its memory reused at the next `reset`) or close | ops_api.mojo:15-18, :1035-1068 |
| a computed tensor | `reset` or close | ops_api.mojo:15-16, :1038 |
| a recorded graph | `reset` | ops.py:254-258 |
| optimizer state per (optimizer, parameter) | the session's close; allocated at the parameter's first step | ops_api.mojo:419-452, :1504 |
| a program's parameters | read in place at each run: they stay session tensors (ops.py:4212-4214) | ops_api.mojo:4692-4713 |

### 3.3 States that hold other states (a new rule of the state table)

Several NN / LM states keep another state alive in Python by holding the object: a decode session holds its block
(_mamba_impl.py:586 `__init__(self, block, state)`, _transformer_impl.py:801), a GenerationStream its model
(models/causal_lm.py:388), a TokenBatches its corpus, a Program its session, a state record its block. In a
garbage-collected adapter (R, Julia, Go, Python) finalizers run in any order, so refusing to free a held state would
fail at random. RULE (W1's file, section 13 SHARED NEED 4): `MemberStateEntry` gains `holders: Int` and
`free_pending: Bool`; a state that keeps another calls `member_state_hold(handle)` once at its construction and
`member_state_unhold(handle)` once at its own free; `mojolearn_member_free` of a held state marks it `free_pending`
(its handle is refused at once for every later call, in the words of a freed handle) and the core frees it when
`holders` reaches 0. Cost: one locked increment at construction and one at free (the table's existing lock,
member_state_table.mojo:100-129); nothing per call. The session's own ids need no count: they die with their session,
and a held session (a Program pair) is held by the adapter object, not by the core.

---------------------------------------------------------------------------------------------------------------------

## 4. HOW A PROGRAM OR A MODEL IS BUILT THROUGH C

### 4.1 Session operations are methods of the session member

Every public method of `ops.Session` (ops.py:244-3849) is a METHOD of the schema estimator `ops.Session`
(core/schema/nn_session.json), with its Python name, its Python parameters (names, defaults, refusal texts from the
door, file:line in the schema) and one output: the new tensor id (kind "tensor"), a float (the metrics,
`scalar`), an array written into the caller's dst (`numpy`, `grad`), several outputs (`split`, `vjp`, `hvp`), a RESULT
(`inspect`, `gradient_report`, `profile_report`, `state_dict`-like dicts), or nothing. Example (the door's own rule,
bindings/autograd_ops_frontend_pyapi_door.mojo:1473-1500):

```
"linear": {"query": 19, "inputs": [], "params": [
    {"name": "x", "type": "tensor"}, {"name": "weight", "type": "tensor"},
    {"name": "bias", "type": "tensor", "default": null},
    {"name": "activation", "type": "enum", "values": [null, "relu", "sigmoid", "tanh", "softmax"], "default": null,
     "text": "ValueError: activation must be None, 'relu', 'sigmoid', 'tanh' or 'softmax'",
     "source": "bindings/autograd_ops_frontend_pyapi_door.mojo:1499"}],
  "op": {"admit": "autograd/session_op_admit.mojo admit_linear_conv2d"},
  "outputs": [{"name": "result", "kind": "tensor"}]}
```

The `op.admit` hook (grammar C59, section 7.2) is ONE typed core function per operation group that turns the read
values into the session's operation request (code, handles, integers, floats: autograd/ops_api.mojo:270-275
OPS_PACK_*, the list form for longer integer lists :317) and calls `OpsSession.op` (:1757). It is the door's per-op
logic of today moved into core (autograd/session_op_admit.mojo, NN1): the choice of code by argument form (conv2d's
OPS_CONV2D vs OPS_CONV2D_ND, door :1478-1486; the pools' plain form 45 / 46 vs 142 / 143, :1510-1514), the enum
words, the refusal texts. The door's copy is deleted in the Python pass (AGENTS.md:229-232), never before.

`capture(inputs, outputs)` keeps the logged operations as a program (ops_api.mojo:4715-4785): the graph is built by
the same method calls, whatever the language. `load_program` (bytes or path, section 10) adds a program read from a
file. `custom_op(forward, backward)` binds two program ids; `scan(cell, ...)` and `checkpoint(segment, ...)` take a
program id; conditions of `run_if` / `while_loop` / `vjp_*` / `fit_if` are program ids. Nothing in this list is a
function of a language.

### 4.2 Sequential is built by its layer methods

Every layer method of Sequential (_x_sequence_model.py:311-2385: `linear`, `relu`, ..., `conv2d`, `lstm`,
`transformer_block`, `gcn_conv`, ...; 107 public methods in that range by rg `^    def [a-z]`) is a METHOD of the schema estimator `Sequential`
(core/schema/nn_sequential.json) with its Python parameters and output SELF. `add(kind, *args, **kwargs)`
(:247-309) is one more method: `kind` TEXT (a layer name) or ESTIMATOR (a layer spec handle of 64.17-64.21),
`args` a NUMBERS list, `kwargs` a DICT; the core dispatches to the named layer's reading (one table lookup per add:
once per model build). Containers take Sequential handles as ESTIMATOR values with `"fitted": "clone"` (spec 3.3):
`residual_block(body, shortcut)` :726, `parallel(*branches)` :752 (an ESTIMATOR_LIST), `gated(gate, up)` :1876,
`transformer_encoder(encoder_layer, num_layers)` :2072, `transformer_decoder(..., memory, ...)` :2096.

The description is built in core by a typed builder (new autograd/sequential_describe.mojo, NN2a): the per-layer
admission, argument normalisation, container expansion and record emission that bindings/sequential_description_
pack.mojo does today over Python objects (`sequential_add` :363 .. `_nn_attention_container` :1812), emitting the
SPEC2 words (autograd/model.mojo:232-236: header [2, ndim, d0..d7, n], 8 words a layer, one float a layer) that
`parse_model_v2` (:476) validates. The member keeps the words in its state; `compile` (:2393, 60 named parameters)
packs the option words once (the work of `sequential_compile`, pack :1424, and bindings/nn_optim_compile_pack.mojo,
nn_pgseq_compile_pack.mojo, moved the same way). UNet (_x_sequence_unet.py:13) and LanguageModel
(_x_sequence_language_model.py:17) are named constructors whose finish (C18) runs the same builder calls the Python
functions make.

### 4.3 Layer objects, schedules, parameter groups: spec values

A value that is an object with no fit in Python is a SPEC value (spec 5.1 "SPEC values"; role "spec", made by
`mojolearn_estimator_new_named`, passed as an ESTIMATOR value, its record CLONED by the receiver at construction or at
the call: spec 3.3 rule 1):

| spec | receivers |
|---|---|
| Conv3d, ConvTranspose2d, ConvTranspose3d, Upsample, AFNO2D (64.17-64.21) | `Sequential.add` |
| the six schedules (67.0-67.5) | `lr_schedule` of SGD / Adam / AdamW (_training_impl.py:455-457), of the six sequence estimators (core/schema/sequence.json lr_schedule, spec 2.4), `Sequential.compile` where it takes one |
| `nn.ParamGroup` (66.10, new: the dict of a parameter group) | `param_groups` of `Sequential.compile` (:2690-2709: `layers`, `params` names, options), `Session.param_group_optimizer` (ops.py:2075: tensor ids, options), `params` of the torch-style optimizers when given as dicts (_training_impl.py:242-251: the group's options; its arrays travel in the call's array block, the group's `count` says how many) |
| ByteLanguageModelConfig (71.2) | the byte-LM trainer, LanguageModelInference `shape`, LanguageModel |
| models.HFConfig, models.ModelPlan (72.6, 72.7) | `plan_for`, CausalLM construction |

A spec value is also an ordinary schedule object: `lr_at(t)`, `lr_values(n)`, `bits_at(t)` (_training_impl.py:868-
876) are its X-less methods.

---------------------------------------------------------------------------------------------------------------------

## 5. TRAINING WITHOUT A CALLBACK: EVERYTHING IS DATA

| what Python offers | the data that carries it | C form |
|---|---|---|
| an eager loop: forward ops, `backward`, `step(opt, params)`, `reset` (ops.py:179-192) | method calls; the loop is the caller's (as in Python) | session methods; per-step cost row C1-C3 (section 12) |
| a whole training in one call: `Program.fit(*arrays, targets, optimizer, loss, epochs, batch_size, shuffle, seed, huber_delta, tol, n_iter_no_change, source, steps, schedule, validation, validation_targets, validation_program, check_val_every_n_epoch)` (ops.py:4005-4093) | named values + the array block; `schedule` a tuple `(parameter, start, end, warmup, unit)` (:4057-4062): NUMBERS with `unit` an enum; `source` a 62.1 handle; `validation_program` a program id | session method `program_fit`; one C call for the whole loop |
| branch training: `fit_if(condition, otherwise, ...)` (:4095) | program ids | session method |
| Sequential: `compile` (losses with reductions, pos_weight, ignore_index, the 12 optimizers, the 14 schedules, param groups, clipping, accumulation: :2393-2736), `fit` (:2747, with validation_data, restore_best_weights, lengths, target_lengths, source, steps, graph), `train_step` / `train_steps` / `loss_and_grads` / `apply_gradients` (:2861-3020) | named values (the schedule's parameters are compile keywords, never a function: `scale_fn` other than None is refused, :2653-2655) and the array block (X, y, lengths, target_lengths, validation arrays, graph edge index and weights) | 63.0 methods; `fit` and `train_step` one C call each |
| losses with weights | session losses take a `weight` tensor (ops.py:1252-1313 `mse`, `bce_with_logits`, `cross_entropy`, ...: `weight=None`); `pos_weight` / `ignore_index` compile keywords; the weighted per-step loss (OPS_WEIGHTED_LOSS, ops_api.mojo:153) | tensor ids / named values |
| streaming fits | `ops.BatchSource(path, batch_size, inputs, target, shuffle, seed, bucket_batches)` (ops.py:4279): sealed shard directory read by the core, prefetched (ops.py:4239) | 62.1 state; `source=` an ESTIMATOR value of `Program.fit`, `Sequential.fit`, the recurrent estimators' `fit(source=)` (family 20; ops.py:4275-4276) |
| checkpoints | `Program.save_training` (ops.py:4138-4191: graph, parameters, optimizer, groups, schedule, states, source position), `Session.load_training` (:1731), `save_state` / `load_state` (:1775, :1820), `Sequential.save_checkpoint` / `from_checkpoint` (:3251, :3318), byte-LM checkpoints (_byte_lm_impl.py:714-818): all in the MLCKPT01 container (training/CHECKPOINT_FORMAT.md:98; sections training/checkpoint.mojo:166-184) | bytes or path (section 10) |
| torch-style optimizers over the caller's arrays: `step(grads, max_norm)` updating `params` in place (_training_impl.py:393-410), `step_accumulated` (:412), resident parameters (:313-351) | the array block: params INOUT, grads (and the clip scales grads in place: INOUT) | 66.k methods; the core keeps no pointer after the call (capi/mojolearn_core.h:28-32): the params are written back into the caller's buffers inside the call, as Python does |
| schedules of the torch-style optimizers | a schedule spec (4.3) | ESTIMATOR value |
| user-defined backward rules, recurrences, activation checkpointing, loop conditions | captured programs (4.1) | program ids |
| a Python callable anywhere | refused before use in the class's words (spec 5.3, Q2; e.g. `scale_fn`, cross_vendor `on_step`) | the same refusal text from the schema |

No step of any form calls back into the caller's language: every loop the product runs for the caller (epochs,
batches, schedule steps, early stopping, validation, decode steps) runs inside one core call.

---------------------------------------------------------------------------------------------------------------------

## 6. THE C ENTRY POINTS

### 6.1 What the NN / LM surface uses as it is (ABI 8, capi/mojolearn_core.h; ABI 9 as spec 2.6 / 3.3 / 4.2 / 6 define it)

| call | use here |
|---|---|
| `mojolearn_estimator_new_named(name, n, keys, kinds, numbers, integers, texts, tuples, *family, *state)` (:549-552; + `handles` in ABI 9, spec 3.3) | every class and named constructor: `ops.Session`, `Sequential`, `UNet`, `Conv2d`, `SGD`, `StepLR`, `BpeTokenizer.from_ranks_file`, `models.CausalLM.load`, ... |
| `mojolearn_member_free(family, state)` (:394) | every state (with the deferred rule of 3.3) |
| `mojolearn_estimator_method` (:566), `_attribute_info` (:575), `_attribute` (:586) | discovery of methods and attributes by name; attributes such as `loss_curve_`, `params_`, `n_iter_`, `classes_`, `input_shapes` |
| `mojolearn_member_digest` (:413) | `digest_` / `training_digest_` of Sequential (_x_sequence_model.py:235-236), the CNN layers (_cnn_layers.py:24-25), the byte-LM trainer (_byte_lm_impl.py:345, :369), LanguageModelInference (_byte_lm_host.py:164), CausalLM (models/causal_lm.py:208) |
| `mojolearn_estimator_set_params` / `_get_param` (ABI 9, spec 3.3) | `set_params` / `get_params` of the optimizers (_training_impl.py:353-359), blocks (_mamba_impl.py:224) |
| `mojolearn_function_find` / `_call` / `_outputs` (ABI 9, spec 4.2) | the 30 functions of 2.1-2.7 |
| `mojolearn_result_get` / `_count` / `_free` (ABI 9) | data-sized outputs |
| `mojolearn_model_save` / `_load` / `_format` (ABI 9, spec 6) | the MLCKPT01 states (section 10) |
| `mojolearn_core_column` (:378) | `numeric_mode_used`, `vendor_used` |

### 6.2 The four deltas this design needs on ABI 9 (SHARED NEED 1 for W1: one bump with the rest of ABI 9)

D1 POSITIONAL VALUES. `keywords == NULL` with `n_keywords > 0` means the values are the method's parameters in the
schema's order (the Python signature's order), the first `n_keywords` of them; the rest take their defaults. No
string is compared. A hot call (an eager op, a step) then costs no name lookup. Applies to `mojolearn_member_call_named`
and `mojolearn_function_call` (and `new_named` is unchanged: once per construction).

D2 THE ARRAY BLOCK (borrowed arrays of rank 0-8 on a method, as on a function). Added to `mojolearn_member_call_named`
(and accepted with op FIT there, so `Sequential.fit`, `Program.fit`, `step(grads)` take several arrays):

```
int64_t n_arrays,                     /* 0: none */
const char *const *array_keys,        /* NULL: positional in the method's "arrays" order (no string compared);
                                         else each array's name: a method's declared name, or any name for a method
                                         whose arrays are "named": true (load_state_dict, a block's weights) */
const void *const *arrays,            /* borrowed for the call; NULL for an absent optional array */
const int64_t *ranks,                 /* 0 .. 8 */
const int64_t *const *shapes,         /* shapes[i]: ranks[i] extents, row-major */
const int64_t *array_dtypes           /* MOJOLEARN_DTYPE_* | MOJOLEARN_LAYOUT_COLUMN_MAJOR | MOJOLEARN_ARRAY_INOUT */
```

`MOJOLEARN_ARRAY_INOUT 512` (a new flag bit beside MOJOLEARN_LAYOUT_COLUMN_MAJOR 256, capi/mojolearn_core.h:199): the
core may write the array in place during the call (the torch-style `step`'s params, a clipped gradient: exactly the
arrays Python updates in place, _training_impl.py:393-410). The cast rule of the header (:51-56) holds per array:
float32 row-major read as it is, others cast once by the core (`admitted_cast_f32`); an INOUT array must be float32
row-major (refused in words otherwise: the core would have to write back through a cast). Output arrays keep the dst
form of spec 2.6 with `dst_ranks` / `dst_shapes` in place of `dst_rows` / `dst_cols` (rank-N outputs: a session's
`numpy`, a block's forward).

D3 STATE OUTPUTS. An output of kind "state" (a method or function that makes a new object: `decode_session`,
`allocate_state`, `TrainedBpeVocabulary.tokenizer`, `BpeVocabularyTrainer.train`, `TokenizedCorpus.batches`,
`CausalLM.stream`, `lm_corpus.prepare`, `import_model`, `onnx.read`, `Sequential.from_checkpoint` as a classmethod)
writes two int64 words into its dst: the new state's family and its handle. The new state is minted by the same
library (its route resolved once there), and holds what it needs (3.3).

D4 THE TENSORS VALUE KIND. `MOJOLEARN_VALUE_TENSORS 10`: `integers[i]` the count n, `handles[i]` n session-relative
ids (int64; doubles would round ids above 2^53 and are refused). For `step(optimizer, params)` (ops.py:1959),
`capture(inputs, outputs)` (:1481), `vjp` / `hvp` / `jvp` input lists (:1382-1480), `concat(xs)` (:499),
`gradient_report(handles)` (:264), `ParamGroup.params`. A single tensor is an INT value (exact int64 in `integers`).

DTYPES (SHARED NEED 2): `MOJOLEARN_DTYPE_F16 6` and `MOJOLEARN_DTYPE_BF16 7` (5 is TEXT, spec 2.6): `Session.tensor`
accepts float16 (ops.py:289-291), `Sequential.predict(dtype="float16")` returns it (model.mojo:310-313
OUT_AUTOCAST_F16), safetensors hold f16 / bf16 (models/safetensors.py:53 `widen_f16`, `read(name, bf16="widen")`
:108). The core widens exactly where Python does.

### 6.3 The exact signature the NN lanes write against (spec 2.6's call with D1-D4; W1 owns the final text)

```
int64_t mojolearn_member_call_named(int64_t family, int64_t state, int64_t op,
        const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
        const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype,
        const void *weights, int64_t weights_len, int64_t weights_dtype,
        int64_t n_keywords, const char *const *keywords, const int64_t *kinds, const double *numbers,
        const int64_t *integers, const char *const *texts, const double *const *tuples,
        const int64_t *const *handles,
        int64_t n_arrays, const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
        const int64_t *const *shapes, const int64_t *array_dtypes,
        int64_t n_dst, void *const *dsts, const int64_t *dst_ranks, const int64_t *const *dst_shapes,
        const int64_t *dst_dtypes,
        int64_t flags, double *value, int64_t *result);
/* op: the method's MOJOLEARN_OP_* (FIT allowed here); flags bits 0-15: its query + 1 (mojolearn_estimator_method
   *query), as ABI 8's member_call; result: a RESULT handle when the method has a data output, else 0. Every NN / LM
   method is reached by this one call; the session's 214 public methods (ops.py:244-3849, rg `^    def [a-z]`) differ only by query (16-bit field). */
```

The generators (R2's templates, extended by NN1 in wave 2, section 14) emit, per method, a function of the language
with the Python signature that calls this with positional values (D1) and a positional array block: the adapter
holds no default, no check and no word layout (AGENTS.md:222-225); the core fills defaults, checks in the Python
order and packs.

---------------------------------------------------------------------------------------------------------------------

## 7. THE SCHEMA AND THE MANIFEST

### 7.1 Files (one owner each, section 14)

| file | estimators / functions | owner |
|---|---|---|
| core/schema/nn_session.json | ops.Session (methods = the operations and the Program methods), ops.BatchSource, ImportedProgram, GraphIR | NN1 |
| core/schema/functions/nn_ops.json | ops.gradcheck | NN1 |
| core/schema/nn_sequential.json | Sequential (+ constructors UNet, LanguageModel, Sequential.from_checkpoint, Sequential.load) | NN2a |
| core/schema/nn_layers.json | the 17 modules 64.0-64.16 and the 5 layer specs 64.17-64.21 | NN2a |
| core/schema/nn_scvi.json | SCVI | NN2a |
| core/schema/nn_optim.json | the 10 optimizers, nn.ParamGroup | NN2b |
| core/schema/nn_schedule.json | the 6 schedules | NN2b |
| core/schema/nn_generator.json | training.Generator | NN2b |
| core/schema/functions/nn_training.json | the 17 training functions of 2.3 (top-level ones carry `module: ""`, spec 4.3 rule) | NN2b |
| core/schema/functions/nn_importers.json | import_model, importers.supported_ops, importers.onnx.read | NN2b |
| core/schema/nn_blocks.json | 65.0-65.11 | NN3 |
| core/schema/lm_tokenizer.json, core/schema/functions/lm_corpus.json | 70.0-70.4; prepare, require_vocabulary, tokenizer_for | LM1 |
| core/schema/lm_byte.json | 71.0-71.2 (+ aliases LanguageModelTrainer, LanguageModelConfig) | LM2 |
| core/schema/lm_causal.json, core/schema/functions/lm_models.json | 72.0-72.9; catalog, plan_for, verify_catalog_entry, tokenizer.pattern_name, tokenizer.pretokenize | LM3 |

The 8 LM constants and `models.FAMILIES` become manifest constants (spec 5.5, R2's form) generated from core tables
(LM3 moves models/config.py:48-70 and :227 into transformer/hf_config_tables.mojo; the manifest reads them through the
schema's `constants` list of lm_causal.json).

### 7.2 Grammar additions (C52-C59; numbered after spec 3.3's C46-C51)

| # | key | value | meaning |
|---|---|---|---|
| C52 | `"type": "tensor"` | `list` (bool) | a session-relative id (INT), or ids (TENSORS, D4); checked by the session at the call |
| C53 | `"fitted": "borrow"` / `"keep"` on an `estimator` param (spec 3.3 has "clone" / "prefit") | - | borrow: read during the call only (`generate_text(tokenizer=)`, `require_vocabulary(model, tokenizer)`); keep: the receiver holds the state (3.3: decode session, stream, batches) |
| C54 | `"arrays"` on a method | list of {"name", "role", "dtypes", "rank" (int or [min, max]), "shape" (rule), "optional", "inout", "same_count_as"} and `"named": true` | the method's array block (D2); "same_count_as" for grads matching params |
| C55 | output `"kind"`: `"tensor"`, `"state"` (with `"family"`, `"kind"`), `"data"` (a RESULT field), `"self"` | - | D3 and the session's outputs |
| C56 | `"constructs": "<estimator>"` on an estimator | - | a named constructor (UNet, LanguageModel, from_checkpoint, from_pretrained, from_ranks_file, load) whose finish (C18) makes a state of that estimator |
| C57 | `"role": "spec"` with `"receivers"` | - | a spec value (4.3); new_named makes it; it has no fit |
| C58 | `"path"` on a TEXT param | `"read"` / `"write"` / `"dir"` | a path the core opens (section 10); the reader refuses an empty text in the Python words |
| C59 | `"op": {"admit": "<file>.mojo <function>"}` on a method | - | the typed core function that turns the read values into the entry's request and runs it (a C16 hook at the method level) |

The reader side (core/member_schema*.mojo) and the generator side (tools/ops/gen_member_schema.py, adapter templates)
of C52-C59 are NN1's in wave 2 (section 14), so the six NN / LM lanes write schema files against one reader.

### 7.3 The manifest

capi/mojolearn_api.json gains, per NN / LM estimator, exactly what it holds for a member estimator today plus the C54
arrays and C55 outputs per method; the session's methods are ordinary methods. No per-family C header: the generated
capi/mojolearn_estimators.h documents them as it documents members.

---------------------------------------------------------------------------------------------------------------------

## 8. FAMILY NUMBERS (62 onwards; spec 7.0)

| number | name (`MOJOLEARN_FAMILY_*`) | kinds | member entry (new file) | lane |
|---|---|---|---|---|
| 62 | NN_SESSION | 0 ops.Session, 1 ops.BatchSource, 2 ImportedProgram, 3 GraphIR | autograd/session_member.mojo | NN1 |
| 63 | NN_SEQUENTIAL | 0 Sequential (constructors UNet, LanguageModel, from_checkpoint, load) | sequence/sequential_member.mojo | NN2a |
| 64 | NN_LAYER | 0 Conv2d, 1 Conv1d, 2 MaxPool2d, 3 AvgPool2d, 4 MaxPool1d, 5 AvgPool1d, 6 BatchNorm2d, 7 BatchNorm1d, 8 Dropout2d, 9 AdaptiveAvgPool2d, 10 AdaptiveMaxPool2d, 11 BasicBlock, 12 GCNConv, 13 SAGEConv, 14 LayerNorm, 15 MoEBlock, 16 Embedding; specs 17 Conv3d, 18 ConvTranspose2d, 19 ConvTranspose3d, 20 Upsample, 21 AFNO2D | sequence/nn_layer_member.mojo | NN2a |
| 65 | NN_BLOCK | 0 Mamba1Block, 1 Mamba2Block, 2 Mamba3Block, 3 TransformerBlock, 4-6 Mamba1/2/3DecodeSession, 7 TransformerDecodeSession, 8-10 Mamba1/2/3State, 11 TransformerState | mamba/nn_block_member.mojo | NN3 |
| 66 | NN_OPTIM | 0 SGD, 1 Adam, 2 AdamW, 3 RMSprop, 4 Adagrad, 5 Lion, 6 Adafactor, 7 LAMB, 8 Adamax, 9 NAdam; spec 10 nn.ParamGroup | training/optim_member.mojo | NN2b |
| 67 | NN_SCHEDULE | 0 StepLR, 1 ExponentialLR, 2 OneCycleLR, 3 ConstantLR, 4 WarmupLinearLR, 5 WarmupCosineLR | training/schedule_member.mojo | NN2b |
| 68 | NN_GENERATOR | 0 training.Generator | training/generator_member.mojo | NN2b |
| 69 | NN_SCVI | 0 SCVI | autograd/scvi_member.mojo | NN2a |
| 70 | LM_TOKENIZER | 0 BpeTokenizer, 1 BpeVocabularyTrainer, 2 TrainedBpeVocabulary, 3 lm_corpus.TokenizedCorpus, 4 lm_corpus.TokenBatches | tokenizer/tokenizer_member.mojo | LM1 |
| 71 | LM_BYTE | 0 SmallByteLanguageModelTrainer (alias LanguageModelTrainer), 1 LanguageModelInference, spec 2 ByteLanguageModelConfig (alias LanguageModelConfig) | training/byte_lm_member.mojo | LM2 |
| 72 | LM_CAUSAL | 0 CausalLM, 1 CausalLMState, 2 GenerationStream, 3 Checkpoint, 4 SafetensorsFile, 5 models.Tokenizer, 6 HFConfig, 7 ModelPlan, 8 TensorInfo, 9 ParallelCausalLM | transformer/causal_member.mojo | LM3 |

`MOJOLEARN_FAMILY_COUNT` 73. The wave-2 lanes P1b (ParallelForestPredictor, DistributedIVFIndex, ParallelQueries,
ReferenceShardedNeighbors: core/parallel_member.mojo) and P1c (Coordinator, Worker, ParallelByteLanguageModelTrainer)
had no numbers in spec 7.0 either: they take 73 onwards, assigned by W2 (spec 7.2 W2 row) and stated in their briefs.
Numbers are never reused (capi/mojolearn_core.h:257).

---------------------------------------------------------------------------------------------------------------------

## 9. DEVICES AND MODES

| rule | source |
|---|---|
| One library per column and mode; a state belongs to the library that made it; another column's `device` is refused naming the library that serves it, never a CPU substitute | capi/mojolearn_core.h:65-79; AGENTS.md:203-210 |
| Python's `Session(device="cpu")` beside a GPU set (ops.py:4414-4428) and `Sequential.to(device)` (_x_sequence_model.py:3228) move across columns inside one Python process; in C the adapter loads the CPU library beside the GPU one and makes the state there; `to(device)` of another column is refused in those words, `to` of the library's own column is a no-op | the header rule above |
| Columns per family, from the images that exist today (bindings/build_*.sh pairs): session, Sequential, SCVI, CNN layers, LayerNorm / MoE (`_mojolearn_x_sequence` + `_host`), training primitives and torch optimizers (`_mojolearn_training` + `_host`), embedding (+ `_host`), blocks and decode sessions (`_mojolearn_mamba`, `_mojolearn_transformer` + `_host`), byte LM (+ `_host`), causal LM (`_mojolearn_x_causal` + `_host`), tokenizer (host bodies; GPU corpus `_mojolearn_x_tokenizer`): CPU and GPU. LanguageModelInference: CPU only (_byte_lm_host.py:82-86: "on the CPU, with no GPU"). Per class the devices each Python `device=` accepts today are NOT established here: each lane writes its schema `devices` (C35) from its door's route (file:line in the schema) | bindings/ file list |
| `numeric_mode` follows the library rule: None or the library's own runs; `fast` on an identical library is answered by the identical kernels; `identical` on a fast library is refused | capi/mojolearn_core.h:75-78 |
| Per-tier state is separate already: every NN process slot is named per tier (`MojolearnAutogradOpsSessionsIdenticalV1` / `FastV1` ops_api.mojo:5800; the causal registries transformer/causal_session_entry.mojo:38-43; mamba/causal_session_entry.mojo:17) | the files |
| GPU path: no host step inside a GPU fit / step / predict; the only host loops are driver loops over model structure (`# driver-loop:` tags, e.g. ops_api.mojo:4702-4776) | AGENTS.md:203-210 |
| The CausalLM numeric profile (`numeric_profile=` of CausalLM.load, models/causal_lm.py:150) is a constructor value; the process default (`set_numeric_profile`) waits for spec Q8 | spec 8 Q8 |

Bits: the C path runs the same core bodies as the Python doors (the admission moves, the kernels do not), so a C fit
and a Python fit of the same object on the same column give the same bits; nothing here changes a kernel. A lane that
changes a body says "bits change" and changes every column together (spec 7.0).

---------------------------------------------------------------------------------------------------------------------

## 10. SAVE AND LOAD

| file | what writes / reads it today | C form |
|---|---|---|
| MLCKPT01 container (training/CHECKPOINT_FORMAT.md:98 magic; sections training/checkpoint.mojo:166-184: 0 TRAIN, 1 SEQUENTIAL, 2 SESSION, 3 PROGRAM, 4 DISTRIBUTED_PROGRAM, 5 PARTITIONED_PROGRAM, 6 CONTROL_PROGRAM, 7 PROGRAM_TRAINING) | core, to a PATH: autograd/model_checkpoint.mojo:359 `model_save_checkpoint`, :561 `model_load_checkpoint`, :791 `ops_save_program`, :810 `ops_load_program` | (a) state-shaped sections (1 SEQUENTIAL, the byte-LM trainer's): `mojolearn_model_save` / `_load` / `_format` (spec 6: bytes); (b) session-scoped sections (2, 3, 6, 7): session methods `save_state` / `load_state` / `save` / `load_program` / `save_training` / `load_training` / `save_control` / `load_control` with BOTH a `data` form (bytes: U8 array in, RESULT out) and the Python `path` form (C58) |
| `<path>.verify.json` beside a saved program (ops.py:4193-4210) | core (autograd/program_save.mojo:72 `program_save_verified`) | the path form only (it is a second file) |
| byte-LM JSON and binary checkpoints (_byte_lm_impl.py:714-818) | bindings/byte_lm_json_checkpoint_pyapi_door.mojo (the JSON form is built in the door: which parts are core is not established) | 71.0 methods (path and data forms) |
| "mojolearn-embedding-1" (embedding.py:20) | the embedding door | `mojolearn_model_save` / `_load` (a core format to add, as spec 6's Python-only tags) |
| safetensors, HF directories, tokenizer files (ranks, encoder.json / vocab.bpe, tokenizer.json), BatchSource shard directories, token corpora | core readers (mmap / streaming) | PATHS (C58): the core streams and maps them; a bytes form would make every adapter read gigabytes into memory first (Care) |

The path forms are one implementation with the bytes forms: the core's writer fills a buffer and, for a path, writes
it beside the path and moves it over (the atomic rule of ops.py:4167-4170). A file written by Python loads in C and
the reverse, because both are the core's writer (spec 6). QN2 asks Andrew to confirm keeping the path parameters.

---------------------------------------------------------------------------------------------------------------------

## 11. WHAT IS c_pending AT FIRST, AND WHY

Every item below is in the schema and refused BY NAME in the C path's words (spec 7.0, C27), never silently ignored.

| item | why | until |
|---|---|---|
| models.ParallelCausalLM (72.9) | layers over several devices in worker processes driven from Python (models/parallel_causal_lm.py:52-118, bindings/parallel_causal_native_run.mojo) | Q5's answer (mixed-device coordination in core) and P1c |
| Program.partition / distribute (ops.py:4110-4131), Session.load_partitioned / load_distributed (:1719-1726) | native workers exist (ops_partitioned_* / ops_distributed_*, ops.py:4353-4375; autograd/partition_runtime.mojo, autograd_distributed_run.mojo), but whether bindings/mojolearn/_distributed_program.py and _partitioned_program.py hold driver logic is NOT established by reading | NN1's first item: served if the driver is core, else c_pending with Q5 |
| GPT2Tokenizer | deprecated Python name (spec Q15) | never outside Python (recommended) |
| models.CausalLM generation entry points whose driver is in bindings/causal_lm_public_door.mojo (if any) | the split between the 4,906-line door and core is not established | LM3 moves the driver into core first; a method still in the door is c_pending with that reason |
| `set_numeric_profile` default for CausalLM | spec Q8 | Q8 |
| Session `profile_reset` / `profile_report` (ops.py:276-283: the MOJOLEARN_AG_PROFILE environment variable) | a process-wide launch profile switched by the environment; served as text, but its switch is an environment variable the C caller sets | served (no reason to pend); listed so the lane does not invent a parameter |
| float16 inputs / outputs | SHARED NEED 2 (the dtype words) | W1 |
| methods needing D1-D4 | SHARED NEED 1 | W1 |

Nothing else is pending by design: every other method, attribute and parameter of section 2 is served by its lane.

---------------------------------------------------------------------------------------------------------------------

## 12. PER-CALL COST (Care): A STEP THROUGH C PAYS WHAT A PYTHON STEP PAYS, OR LESS

What Python pays is read from the doors and the core named. "No name lookup, no lock, no allocation per step" is the
requirement of the brief; where the CORE itself allocates per call (both adapters pay it), the row says so and names
the optional fix.

| # | call (loop it sits in) | Python today | C (this design) | C pays | requirement on the lane |
|---|---|---|---|---|---|
| C1 | eager session op, e.g. `matmul` (per op of the caller's loop) | the op NAME looked up per call in the native table (autograd/autograd_ops_frontend_run.mojo:9-12); argument conversion from Python objects (door :1473-1514); `ops_session` takes the store LOCK and scans the open sessions (ops_api.mojo:5848-5861); `op_packed` / the door build three Lists (3 heap allocations, ops_api.mojo:4679-4688); the op's kernel | `member_state_at` (no lock, member_state_table.mojo:132-148); the `OpsSession` pointer from the entry's state word (resolved at construction: no session-table lookup); method by query index (no string); positional values (D1) read by the admit hook into the member's three SCRATCH lists (cleared, capacity kept: no allocation after the first call); `OpsSession.op`; the kernel | less: no name lookup, no lock, no allocation | NN1: the member keeps the pointer and three scratch lists per session state; `OpsSession.op` is called with them (an `op` overload over borrowed lists or spans so they are not copied: ops_api.mojo:1757) |
| C2 | `backward(loss)` (per step) | door + lock + scan; `OpsSession.backward` :1113 | state_at + pointer; the same body | less | NN1 |
| C3 | `step(optimizer, params)` (per step) | door + lock + scan; the core's `step` builds two Lists and a Dict per call (ops_api.mojo:1577-1579) | state_at + pointer; ids from D4 (no conversion); the same `step` | less by the door; the core's two Lists + Dict are paid by both (unchanged) | optional, NN1: per-session scratch for `slots` / `grads` / `seen` (then neither adapter allocates); say so if not done |
| C4 | `Program.run(*arrays)` (per inference call) | door: buffer-protocol reads, `ProgramInput` per array (autograd/program_io.mojo:11-24), numpy outputs allocated | array block borrowed (D2), `CastIn` per array, no copy for float32 row-major; outputs into the caller's dsts sized from `output_shapes` | equal or less (no output allocation by the library) | NN1 |
| C5 | `Program.fit(...)` (once per training) | one call | one call | equal | - |
| C6 | `Sequential.train_step(X, y)` (per step) | the door builds the request words per call (`model_descriptor_words` allocates a List, model_descriptor.mojo:74-89) and `NativeModelRequest` parses them into Lists (:135-262) | the member keeps the description and option words in its state (built once at `compile`); per call it rewrites only the address words of a request kept in the state; `model_step_native` (:316) | less if the request is kept (no List per step); equal if NN2a rebuilds it per call | NN2a: keep one `NativeModelRequest` per state and refresh its addresses per call; if a field cannot be reused, the row in its RESULT says so and the cost stays equal to Python's |
| C7 | `Sequential.fit` / `predict` (once per call) | one door call | one C call | equal | - |
| C8 | torch-style `opt.step(grads, max_norm)` (per step) | door: per parameter a buffer-protocol read of param and grad, the refusal checks (training/optimizer_input_plan.mojo), the step entry | array block of 2n borrowed arrays (positional, params INOUT), the same core checks, the same entry | equal or less | NN2b: the registry (offsets, counts) is built once at construction, as the Python door keeps it |
| C9 | byte-LM `train_step(ids)` (per step) | one door call | one C call, ids borrowed | equal or less | LM2 |
| C10 | decode `session.step(x)` (per token; a loop of tiny calls is not a supported board form, AGENTS.md:393-396, `decode(x)` is the one-call form) | door per token | state_at + the session lease from the entry; the same body | less | NN3: the lease resolved at construction, not per call |
| C11 | `CausalLM.generate`, `GenerationStream.read(max_tokens)` (per call) | one door call | one C call | equal | LM3 |
| C12 | `BpeTokenizer.encode(text)` / `encode_batch(documents)` (per call) | one door call, the text read from the Python str | TEXT value / a U8 array + int64 offsets (D2), borrowed | equal or less | LM1 |
| C13 | construction, description building, compile, schema reading, route resolution | once per object | once per object | amortized (AGENTS.md:26-35) | - |

No cost moves into a loop the old code did not have. The schema reader's pass over a call's values is the door's
UNPACK moved into core, once per call (spec 4.2's rule); its positional form (D1) compares no string.

---------------------------------------------------------------------------------------------------------------------

## 13. STATE IN A SECOND BINARY (the C library beside a Python image in one process)

| state | name | why two copies are safe, or the doubt |
|---|---|---|
| the ops session store | `MojolearnAutogradOpsSessions{Identical,Fast}V1` (ops_api.mojo:5800-5801) | shared by name with the Python image's store (core/shared_slot.mojo); entries carry an executor KIND (ops_api.mojo:5832-5839), and a C session is reached through its state-table entry, never by a Python session id (the C ABI has no way to name one). DOUBT: a session allocated by one binary and closed by the other is freed with the other binary's allocator (ops_api.mojo:5880-5888); this happens only if an id crosses, which the C ABI prevents; NN1 states it in its RESULT |
| the causal, mamba, byte-LM, embedding, training registries and entry tables | e.g. `MojolearnCausalLMSessions*`, `MojolearnByteLmSessions*{CPU,CUDA,HIP,Metal}V1`, `MojolearnMambaProgramCache*`, `MojolearnNeural*Context*` (78 SharedSlot / StateRegistry uses in autograd, sequence, training, mamba, transformer, tokenizer, x_cnn by rg) | same rule as every core slot: same source, same layout, named per tier (and per vendor where the name says so); each lane lists the slots its member touches and why sharing is safe (AGENTS.md:39) |
| the member state table | `MojolearnMemberStateTableV2` (member_state_table.mojo:88) | C-only (member_state_table.mojo:29-32) |

---------------------------------------------------------------------------------------------------------------------

## 14. THE LANES (wave 2; spec 7.2 rows NN1, NN2, NN3, LM1, LM2, LM3, with NN2 split: QN4)

Every lane follows spec 7.0 (new files and its own; no generated file; no bindings/ edit; RESULT with Care rows; a
member lane's C cases in capi/tests/smoke_<lane>.h, a function lane's in capi/tests/function_conformance_<lane>.json;
expectations from oracle fixtures or the Python source, never invented). "Owns" lists every file; one owner per file
in wave 2. W1 / W2 own capi/*, core/member_route_resolve.mojo, core/member_families.mojo, core/member_state_table.mojo,
core/function_route.mojo (spec 7.0); each lane lists its wiring lines for W2.

| lane | scope | owns | depends on | deciding test | size |
|---|---|---|---|---|---|
| NN1 PROGRAM | 62.0-62.3: every Session method (the ops, the Program methods, optimizers of the session, save / load forms of section 10), BatchSource, ImportedProgram and GraphIR as states; ops.gradcheck; the per-op admission moved from bindings/autograd_ops_frontend_pyapi_door.mojo into core; the C1-C4 requirements; the reader and generator of C52-C59 (so NN2a-LM3 write schema files against one reader); first item: whether _distributed_program.py / _partitioned_program.py hold driver logic (section 11) | new autograd/session_member.mojo, autograd/session_op_admit.mojo; autograd/ops_api.mojo (the scratch `op` overload; C3 optional); core/schema/nn_session.json, core/schema/functions/nn_ops.json; core/member_route_rows_nn1.mojo, core/function_rows_nn1.mojo; capi/tests/smoke_p3nn1.h, capi/tests/function_conformance_nn1.json; IN WAVE 2 ALSO core/member_schema.mojo, member_schema_types.mojo, member_schema_run.mojo, member_schema_state.mojo, core/member_host_door.mojo (the array block lending), tools/ops/gen_member_schema.py, tools/ops/adapter_templates/*.py (C52-C59 only) | W1 (ABI 9 with D1-D4), F0 (results, function route), this document | smoke_p3nn1: the network of checks/oracle_fixtures/blocks/Sequential.oracle (linear, relu, linear, mse; planted parameters; SGD and Adam steps) built from session ops, its predictions and one step compared with the fixture's stored values at the fixture's tolerance; `capture` then `run` equal to the eager outputs bit for bit (the property ops.py:3855-3857 states); save -> load of the program keeps its outputs; one refusal per admit group with its door text (file:line in the case) | L |
| NN2a LAYERS-SEQ | 63.0 Sequential (all methods; UNet, LanguageModel, from_checkpoint, load as constructors), 64.0-64.21, 69.0 SCVI, the sequence estimators' `lr_schedule` (spec 2.4: sequence/sequence_member.mojo and core/schema/sequence.json for that item only); the description builder moved into core; C6 | new sequence/sequential_member.mojo, autograd/sequential_describe.mojo, sequence/nn_layer_member.mojo, autograd/scvi_member.mojo; core/schema/nn_sequential.json, nn_layers.json, nn_scvi.json; sequence/sequence_member.mojo, core/schema/sequence.json (lr_schedule); core/member_route_rows_nn2a.mojo; capi/tests/smoke_p3nn2a.h | NN1 (reader C52-C59, the session for BatchSource), NN2b's contract (schedules, ParamGroup: this document) | smoke_p3nn2a: checks/oracle_fixtures/blocks/Sequential.oracle through C (construct by layer methods, compile, fit, predict); every fixture of checks/oracle_fixtures/cnn (Conv2d, Conv1d, the pools, BatchNorm1d / 2d) and sequence/LayerNorm.oracle through the 64.k members; a sequence estimator fitted with an `lr_schedule` spec equals the stored training fixture of its Python call (written once by the orchestrator); digests of two fits equal | L |
| NN2b OPTIM-FN | 66.0-66.10, 67.0-67.5, 68.0, the 21 functions of 2.1 / 2.3 (import_model, importers.supported_ops, importers.onnx.read and the 18 training / norm functions); C8 | new training/optim_member.mojo, training/schedule_member.mojo, training/generator_member.mojo; core/schema/nn_optim.json, nn_schedule.json, nn_generator.json, core/schema/functions/nn_training.json, nn_importers.json; core/member_route_rows_nn2b.mojo, core/function_rows_nn2b.mojo; capi/tests/smoke_p3nn2b.h, capi/tests/function_conformance_nn2b.json | NN1 (reader), F0, W1 | every fixture of checks/oracle_fixtures/training (SGD, Adam, AdamW, ConstantLR, ExponentialLR, OneCycleLR, StepLR, WarmupCosineLR), checks/oracle_fixtures/sequence (Adafactor, Adagrad, Adamax, LAMB, Lion, NAdam, RMSprop, layer_norm_forward / _backward), checks/oracle_fixtures/generator/Generator.oracle replayed through C; WarmupLinearLR and the functions without a fixture: property cases (spec 4.5) and listed as owing a fixture | L |
| NN3 BLOCKS | 65.0-65.11: the four blocks (forward, backward, step, state_dict / load_state_dict with named arrays, allocate_state), the decode sessions (step, forward, decode, sync_state, load_state, close, discard), the state records; C10 | new mamba/nn_block_member.mojo; core/schema/nn_blocks.json; core/member_route_rows_nn3.mojo; capi/tests/smoke_p3nn3.h | NN1 (reader, state outputs, holds), W1 | checks/oracle_fixtures/blocks/Mamba1Block.oracle, Mamba2Block.oracle, TransformerBlock.oracle through C; Mamba3Block and the decode sessions: the property that decoding t steps equals the forward of the t-step sequence where the class docstring states it (NN3 cites the line), else a fixture written once by the orchestrator | L |
| LM1 TOKENIZE | 70.0-70.4 and the three lm_corpus functions; a typed host entry for the BPE bodies (R today); C12 | new tokenizer/tokenizer_member.mojo, tokenizer/corpus_entry.mojo; core/schema/lm_tokenizer.json, core/schema/functions/lm_corpus.json; core/member_route_rows_lm1.mojo, core/function_rows_lm1.mojo; capi/tests/smoke_p3lm1.h, function_conformance_lm1.json | NN1 (reader) | no tokenizer fixture exists under checks/oracle_fixtures (by ls): the case loads a vocabulary committed with the fixtures, encodes a stored text and compares the ids and `identity` (tokenizer.py:263) with values the orchestrator writes once from Python; decode(encode(x)) == x as a property | M |
| LM2 BYTE-LM | 71.0-71.2: the trainer (train_step(s), evaluate, logits, next_bytes, state_dict / load_state_dict, export_gradients, every checkpoint form), LanguageModelInference (CPU library), the config spec; the JSON checkpoint moved out of the door | new training/byte_lm_member.mojo; core/schema/lm_byte.json; core/member_route_rows_lm2.mojo; capi/tests/smoke_p3lm2.h | NN1 (reader), LM1 (TokenBatches as `data_schedule`) | no byte-LM fixture under checks/oracle_fixtures: N train steps of a small committed config from fixed ids give the `digest_` / `training_digest_` the orchestrator writes once from Python; a checkpoint written by Python loads in C and continues to the same digest | M |
| LM3 HF-MODELS | 72.0-72.9 (ParallelCausalLM c_pending, section 11), catalog, plan_for, verify_catalog_entry, tokenizer.pattern_name, tokenizer.pretokenize, the 8 constants; the HF tables of models/config.py moved into core; first item: the door / core split of bindings/causal_lm_public_door.mojo | new transformer/causal_member.mojo, transformer/hf_config_tables.mojo; core/schema/lm_causal.json, core/schema/functions/lm_models.json; core/member_route_rows_lm3.mojo, core/function_rows_lm3.mojo; capi/tests/smoke_p3lm3.h, function_conformance_lm3.json | NN3 (blocks), LM1 (tokenizers), NN1 (reader) | spec 7.2: a catalog model's generation equals its stored tokens (bindings/mojolearn/models/catalog.json records; whether every record stores generated tokens is not established: LM3 cites the field), through C | L |
| W2 WIRE-2 | the family numbers 62-72 into core/member_families.mojo and the header; the dispatch lines of every rows file above; the smoke includes and function runners; D1-D4 if W1 did not take them (then ABI 10); the hold rule (3.3) | spec 7.0 W1 files | every other wave-2 lane | spec 7.2 W2 row | M |

RUN (the orchestrator; lanes run nothing): after W2, `pixi run capi-build && pixi run capi-smoke` with smoke_p3nn1 ..
smoke_p3lm3 and the function runner on the CPU column; the GPU columns on the L40S (`bash tools/ops/capi_build.sh
--target sm_89 --mode identical`, then `fast`, + `capi_smoke.sh`); host and L40S identical digests equal (spec 7.5).

---------------------------------------------------------------------------------------------------------------------

## 15. QUESTIONS FOR ANDREW (each with a recommendation)

| Q | question | recommendation |
|---|---|---|
| QN1 (= spec Q4) | The neural and language-model surface: program handles (the session and its programs) for the graph, members for Sequential, layers, blocks, optimizers, schedules, tokenizers, trainers and the Hugging Face models, all in the one member state table, as section 1? And are the Hugging Face models and the byte-LM trainers in scope for every language? | Yes and yes: one handle mechanism, the session's graph form kept (it is already language-neutral), each object keeping its Python / PyTorch shape (AGENTS.md:140-163, :226-228). |
| QN2 | Model files across languages: spec 6 says bytes, not paths. The NN surface also has path parameters in its public API (save_checkpoint(path), Program.save(path), save_training(path) with an atomic replace and a verify sidecar) and external files of gigabytes (safetensors, HF directories, corpora, shard directories). | Both: Mojolearn's own archives through `mojolearn_model_save` / `_load` (bytes) and a `data` form of each session save / load; the Python path parameters kept on the same writer; external and streamed files as paths the core opens (section 10). |
| QN3 | A state that another state holds (a decode session's block, a stream's model): refuse its free, or defer the free until its holders are freed? | Defer (3.3): garbage-collected adapters finalize in any order; one locked count at construction and free, nothing per call. |
| QN4 | Spec 7.2's NN2 holds 43 classes and 21 functions. Split it into NN2a (Sequential, layers, SCVI) and NN2b (optimizers, schedules, Generator, functions)? | Yes: two files sets that do not overlap, both L; NN2a reads NN2b's specs by this document's contract, as wave-1 lanes do. |
| QN5 | float16 and bfloat16 in the C ABI (MOJOLEARN_DTYPE_F16 6, BF16 7)? | Yes: Session.tensor, predict(dtype="float16") and safetensors use them today; without them those parameters are refused on C. |
| QN6 | The four ABI deltas D1-D4 (positional values, the rank-N array block with in-place arrays, state outputs, the TENSORS value kind): into ABI 9 now (W1) rather than a later ABI 10? | Into ABI 9: one bump (spec 2.6 "one bump"); every wave-2 NN / LM lane needs them, and positional values also make every member method call cheaper. |
| QN7 | ParallelCausalLM, Program.distribute / partition, Session.load_distributed / load_partitioned in C | Follow spec Q5 (coordination in core); c_pending in words until then (section 11). |

---------------------------------------------------------------------------------------------------------------------

## 16. NOT ESTABLISHED BY READING (each lane's first items)

| item | where to look | lane |
|---|---|---|
| whether _distributed_program.py / _partitioned_program.py hold driver logic | bindings/mojolearn/_distributed_program.py, _partitioned_program.py; autograd/autograd_distributed_run.mojo, autograd_partition_run.mojo | NN1 |
| the door / core split of CausalLM generation and of the byte-LM JSON checkpoint | bindings/causal_lm_public_door.mojo (4,906 lines), bindings/byte_lm_json_checkpoint_pyapi_door.mojo | LM3, LM2 |
| the device entries of the CNN layers, Embedding's entry resolution, the bodies of residual_dropout, accumulation_is_aligned, clip_grad_norm_, supported_ops | bindings/xcnn_*_door.mojo, embedding_layer_native_door.mojo, the `_mojolearn_training` image | NN2a, NN2b |
| the safetensors reader's core file | bindings/mojolearn/models/safetensors.py:15 `_NATIVE` and its door | LM3 |
| each class's accepted devices (schema `devices`) | each door's route | every lane |
| whether `Sequential.layers()` (:2386) / `parameters()` (:3210) need list outputs beyond RESULT fields | the methods' Python returns | NN2a |
