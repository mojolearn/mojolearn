# The bespoke nets: what replaces them and what must exist first (2026-12-01, lane post090-neural-1)

Andrew, 2026-12-01: the small MLP trainer and the byte language model become functions that return a
`Sequential` (as `UNet` is, `python/mojolearn/_x_sequence_unet.py`); Samba leaves the product once its blocks stand
on their own (the brief's Amendment 1). Nothing below is done yet: no bespoke file has been deleted. This note is
the order of work and the reason each step waits. The dependency map (files, bindings, lanes, build lists) is
`~/mojolearn-evidence/briefs-20261201/post090-neural-1-work/bespoke_map.md`.

## Why no deletion was made in this lane

A removal touches about 50 (Samba) and 70 (byte LM) Mojo files, three merged host units, every build / pack / load
list and about 25 lanes, and the names are entangled with code that stays:

- `training.Generator` runs inside the Samba owner (`bindings/samba_public_native_pack.mojo`,
  `core/samba_entry_table.mojo`); `training/samba_ops.mojo` is the optimizer and accumulation primitive library;
  `samba_inference_run.mojo` serves the Mamba public door; `samba_head_native_unpack.mojo` the optimizer router.
- `CausalLM` reads `neural_inference._binding`; `core/byte_lm_entry_table.mojo` is the sequence optimizer's entry
  table; `training/byte_lm_afn.mojo` is imported by the transformer kernels; `byte_checkpoint_*` by cross-vendor
  training and `ops.BatchSource`.
- `autograd/small_mlp_*.mojo` back `ops.Session.small_mlp` and `training.mlp_inference_sessions`.

A lane compiles nothing, so a removal of this width written blind would break the integration build in many
places at once. Each step below is sized so the orchestrator's one compile can check it.

## Step 1. What `Sequential` must gain first (part 2 of the brief; none of it is built)

| need | for | form |
|---|---|---|
| a public training step: `forward(X)`, `backward(y)` / `loss_and_grads`, `step()`, `apply_gradients(grads)` as one native call each | the small MLP trainer's `train_step`, `loss_and_grads`, `apply_gradients`; the byte LM's `train_step`, `train_steps`, `export_gradients`; every custom loop | new operations of the Sequential door (`bindings/sequential_keys_unpack.mojo` operation table, `sequential_execution_pack.mojo`) over the fitted native model that `fit` already keeps; the model, tape and optimizer state are resolved once at `compile` and held by the native owner, so a step is one call with the batch buffers |
| (row 1 written by sub-lane p090n-step, not compiled: `train_step`, `loss_and_grads`, `apply_gradients`, `forward`; `bindings/sequential_step_pack.mojo`, the fit loop's stepped instance `autograd/model.mojo` model_step_state. The state is the fit's host arrays, uploaded and downloaded once a call: a device-resident session is the next item) | | |
| a loss given as a native program | a user's own loss; the three losses with several model outputs | `compile(loss=program)` where `program` is a sealed `ops.Program` of two inputs (output, target) and one scalar output, replayed on the model's tape after the last layer; never a Python callable |
| weight tying (`lm_head(tie=<embedding layer>)`) | Samba's default; common language models | a reference argument, renumbered in containers like `residual(source)` |
| `ignore_index` for `cross_entropy`, `nll`, `token_cross_entropy` | the byte LM (`-100`) | one integer word of the loss options |
| gradient clipping and accumulation for every optimizer of `compile` (`max_grad_norm`, `clip_grad_value`, `accumulation_steps`) | Samba, the byte LM under ParallelByte | the `Session.optimizer` clip arguments already exist; `compile` forwards them |
| a step-based warmup-cosine schedule | Samba | beside `linear_warmup` in `autograd/nn_optim.mojo` |
| `mamba3_block`, `mamba2_block`, `mamba1_block`, `transformer_block` as layer kinds that call the FUSED block kernels | Samba's blocks; "Fused kernels stay" | one kind each, forward and backward through the block's existing tape op (`Session.mamba_block`, `Session.attention_block`), parameters named as the block classes name them |
| mixture of experts and the graph convolutions as layer kinds | part 2 | `moe` over `sequence_moe_native_door.mojo`'s body; `gcn_conv` / `sage_conv` need a second model input (the adjacency), which `Sequential` does not have: `fit(X, y, graph=...)` first |
| greedy decoding (`next_tokens`) and resident decode state | the byte LM's `next_bytes`; Samba's `step` (only if kept) | `Program.decode` exists (held out); a `Sequential.generate` over it |
| the missing losses by name (`bce`, `poisson_nll`, `gaussian_nll`, `soft_margin`, `multilabel_soft_margin`, `multi_margin`, `multilabel_margin`, `hinge_embedding`) and optimizers (`nadam`, `radam`, `adamax`, `adadelta`), schedules (`linear`, `constant_factor`, `polynomial`, `cyclic`) | the gap table | `autograd/nn_losses.mojo`, `autograd/nn_optim.mojo`, one body each |

State after lane p090n-blocks (2026-12-01, uncompiled): `mamba1_block`, `mamba2_block`, `mamba3_block`,
`transformer_block` (codes 95..98, `autograd/nn_block_kinds.mojo`) and `lm_head(tie=)` are built, with the lanes
`sequence-composed-blocks` (embedding, mamba3_block, transformer_block, rms_norm, tied lm_head, one seeded step),
`sequence-composed-mamba1-block` and `sequence-composed-mamba2-block`. `moe` and the graph convolutions are NOT
built; their exact design:

- `moe(num_experts, top_k, ...)` (code 99): MoEBlock's body is not an autograd-tape op today: its forward is
  `sequence/ops_impl.mojo moe_forward_core` and its backward the `op_moeb_*` launches of
  `autograd/kernels/moe.mojo`, driven by the x_sequence tape (`sequence/moe.mojo`, `moe_dev.mojo`) and on the
  host by SEQ_MOE_FORWARD / SEQ_MOE_BACKWARD. The layer needs one custom tape tag (`MOE_TAG`) whose record runs
  `moe_forward_core` into the node's output with the routing saved (logits, picks, weights in tape storage) and
  whose rule (in `ModelRules`, after the step tags) runs the `op_moeb_*` sequence `sequence/moe.mojo`'s backward
  runs, reading the saved routing; the host arm calls the CPU image's SEQ_MOE_BACKWARD body. Parameters: MoEBlock's
  router, gate, up and down tensors packed as `sequence/moe_weights.mojo` lays them (`moe_weights_ptrs`), so no
  copy per step, as for the blocks.
- `gcn_conv(out_channels, ...)`, `sage_conv(...)`: the adjacency is a second model input. `fit(X, y, graph=A)`
  and `predict(X, graph=A)` take it (CSR arrays or a dense (n, n) array, admitted once a call in UNPACK, uploaded
  once a call); `FitConfig` and the predict request carry its executor address and sizes; `_model_forward_v2`
  hands it to the graph kinds through the forward topology (as `blocks()` hands the runtime); the kinds record
  `graph_tape.mojo`'s ops (`rules_graph.mojo`, `rules_graph_host.mojo` already in ModelRules' import family or
  added after the step tags). A model with no graph kind refuses `graph=`; a graph kind without `graph=` is
  refused at fit.

State after sub-lane p090n-kinds2 (2026-12-01, uncompiled):
- `moe(intermediate_size, num_experts=8, top_k=2, norm_topk_prob=True, hidden_act="silu")` is built (code 99,
  `autograd/nn_moe.mojo`): the forward is `moe_tape_train_step`'s launch sequence (route, grouping in training only,
  the item-form hidden and out ops) into tape storage, and training records route_ops' own three nodes (MOE_ROUTE,
  MOE_HIDDEN, MOE_OUT) with the layer's sizes and routing in each node's saved words; ModelRules answers tags
  112..114 with route_ops' MoeRules built from those words. Three nodes, not one: they are MoEBlock's existing tape
  graph, and the tape then adds x's two contributions as it does for MoEBlock. Lane `sequence-composed-moe`, arms
  `coverage_composed_moe_scale_{cpu,gpu}`, native check `sequential_block_kinds` fixture 5 (the layer equals
  `moe_tape_train_step` word for word). Not done: predict runs the item forms, not `moe_forward_core`'s tiled device
  forms, because that body allocates its scratch with no free and syncs (`sequence/ops_impl.mojo`); taking caller
  scratch there would let predict use the faster forms. `moe_tape_train_step` keeps its own copy of the four launches
  (`autograd/route_ops.mojo` is reached through `sequence/ops_impl.mojo`; moving it onto `nn_moe`'s driver is a
  one-line change for a build round).
- `gcn_conv` / `sage_conv` are NOT built. The obstacle: their rules (`autograd/rules_graph.mojo` GraphRules) launch on
  x_cnn's own device context (`cnn_ctx`, `gemm_m`, `spmm_m`, `graph_op_m`, `map2_m` with resident-handle operand
  masks) and their forward (the normalised CSR build from `edge_index`, the SpMM, the GEMM) lives in
  `bindings/xcnn_graph_native_door.mojo` over x_cnn resident handles, not in the Exec world the Sequential tape and
  executors use; `rules_graph_host.mojo` runs x_cnn's host bodies over host arrays. Recording those nodes on a
  Sequential tape would hand x_cnn entries DeviceExec addresses they cannot resolve. What it needs, in order: (1)
  the forward bodies (normalised adjacency, CSR SpMM in fixed order, the transposed fold, SAGE's mean / max
  aggregate and the L2 row normalisation) callable as Exec element ops, the x_cnn entries then calling the same
  bodies (one body per operation), so GraphRules can take an `ex: E` and launch through it; (2) the graph input:
  `fit / predict / train_step(..., graph=)` with `edge_index` (2, nnz) and optional `edge_weight`, admitted in the
  Sequential UNPACK once a call, the CSR (forward and transposed, with GCN's normalised values) built and uploaded
  once a call by native code, its addresses carried in `FitConfig` / the predict request and handed to the graph
  kinds through the forward topology (as `blocks()` hands the block runtime); a model without a graph kind refuses
  `graph=`, a graph kind without it is refused at fit; (3) the kinds over (n_nodes, channels) samples with B = 1
  (the graph is the batch), parameters as PyG names them (`lin.weight`, `bias`; `lin_l.weight`, `lin_l.bias`,
  `lin_r.weight`).

Mixed precision (design only): training in float16 needs a float32 master copy of every parameter, a rounding op
after each float16-compute layer (the inference plan `_HalfForwardTopology` in `autograd/model.mojo` already
classifies layers the way `torch.autocast` does) and a loss scale; the gradient of the rounding op is the
identity. The rounding is integer statements (`core/half_round.mojo`), so the bits agree across vendors. It is a
`compile(dtype="float16")` option; it is not built.

## Step 2. The small MLP trainer

`SmallMLPTrainer` is a fixed Linear(8, 16), ReLU, Linear(16, 3) with weights the caller must supply; `MLPInference`
is its forward. It is a verification fixture (lanes `mlp`, `mlp-bf16w`, `mlp-int8w`, `nn-tr-small-mlp`,
`neural-trainer-unfused`, `psd-neural-trainer-ckpt`), with no use a `Sequential().linear(16).relu().linear(3)`
does not serve. Recommendation: remove it and `MLPInference`, not a recipe; keep `ops.Session.small_mlp`,
`training.mlp_inference_sessions` and their kernels, and move `ParallelNeuralTrainer` to take a compiled
`Sequential` once step 1's training step exists.

## Step 3. The byte language model

It has users' value (`LanguageModelTrainer`, the language model guide, CPU training). The recipe:
`embedding(vocab, d)`, per layer `residual_block(rms_norm(1e-6).attention(heads, kv_heads, rotary=True))` and
`residual_block(rms_norm(1e-6).gated(linear(m, bias=False), silu | linear(m, bias=False)).linear(d, bias=False))`,
`lm_head(vocab)`, `loss="token_cross_entropy"`, AdamW. `SmallByteLanguageModelTrainer(parameters, ...)` then builds
that model, loads `parameters` under the registry's names and forwards each method to step 1's operations.
Open before it can replace the kernels: whether `attention`'s projection layout and rotary pairing equal
`w_q / w_k / w_v / w_o` (bits change either way; the weights must load); `chunked_lm_head_v2`; the JSON and binary
checkpoints (kept as files the recipe reads and writes through `byte_checkpoint_*`, which stay); the
`ParallelByteLanguageModelTrainer` schedules, which need the cross-vendor fold over a `Sequential`'s gradients.
The composed model runs the generic attention and gated layers where the trainer runs fused kernels
(`training/byte_lm.mojo`): Andrew overturned the measured-winner gate for this net; the steady-state step time of
both is to be reported when the recipe runs.

State after sub-lane p090n-bytelm (2026-12-01, uncompiled): `mojolearn.LanguageModel(config, parameters=, lr, betas,
eps, weight_decay)` is built (`bindings/sequential_language_model_unpack.mojo`, the door's `language_model` operation):
embedding, one `transformer_block` a layer (the FUSED Llama block: the byte LM's `_block_weights` and the kind's
`attn_step_entry` build the same `LlamaDeviceWeights` of the same nine tensors and run `llama_decoder_layer_forward`
with BlockOptions' defaults, rmsnorm 1e-6, rope theta 10000, swiglu, no biases), lm_head, compiled
token_cross_entropy + AdamW; `parameters` (the registry's flat vector or names) is copied through the layout map
(registry block piece k -> transformer_block piece (0, 2, 3, 4, 5, 1, 6, 7, 8)[k], no transpose; the total checked
against the model's count). `Sequential.evaluate` (STEP_PART_EVAL) and `Sequential.next_tokens` (OUT_NEXT_TOKEN) are
built; lane `sequence-language-model`. Not built, and why the trainer is not yet forwarded and nothing is deleted:
`ignore_index` (the fused head OPS_LM_HEAD_V2 divides by `rows`: a device count of kept rows and zeroed rows in the
forward, the backward and the host arm, and target admission of -100); `train_steps` as one native loop and a
device-resident training session (the stepped call uploads and downloads params, m and v each call: forwarding the
trainer's resident step to it would add 3 x n_params transfers a step); `export_gradients` / `step_result="full"`
(the last gradient kept with the session); the inverse map and the trainer's state words (flags, counters, optimizer
scalars) for `export_state`, `load_state_dict` and the JSON and binary checkpoints; `logits(ids, lengths)` with +0.0
padding; `ParallelByteLanguageModelTrainer` over `loss_and_grads` + the cross-vendor fold + `apply_gradients`.

## Step 4. Samba leaves (Amendment 1), last and in its own commits

Conditions and their state today:
1. Its blocks covered by their own lanes, training included. `Mamba3Block`, `TransformerBlock`, `Embedding`,
   `Session.mamba_block`, `Session.attention_block`, `Sequential.rms_norm`, `rotary`, `embedding`, `lm_head`,
   `trapezoid_scan` have lanes; a Mamba-3 BLOCK trained inside a model has only the Samba lanes (`samba`,
   `samba-untied-dropout-accum`) and `nn-pg-session-blocks`. Step 1's block layer kinds with a
   `sequence-composed-mamba3-block` lane (embedding, block, rms_norm, tied lm_head, one seeded step) and an arm in the
   block kernel close it. Until then the Samba lanes are part of what proves those kernels.
2. Stays: everything in "Why no deletion" above, the block kernels, `rules_mamba3.mojo`, the AFN arms
   (`MOJOLEARN_AFN_SAMBA_*` are read by the Mamba kernels).
3. Move first: the `Generator` operations out of the Samba owner into their own door; `samba_ops.mojo`'s primitives
   are renamed only if a build is at hand.
4. Then remove: `SambaConfig`, `SambaStack`, `SambaState`, `SambaDecodeSession`, `SambaInference`, the Samba arm of
   `ParallelNeuralTrainer`, `_samba_impl.py`, `_native_samba_bridge.py`, the Samba-only Mojo of the map, lanes
   `samba`, `samba-untied-dropout-accum`, `samba-bf16w`, `samba-int8w`, `samba-decode-session`,
   `samba-optimizer-state`, `nn-ep-samba-stack`, `nn-ep-samba-inference`, their revisions, arms, native checks,
   tests and bench rows, with the four tombstone parts.

References to Samba outside the library (listed, not edited): the bench rows of `tools/bench_board_neural.py`
(`samba-train-step`, `samba-forward`, `samba-decode-n`, `samba-infer`) and their stored cells under
`bench/results/`; `docs-site/neural_networks.md`; the files under `docs/` the map counts; the paper, the site and
the `models/` catalogue were not searched by this lane.
