# PyTorch alignment of the neural-network surface (lane w594, 2026-12-21)

Part of `docs/plans/REFERENCE_ALIGNMENT_2026-12-21.md`; the rule is AGENTS.md part 2, "The interface hierarchy"
(with Andrew's caveat: more divergence from PyTorch is acceptable if warranted). The table is
`docs/plans/pytorch_alignment_2026-12-21.tsv`: one row per public neural-network name (507 rows), with three separate
verdicts per row (reference correctness, cross-hardware identity, API compatibility), whether a difference is
warranted, the fix, and file:line on both sides.

What was read, and nothing else: PyTorch 2.14.1 source (`torch/version.py:4`) under
`~/mojolearn-evidence/verify-models-venv/lib/python3.14/site-packages/torch` (`nn/modules/*.py`, `nn/functional.py`,
`nn/init.py`, `optim/*.py`, `amp/grad_scaler.py`, `autograd/gradcheck.py`), never imported; ours at
`lane/w506` = `d9ef419c7d`: `src/core/schema/nn_*.json`, `cnn.json`, `sequence.json`, `functions/nn_*.json`,
`functions/neuralops.json`, the generated `src/capi/mojolearn_api.json`, `python_capi/mojolearn_capi/_generated_estimators.py`,
and the bodies named in the rows. Paths below are repository paths; `torch/...` paths are inside the PyTorch tree above.
Nothing was run, compiled or measured (the counts below were made with `grep`/`cut`/`wc` and one `awk` field count over
the table, read-only).

Scope: the nn library units (`tools/ops/capi_units.json:118-134, :181-199`: nnmodels, nnsession, nnlayer, nnscvi, nnrt,
nnseq, nnkern, nntrain). MLPRegressor/MLPClassifier are scikit-learn's and stay with `SKLEARN_ALIGNMENT_2026-12-20.md`;
the language models (lmtok, lmbyte, lmcausal) wait for the Hugging Face audit.

## (a) Summary counts

API verdict (column 9) by group:

| Group | rows | identical | differs | no PyTorch reference | not audited |
|---|---|---|---|---|---|
| `Sequential` and its methods (incl. `from_checkpoint`, `load`) | 134 | 50 | 40 | 44 | 0 |
| layer, block, optimizer, schedule, generator classes and their methods; UNet, LanguageModel, SCVI, nnmodels estimators | 90 | 19 | 27 | 44 | 0 |
| `Session` (autograd tape) and its methods | 247 | 41 | 69 | 59 | 78 |
| `training.*`, `cross_entropy`, `clip_grad_norm_`, `layer_norm_*` | 16 | 0 | 6 | 10 | 0 |
| `neuralops.*` (PyG / neuraloperator references, not PyTorch) | 16 | 0 | 0 | 16 | 0 |
| importers / exporters, `gradcheck`, programs | 4 + counted above | 0 | 1 | 4 | 0 |
| **total** | **507** | **110** | **142** | **177** | **78** |

Of the 142 that differ, 37 differ only where warranted (native execution, no Python forward, float32, our streams:
"forced by our guarantees"), 38 partly, 67 accidentally. Reference correctness (column 7): 10 rows compute a different
answer from PyTorch for the same call (listed first in (b)); 129 Session rows and 21 others were not audited or could not
be determined by reading (part (e)). Cross-hardware identity (column 8): 91 rows are in verify by a named verify test;
**no neural-network name has a fault arm in verify** (`src/core/sabotage/` holds four NN-related patches, none on a
layer, loss or optimizer formula); the optimizer formulas have sabotage defines only inside the native Mojo checks
(`src/training/checks/optimizer_check.mojo`, `optimizer_fixture.mojo`: `OPT_SAB_EPS_INSIDE_SQRT`, `OPT_SAB_MHAT_FORM`,
`OPT_SAB_NESTEROV_ORDER`, `OPT_SAB_ADAMW_AS_ADAM`, ...).

## (b) The differences, ranked

Ranking: (1) a different answer from the reference, (2) code that migrates unchanged but silently computes something
else, (3) code that is refused, (4) missing optional arguments, (5) wording. Each line: ours / torch.

**Different answers (reference correctness)**

1. `Session.cross_entropy(weight=)` is ONE VALUE PER POSITION; torch's `weight` is per class, which ours calls
   `class_weight`; `ignore_index` defaults to None where torch's is -100 (`src/core/schema/nn_session.json:146` /
   `torch/nn/functional.py:3478`). A migrated `cross_entropy(x, t, weight=w)` returns another loss. Accidental.
2. `Session.linear(x, weight, bias)` takes the weight as (in, out), the transpose of `F.linear`; a square torch weight
   is accepted and gives a wrong answer (`nn_session.json:119` / `torch/nn/functional.py:2382`). Our own
   `training.linear_forward` takes torch's layout (`functions/nn_training.json:15`): two conventions. Accidental.
3. Default initialisation of `Sequential` linear and conv layers is Glorot uniform `sqrt(6/(in+out))` for weight AND
   bias (`src/autograd/model.mojo:1088-1122`); torch's `Linear`/`Conv*` draw `kaiming_uniform(a=sqrt 5)`, i.e.
   U(+-1/sqrt(fan_in)), for both (`torch/nn/modules/linear.py:117-128`). The same model trains to a different result.
   Only the distribution can follow torch (torch's generator is not ours: bits can never match). Accidental.
4. `ConstantLR` is a warmup-then-constant rate `(peak_lr, warmup_steps, total_steps, min_lr)`
   (`nn_schedule.json:116, :120`); torch's `ConstantLR(optimizer, factor=1/3, total_iters=5)` multiplies the rate by
   `factor` for `total_iters` steps (`torch/optim/lr_scheduler.py:773, :806`). Same name, another schedule.
5. `Session.backward(loss, accumulate=False)` replaces stored gradients; torch's `backward` always accumulates into
   `.grad` (`nn_session.json:150`). A loop that relies on accumulation over micro-batches gives other gradients.
6. `OneCycleLR` does not cycle momentum; torch cycles it by default (`cycle_momentum=True, base_momentum=0.85,
   max_momentum=0.95`) (`nn_schedule.json:74, :78` / `torch/optim/lr_scheduler.py:2389`).
7. `Sequential.rms_norm(eps=1e-06)` vs `RMSNorm(eps=None)` = `torch.finfo(dtype).eps` (1.19e-7 for float32)
   (`nn_sequential.json:176` / `torch/nn/modules/normalization.py:392`).
8. `clip_grad_norm_(error_if_nonfinite=True)` raises on a non-finite norm; torch's default False returns the inf/nan
   norm and clips (`functions/nn_training_top.json:20` / `torch/nn/utils/clip_grad.py:189`).
9. `Adafactor(eps=None)` vs torch's `eps=(None, 1e-3)`: torch clips the relative update with the second eps by default
   (`nn_optim.json:349` / `torch/optim/_adafactor.py:24`).
10. `Sequential.state_dict()` names: batch norm has no `num_batches_tracked`, recurrent tensors are `.weight_ih`
    (torch: `.weight_ih_l0`, `_reverse`), attention blocks `.q_weight` (`src/autograd/model_blocks.mojo:697-725`);
    `load_state_dict` of a torch LSTM/BatchNorm `state_dict` therefore needs `names=`/`strict=False`.

The update formulas themselves agree with torch where they were read: SGD momentum buffer from the first gradient,
dampening, Nesterov `g + momentum * buf`, coupled L2 decay (`src/training/IDENTICAL_OPTIMIZER_CONTRACT.md:21` /
`torch/optim/sgd.py:364-367`); Adam's `eps` outside the square root of the bias-corrected second moment and
`step = lr / bc1` (`IDENTICAL_OPTIMIZER_CONTRACT.md:274`, clause 4d / `torch/optim/adam.py:498-519`); AdamW's decay
`p *= 1 - lr*wd` before the moments (`IDENTICAL_OPTIMIZER_CONTRACT.md:23` / `adam.py:419`). They differ only in
rounding: our first moment is `b1*m + (1-b1)*g` (pinned by `OPT_SAB_MOMENT_LERP`) where torch uses `lerp`, and `beta^t`
is integer binary exponentiation (clause 5.1) where torch uses `beta ** step`; expected size about 1 ulp of float32 per
step, growing slowly with `t`. BatchNorm's running variance is unbiased as torch's (`src/x_cnn/ops.mojo:807`) for the
standalone `BatchNorm*d`; LayerNorm uses the biased variance with `eps` inside the square root as torch. Float32
matrix products and sums use a fixed fold order; against torch's float32 (TF32 off by default) expect about 1e-6
relative differences, and larger only for ill-conditioned reductions.

**Silent API differences (migrated code runs and means something else)**

11. `MaxPool2d` / `MaxPool1d`: positional 5 is `ceil_mode` where torch has `return_indices`, so `MaxPool2d(2, 2, 0, 1,
    True)` silently ceils (`nn_cnn_layers.json:133, :211` / `torch/nn/modules/pooling.py:55`).
12. `Sequential.conv2d` / `conv1d`: positional 5 is `bias` where `LazyConv2d` has `dilation`; there is no `dilation`
    (`nn_sequential.json:50, :63` / `torch/nn/modules/conv.py:1595`).
13. `Sequential.parameters()` / `named_parameters()` return COPIES (`src/sequence/sequential_member.mojo:2284`); the
    standalone optimizers update the arrays they are given in place (`nn_optim.json:21`), so
    `opt = Adam(model.parameters()); opt.step(grads)` changes nothing in the model and raises nothing.
14. `multihead_attention`, `transformer_encoder_layer`, `transformer_decoder_layer`: `batch_first` defaults to True;
    torch's default is False (`nn_sequential.json:325, :341, :353` / `torch/nn/modules/activation.py:1163`,
    `transformer.py:745`). Warranted that models are batch-first; not warranted that the default flips silently.
15. `Embedding.from_pretrained` has no `freeze`, so `from_pretrained(E, True)` binds `padding_idx=True`
    (`nn_graph_layers.json:186` / `torch/nn/modules/sparse.py:214`).
16. `Session.embedding(table, ids)` and `training.embedding_forward(weight, ids)` swap torch's `(input, weight)`;
    `Session.layer_norm(x, weight, bias)` puts `weight` where `F.layer_norm` has `normalized_shape`
    (`nn_session.json:141, :120`, `functions/nn_training.json:87`).
17. `Sequential.forward` / `__call__` always run in training mode and there is no `train()`/`eval()`
    (`nn_sequential.json:578`); `model.eval(); model(x)` raises AttributeError, and `model(x)` keeps dropout on.
18. Session reductions take NumPy's `axis`/`keepdims` (`nn_session.json:70-72`); torch's `dim`/`keepdim` are refused.

**Refused or missing (code fails loudly)**

19. `Sequential(nn_layer, ...)`: the first positional parameter is `numeric_mode` (`nn_sequential.json:21`), so torch's
    construction is refused "numeric_mode must be fast, identical or None".
20. Builder layer arguments: `linear(units)` instead of `out_features`; `dropout(p)` has no default (torch 0.5);
    `layer_norm`, `rms_norm` have no `normalized_shape`; `flatten` no `start_dim/end_dim`; `softplus` no
    `beta/threshold`; pools lack `padding/dilation/ceil_mode/return_indices`; `rnn` has no `nonlinearity`; `lstm`/`gru`
    no `bias`; `softmax` has no `dim` (rows of the table).
21. `Adam`/`AdamW`: positional 6 is `lr_schedule` where torch has `amsgrad`; `decoupled_weight_decay` missing on Adam;
    Mojolearn parameters (`lr_schedule`, `accumulation_steps`, `resident`, `numeric_mode`) are positional before
    torch's keyword-only ones (`nn_optim.json:18, :140, :203`).
22. Schedules take a base rate, not an optimizer: `StepLR(base_lr, step_size, gamma)` (`nn_schedule.json:12`) vs
    `StepLR(optimizer, step_size, gamma, last_epoch)` (`torch/optim/lr_scheduler.py:621`).
23. Optimizer `step(grads, max_norm)` / `zero_grad(grads)` take the gradients (`nn_optim.json:51, :61`); torch's read
    `.grad`. Warranted for the array optimizers (NumPy arrays have no `.grad`); the Session form keeps torch's loop.
24. `state_dict()` raises before fit; torch modules have tensors at construction (`sequential_member.mojo:2254`).
25. `load_state_dict(state, *, strict)`: `strict` keyword-only; returns the model, not `(missing_keys,
    unexpected_keys)` (`nn_sequential.json:626` / `torch/nn/modules/module.py:2535`).
26. No `mojolearn.nn`, `mojolearn.optim`, `mojolearn.nn.functional`, `mojolearn.nn.init` modules: layers and optimizers
    are top-level (`src/core/schema/layout/public_modules.json`; `GradScaler`, `ParamGroup` alone are in `nn`), there
    are no loss classes (`MSELoss`, `CrossEntropyLoss`) and no `Linear`, `ReLU`, `Dropout`, `LSTM` classes.

**Duplicates (AGENTS.md "No duplicates")**: three spellings of every optimizer (class `Adam(betas=)`, `compile(
optimizer='adam', beta1=, beta2=)`, `Session.optimizer(kind='adam', beta1=, beta2=)`) and of every schedule; two
`cross_entropy` with different `weight` meanings; `Session.clip`/`clamp`, `bce_with_logits`/
`binary_cross_entropy_with_logits`, `pow`/`pow_scalar`, `optimizer_state`/`optimizer_state_dict` (and the load pair),
`gather_rows`/`index_select`; `Sequential.save_checkpoint`/`export`, `from_checkpoint`/`load`, `upsample`/`upsample3d`,
`global_max_pool`/`adaptive_max_pool(1)`; `ParamGroup(betas=, beta1=, beta2=)`; `Sequential.add('relu')` as a third
spelling of `relu()`.

**Wording (lowest)**: the SGD/Adam refusal of `differentiable=` says "there is no autograd in this library"
(`nn_optim.json:36`, `:158`), which is false (`Session` is an autograd tape).

## (c) Lane-sized fix tasks

Files are disjoint between tasks that may run together; where two tasks must touch one file they are ordered (stated).
Every changed behaviour gets a verify test at the C interface and a fault arm in `src/core/sabotage/`; references to
pin offline (PyTorch 2.14.1, CPU, float32, `torch.use_deterministic_algorithms(True)`) are named per task; the
reference never runs in a test. Bits change on every column together where stated.

- **T1 Declarations (the construction form, part 4).** Files: `src/core/schema/nn_layers.json` (spec rows), the
  `Sequential` signature and layer-method rows of `src/core/schema/nn_sequential.json` (`:21`, `:30-:419`),
  `src/autograd/sequential_admit.mojo` (`seq_spec_words` :1903 generalised to every layer method; `sequential_add_hook`
  :1979 accepting every spec kind), `src/autograd/sequential_describe.mojo` (`seq_add_spec` :373: the in_features /
  in_channels check deferred to model build when the input is not yet known, instead of the refusal at :396-400),
  `tools/ops/gen_member_schema.py` (spec rows generated from the method rows: one parameter list per layer),
  `tools/ops/adapter_templates/python_template.py` (`Sequential(*layers, numeric_mode=None, input_shape=None,
  device=None)`, `append`, `__len__`, `__getitem__`; `mojolearn.nn` module placement). Renames `units` to
  `out_features`; torch's argument orders (conv `dilation`); `Dropout(p=0.5)`; `batch_first=False` default refused in
  words; a Python `nn.Module` subclass or callable refused with the ONNX alternative. Unit: nnlayer. Verify: new
  `Sequential.forms` test (part 4); fault arm: one spec word dropped in `seq_spec_words`. Fixtures: none from torch
  (same-model equality), plus torch's `repr` argument names for the docs.
- **T2 Losses and `compile` (after T1, shares nn_sequential.json).** Files: new `src/core/schema/nn_losses.json`
  (`MSELoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss`, `HuberLoss`, `L1Loss`, `SmoothL1Loss`, `NLLLoss`, `KLDivLoss`,
  `CTCLoss`, `BCELoss`, `PoissonNLLLoss`, `SoftMarginLoss`, `MultiLabelSoftMarginLoss`, `HingeEmbeddingLoss`,
  `MultiMarginLoss` with torch's signatures, `torch/nn/modules/loss.py:66-2151`), the `compile` row
  (`nn_sequential.json:422`), `src/autograd/sequential_compile_admit.mojo` (:155 `seq_loss_code` reads the spec;
  `ignore_index` default -100). `compile(loss=, optimizer=, scheduler=)` takes the loss, optimizer and schedule specs;
  the string tables go (no duplicates). Unit: nnlayer. Verify: one test per loss with `reduction` none/sum/mean and
  `ignore_index`; fault arm per loss on its reduction. Fixtures: torch loss values and gradients on a 6 x 4 batch.
- **T3 Initialisation (bits change).** Files: `src/autograd/model.mojo` (`model_init_params` :1088-1122),
  `src/sequence/seq_wide.mojo` (`_init_params` :5439), the conv init of `src/x_cnn/nn_cnn_layers.mojo`. Torch's
  bounds: U(+-1/sqrt(fan_in)) for linear/conv weight and bias. Units: nnseq, nnkern. Verify: re-record the Sequential
  and CNN tests; new test checking the bounds and first two moments of the initial weights; fault arm: the Glorot
  bound restored. Fixture: the bound formula per layer from `torch/nn/modules/linear.py:117`, `conv.py:182`.
- **T4 Model state (after T2, shares nn_sequential.json).** Files: `src/sequence/sequential_member.mojo`
  (`_state_dict` :2249, `_load_state_dict` :2357, forward's mode), `src/autograd/model_blocks.mojo`
  (`block_param_names` :697), `src/autograd/weight_import.mojo`, the state rows of `nn_sequential.json` (:578-:661).
  Torch key names (`weight_ih_l0`, `_reverse`, `num_batches_tracked`, `in_proj_weight`); parameters initialised at
  build when every size is known; `train()/eval()`; `parameters()` returning model-owned handles (or refusing a
  standalone optimizer in words naming `compile`/`train_step`); `load_state_dict(state_dict, strict=True)` returning
  `(missing_keys, unexpected_keys)`; one `save`/`load` pair (deletes `save_checkpoint`/`export` duplicate and
  `from_checkpoint`, with tombstones), `upsample3d` and `global_max_pool` folded. Unit: nnlayer, nnseq. Verify:
  state_dict key list of a model with linear, batch_norm, lstm, attention; fault arm: one renamed key. Fixture: torch's
  `state_dict().keys()` and shapes for the same model.
- **T5 Optimizers and schedules.** Files: `src/core/schema/nn_optim.json`, `nn_schedule.json`,
  `src/training/optim_member.mojo`, `src/training/schedule_member.mojo`. Torch's positional order (Mojolearn
  parameters keyword-only, last); `amsgrad` positional 6; Adam `decoupled_weight_decay` (the AdamW body);
  Adafactor `eps=(None, 1e-3)`; schedules taking the optimizer (`StepLR(optimizer, step_size, gamma, last_epoch)`),
  `ConstantLR` with torch's meaning (the compile table's `constant_factor` body), the warmup form under its own name;
  OneCycleLR momentum cycling; state_dict in torch's `{'state', 'param_groups'}` form; refusal words corrected. Unit:
  nnsession, nntrain. Verify: the `optim-*` tests extended; fault arms in verify for the existing
  `OPT_SAB_*` defines (moved from the native checks). Fixtures: torch trajectories, 20 steps, single-tensor path
  (`foreach=False`), for every optimizer and schedule.
- **T6 Session alignment.** Files: `src/core/schema/nn_session.json`, `src/autograd/session_member.mojo`,
  `src/autograd/session_op_admit.mojo`, `src/core/schema/functions/nn_training_top.json`,
  `functions/nn_training.json`. `cross_entropy` weight per class and `ignore_index=-100` (one cross_entropy body for
  `Session` and top level); `linear` weight (out, in); `dim`/`keepdim` (axis accepted as one mechanism); torch's
  argument orders (embedding, layer_norm, pad); `backward` accumulating by default with `zero_grad(set_to_none)`;
  `clip_grad_norm_(error_if_nonfinite=False)`; the duplicate names removed; and `mojolearn.nn.functional` placement
  of the functional forms. Unit: nnsession, nnrt. Verify: cross_entropy with class weights; linear with a square
  weight; fault arm: the weight transposed. Fixtures: `F.cross_entropy`, `F.linear`, `F.layer_norm` outputs.
- **T7 `mojolearn.nn.init`.** Files: `src/core/schema/nn_generator.json`, `src/training/generator_member.mojo`.
  `kaiming_uniform_(array, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None)` and the others filling in
  place on the existing draw bodies. Unit: nnsession. Verify: bounds and moments; fault arm: fan_out for fan_in.
- **T8 Layer classes.** Files: `src/core/schema/nn_cnn_layers.json`, `nn_graph_layers.json`,
  `src/x_cnn/nn_cnn_admit.mojo`. MaxPool order with `return_indices`; `count_include_pad` off MaxPool;
  `Embedding.from_pretrained(freeze=True)`; Mojolearn parameters keyword-only; adaptive pools' `output_size` required.
  Unit: nnlayer. Verify: positional-call cases; fault arm: the old order. Fixtures: none (signature cases).
- **T9 Session arguments not audited here.** The 78 "not audited" Session rows: per operation, arguments, broadcasting,
  NaN and empty input against `torch/nn/functional.py` and the torch C signatures. A reading task like this one,
  then fixes in T6's files after T6 merges.
- **T10 UNet verify test.** File: a new `src/core/schema/verify_lanes.d/nn_unet.json` and its fault arm.

## (d) Decisions for Andrew

- **D1 Construction (part 4): A, B, C or D.** Recommendation: **D**, with the per-language canonical styles below.
- **D2 Namespaces.** `mojolearn.nn` (layers, losses, `Sequential`), `mojolearn.nn.functional`, `mojolearn.nn.init`,
  `mojolearn.optim` (optimizers, `lr_scheduler`) as the public placements, each name in one place (no top-level copy,
  by "No duplicates"). Recommend yes.
- **D3 The name `compile`.** It collides with `torch.compile` (a compiler, not a loss/optimizer setting). Options:
  keep (Keras users' word; docstring says it is not torch.compile); rename (e.g. `configure`); fold into `fit(loss=,
  optimizer=)`. Recommend keep, taking T2's specs.
- **D4 torch objects.** Should `mojolearn.nn.Sequential` (or the torch adapter) accept real `torch.nn.Linear`/`Conv2d`/
  `ReLU` instances by reading their constructor arguments and weights (no Python forward runs)? Recommend yes in the
  torch adapter only, refusing any class it does not map, in words naming ONNX export.
- **D5 `batch_first=False`.** Refuse in words (today) or accept by one transpose at the model boundary at admission
  (paid once per call, not per element in Python). Recommend refuse now, accept later only if asked.
- **D6 Two convolution bodies.** The standalone `Conv2d`/`BatchNorm2d` classes run the x_cnn image entries
  (`src/x_cnn/nn_cnn_layers.mojo:8-25`), Sequential's layers run `src/autograd/model.mojo`; "One body per operation"
  requires one. Which survives is a measurement question (AGENTS.md "When a removal needs a measurement"); listed so
  the measurement is asked for.

## Part 4: the construction question

### What exists today (the evidence)

- The builder: a generated method per layer, e.g. Python `Sequential.linear(self, units, bias)`
  (`python_capi/mojolearn_capi/_generated_estimators.py:31791`), Go `func (e *Sequential) Linear(units Value, opts
  ...CallOption) (*Sequential, error)` (`go/mojolearn/estimators_generated.go:36612`), R `linear(.model, ...)` for the
  pipe (`r/mojolearn/R/estimators_generated.R:5830`). Each is one C method call whose query is the layer's
  (`nn_sequential.json:30`, `"query": 0`), admitted in core by `sequential_layer_hook`
  (`src/autograd/sequential_admit.mojo:481`), which calls `seq_layer_words` (:591), the ONE admission body of every
  layer.
- Declarations already exist for five layers: `Conv3d`, `ConvTranspose2d`, `ConvTranspose3d`, `Upsample`, `AFNO2D`
  (`src/core/schema/nn_layers.json:8-104`, role "spec", torch's signatures including `in_channels`). Their constructor
  hook `sequential_spec_hook` (:1966) runs `seq_spec_words` (:1903), which calls **the same `seq_layer_words`** with
  the method's name (:1953) and stores the words in the spec. `Sequential.add(spec)` (`sequential_add_hook` :1979)
  copies those words as `SEQ_FORM_SPEC` (:1997). The member then appends both forms through one door: the layer
  methods and `add` both reach `seq_add_form` (`src/sequence/sequential_member.mojo:866-874`), which for a spec calls
  `seq_add_spec` (`src/autograd/sequential_describe.mojo:251`, :373), which appends with `seq_add_record` (:412), the
  function a builder layer's record goes through (:240). Every language gets the spec classes from the schema
  already: Julia `Conv3d(; in_channels, out_channels, kernel_size, ...)`
  (`julia/Mojolearn.jl/src/estimators_generated.jl:6695`).
- So: declarative layer objects that are plain specs (no Python forward, nothing executed in Python) are an existing,
  working form that produces exactly the builder's native representation through the same admission body and the
  same append. What is missing: specs for the other ~100 layers, `Sequential(*specs)` (blocked by `numeric_mode` being
  the first positional, `nn_sequential.json:21`), and the in_channels check when the input is not yet known (refused
  today, `sequential_describe.mojo:396-400`).

### Inferred and explicit sizes

PyTorch has both: `Linear(in_features, out_features)` and `LazyLinear(out_features)` (`torch/nn/modules/linear.py:96,
:293`), `LazyConv2d(out_channels, ...)` (`conv.py:1595`). Our builder's `.linear(128)` IS torch's `LazyLinear(128)`.
So: `Linear(784, 128)` takes `in_features` explicitly and the core checks it against the width the previous layer gives
(the check `seq_add_spec` already makes for `in_channels`, `sequential_describe.mojo:396-402`, moved to model build when
the input is not yet known); the first layer's `in_features` gives the model's input width, so `input_shape` is not
needed; `LazyLinear(128)` and the builder's `linear(128)` infer it. One body, the size argument optional.

### Custom `nn.Module` subclasses

A subclass with a Python `forward` cannot run ("The core is Mojo only"). `Sequential(...)` refuses any element that is
not one of our specs, in words: "TypeError: <Class> has a Python forward, which Mojolearn does not run; export the
model with torch.onnx.export and load it with mojolearn.import_model" (`functions/nn_import_top.json:6`; the ONNX
importer is in verify: `identity.sequence-onnx-import*`). Graph edges that torch users write in `forward` (residuals,
concatenation, branches) are declared containers here (`residual`, `branch`, `concat`, `parallel`,
`residual_block`: `nn_sequential.json:43, :130-:138`), which is warranted.

### Training loops

| Form | Served natively? | C calls per step | Where |
|---|---|---|---|
| `model.fit(X, y, epochs=...)` after `compile(loss, optimizer)` | yes: the whole loop in core | none per step | `nn_sequential.json:497` |
| `loss = model.train_step(x, y)` in a user loop | yes | 1 | `nn_sequential.json:541` |
| `loss, g = model.loss_and_grads(x, y); model.apply_gradients(g)` | yes | 2 | `:565`, `:575` |
| torch's loop `opt.zero_grad(); out = model(x); loss = loss_fn(out, y); loss.backward(); opt.step()` | yes, on the Session tape (`Session.backward`, `zero_grad`, `step`: `nn_session.json:150, :168, :170`) once `model(x)` records onto a session and `parameters()` returns tape handles (T4, T6); Python only orders the calls, nothing of the user's runs in the product | about 5 | T4 + T6 |
| `opt.step(closure)` (LBFGS), `LambdaLR(lambda)`, forward/backward hooks, `autograd.Function` with Python methods, a custom `forward` | refused in words (Python callbacks), naming the native alternative (`Session.custom_op` with captured programs, `nn_session.json:184`; ONNX import) | - | - |

The per-step crossings of the torch-loop form are paid only by callers who choose it; `fit` and `train_step` keep
their fused paths (Care: nothing added inside an existing loop).

### The four options and their costs

- **A. Declarations canonical, builder kept as the additional form.** Cost: specs for every layer (generated from the
  method rows, T1), `Sequential(*specs)`, the deferred in_features check; docs lead with declarations in every
  language. Both forms are documented as equals in all languages, which weakens "one canonical interface" for the
  compiled languages, where a builder is the idiom.
- **B. Builder canonical, declarations the additional form.** Cost: the same code as A; Python docs lead with the
  builder, so a PyTorch user still has to learn `.linear(128)` first. Contradicts the PyTorch reference for Python.
- **C. Declarations only, builder removed.** Cost: T1 plus deleting 107 method rows (`nn_sequential.json:30-:419`)
  and every language's generated builder, rewriting the Sequential verify tests that build by `calls`
  (`nn_sequential.json:10-14`, `verify_lanes.json:148, :222`), the docs, and the compiled-language users' idiom (Go's
  `(*Sequential, error)` chain, R's pipe). Andrew's note: a working builder is not removed merely to resemble PyTorch.
  No strong reason found: the builder is not a second implementation (both forms share `seq_layer_words` and
  `seq_add_form`), so the "No duplicates" rule does not require its removal.
- **D. Both front ends, one representation, ONE canonical documented style per language.** Cost: the code of A (T1),
  plus the generator rule that keeps the two forms one: each layer has ONE schema row (the method row); the generator
  emits the builder method and the declaration class from it, with the same parameter names (the method's
  `out_features` is the class's; the class adds the explicit `in_features`/`in_channels`, which the method and the
  `Lazy*` class infer). Construction cost: one C construct per spec (its words computed once by `seq_layer_words`)
  and one append per layer, at model build; per step, zero: after the append the spec is not read again, the fit and
  `train_step` run the same `SeqDesc` program whichever form built it. No-duplicates is kept: one body
  (`seq_layer_words` + `seq_add_record`), one parameter list per layer (generated), no alias (the class is torch's
  name for the operation, the method is the builder form of the same row: a different way to write it, for a
  different workflow, point 4). Proof that the forms build identical models: a verify test `Sequential.forms` (T1)
  builds the Sequential conformance model (`nn_sequential.json:10-14`: linear 4, relu, linear 1, mse, sgd 0.01) and
  one with conv, batch norm and lstm, once by builder calls and once by declarations, fits both with the same seed and
  requires the same `layers` records, the same `state_dict` and the same model digest (the same bits on every
  column); its fault arm perturbs one word in `seq_spec_words` and must make the digests differ. No such test exists
  today (no verify test builds a model through `add`).

Canonical documented style per language under D (the other form documented once, as "the other way to write it"):
Python: declarations (`import mojolearn.nn as nn; nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128,
10))`); Julia: declarations (Flux's `Chain(Dense(...))` idiom; the keyword constructors exist,
`estimators_generated.jl:6695`); MATLAB: declarations (a layer array, as the Deep Learning Toolbox writes it);
R: the builder through the pipe (`model |> linear(128) |> relu()`, `estimators_generated.R:5830`, the keras-for-R
idiom); C++, Rust, Go, Mojo, Lean and C: the builder (typed method chains with explicit errors, Go
`estimators_generated.go:36612`).

**Recommendation: D.** It is Andrew's preliminary preference, it needs no second implementation (the spec path already
exists and shares the admission body and the append), it costs nothing per step, and it keeps the builder where it is
the idiom; C has no reason strong enough, A and B each make one family of languages read against its idiom.
Lane-sized tasks for it: T1 (forms, generator, verify test and fault arm), then T2 and T4 in that order on
`nn_sequential.json`; T5, T6, T7, T8 in parallel with T1 (disjoint files).

## (e) What could not be determined by reading

- The 78 Session operations marked "not audited" (argument names, broadcasting, promotion, NaN and empty input), and
  dtype promotion in general: which dtype comes back for int, bool and mixed inputs (the schema lists accepted dtypes
  and casts, e.g. `nn_sequential.json:497` fit arrays, but promotion between two tensor inputs is in the op bodies,
  not read).
- NaN/infinity behaviour of the layers and losses during `fit` (propagated, refused or stopped), boundary cases (empty
  batch, one sample with batch norm, ties in max pool and argmax, a zero-variance layer norm row).
- The running-variance (Bessel) factor and momentum convention of Sequential's own `batch_norm*` (the standalone class
  is unbiased, `src/x_cnn/ops.mojo:807`), and the init bounds of `conv3d`, conv transposes, embedding, recurrent and
  attention layers, and of the standalone `Conv2d` (`_conv_init`).
- RMSprop, Adagrad, Adamax, NAdam, Adafactor, LAMB and Lion update formulas (only SGD, Adam and AdamW were traced to
  the contract).
- Whether `Sequential.load_registry` (C-only in the schema, `nn_sequential.json:637`) is meant to be public in Python.
- Whether the two convolution bodies (D6) share an `@always_inline` math body; the module notes do not say.
- Convergence and stopping of `fit` (`n_iter_no_change=0` off by default, `tol=1e-4`): torch has no reference; not
  compared.
