# PyTorch alignment of the neural-network surface (lanes w594 and w595, 2026-12-21)

Part of `docs/plans/REFERENCE_ALIGNMENT_2026-12-21.md`; the rule is AGENTS.md part 2, "The interface hierarchy"
(with Andrew's caveat: more divergence from PyTorch is acceptable if warranted). The table is
`docs/plans/pytorch_alignment_2026-12-21.tsv`: one row per public neural-network name (507 rows), with three separate
verdicts per row (reference correctness, cross-hardware identity, API compatibility), whether a difference is
warranted, the fix, file:line on both sides, and (lane w595) a last column `class`: DEFECT, INTENTIONAL, FORCED, or `-`
for a row that does not differ.

What was read, and nothing else: PyTorch 2.14.1 source (`torch/version.py:4`) under
`~/mojolearn-evidence/verify-models-venv/lib/python3.14/site-packages/torch` (`nn/modules/*.py`, `nn/functional.py`,
`nn/init.py`, `optim/*.py`, `amp/grad_scaler.py`, `autograd/gradcheck.py`; lane w595 also `_torch_docs.py`,
`functional.py`, `fft/__init__.py` and `testing/_internal/common_methods_invocations.py`), never imported; ours at
`lane/w506` = `d9ef419c7d` (w594) and the lane's base `ae17506376` (w595): `src/core/schema/nn_*.json`, `cnn.json`,
`sequence.json`, `functions/nn_*.json`, `functions/neuralops.json`, the verify lanes (`src/core/schema/verify_lanes.d/*.json`),
the generated `src/capi/mojolearn_api.json`, `python_capi/mojolearn_capi/_generated_estimators.py`, and the bodies named
in the rows (w595: `src/autograd/session_op_admit.mojo`, `ops_api.mojo`, `tensor_ops.mojo`, `import_ops.mojo`,
`session_ops_extra*.mojo`, `rules_recurrent.mojo`, `nn_norms.mojo`, `rankn_conv.mojo`, `model.mojo`, `model_blocks.mojo`,
`src/checks/numerics.mojo`, `src/sequence/ops.mojo`, `recurrent.mojo`, `adafactor_update.mojo`, `lamb_core.mojo`,
`src/training/optim_member.mojo`, `src/x_cnn/ops.mojo`, `nn_cnn_layers.mojo`). Paths below are repository paths; `torch/...`
paths are inside the PyTorch tree above. Nothing was compiled, tested or measured. (Lane w595's own slip: one count of the
verify lanes' method names used `awk` in a pipe, read-only, against the lane's limits; everything else was git, rg/grep,
sed and shell loops over them.)

Scope: the nn library units (`tools/ops/capi_units.json:118-134, :181-199`: nnmodels, nnsession, nnlayer, nnscvi, nnrt,
nnseq, nnkern, nntrain). MLPRegressor/MLPClassifier are scikit-learn's and stay with `SKLEARN_ALIGNMENT_2026-12-20.md`;
the language models (lmtok, lmbyte, lmcausal) wait for the Hugging Face audit.

## (a) Summary counts

Every cell is now read: the table has no "not audited", "not read" or "not re-read" cell (227 such cells were filled by
lane w595, and 213 of the 421 "not determined" cells; the 208 left are cross-hardware cells of names whose verify
coverage could not be tied to a lane by name, and are counted below).

| Group (table lines) | rows | identical | differs | no PyTorch reference | DEFECT | INTENTIONAL | FORCED |
|---|---|---|---|---|---|---|---|
| `Sequential`, its methods, UNet, LanguageModel (2-137) | 136 | 50 | 40 | 46 | 4 | 40 | 0 |
| layer, block, optimizer, schedule, generator classes (138-206) | 69 | 19 | 26 | 24 | 5 | 26 | 3 |
| `Session` (autograd tape) and its 246 methods (207-453) | 247 | 64 | 124 | 59 | 15 | 113 | 7 |
| programs, `training.*`, functions, importers, `neuralops.*`, estimators (454-508) | 55 | 0 | 7 | 48 | 0 | 7 | 1 |
| **total** | **507** | **133** | **197** | **177** | **24** | **186** | **11** |

(identical / differs / no reference is the API verdict, column 9; the classes are column 14; 286 rows carry `-`.)

Reference correctness (column 7): 25 rows give another answer than PyTorch for the same call or default (the DEFECT
rows, the initial distributions, the default eps of RMSNorm and Adafactor's former reading); none is "not determined"
now. Cross-hardware identity (column 8): 246 rows are in verify by a named verify test (the Session's tape ops through
`identity.light.tape_*`, `identity.ops-*`, `identity.composed.*` and `identity.session-options.*` lanes); **49 names have
no verify test**, among them 37 Session operations, most of the tensor-op library (`autograd/tensor_ops.mojo`: einsum, stack,
slice, index_select, roll, tile, repeat, repeat_interleave, tril, triu, masked_fill, clamp, logical_xor, one_hot, min,
argmin, var, std, sort, argsort, cumprod, cummax, cummin, scatter, neg, square, rsqrt, outer, arange, eye, randn_like and
the fftn / ifftn / rfftn / irfftn / fft2 / ifft2 transforms) and `Session.optimizer_state_dict`; **no neural-network name
has a fault arm in verify** (`src/core/sabotage/` holds 214 patches, none on a layer, loss, Session operation or optimizer
formula); the optimizer formulas have sabotage defines only inside the native Mojo checks
(`src/training/checks/optimizer_check.mojo`, `optimizer_fixture.mojo`: `OPT_SAB_EPS_INSIDE_SQRT`, `OPT_SAB_MHAT_FORM`,
`OPT_SAB_NESTEROV_ORDER`, `OPT_SAB_ADAMW_AS_ADAM`, ...) and a few Session ops carry compile-time sabotage switches
(`autograd/session_ops_extra.mojo:270-271`, `SOX_SABOTAGE_LSE_SETTLE`).

Two readings of lane w594 are corrected by w595: `Adafactor`'s `eps` default IS torch's `(None, 1e-3)` (the C default
`None` is Python's `(None, 1e-3)`, `src/core/schema/nn_optim.json:349` `default_python`;
`src/training/optim_member.mojo:946-948` sets eps0 to float32's machine epsilon and eps1 to 1e-3), and
`Session.batch_norm` takes torch's flat arguments (`nn_session.json:262`), not grouped pairs.

### The three classes (lane w595)

- **DEFECT**: a wrong or silently useless result. In this audit that means: wrong mathematics, a result the caller cannot
  use (an optimizer stepping copies), or a call that is valid in PyTorch, is accepted here, and returns another answer
  through another meaning of the same argument, default, layout or shape, with no error. The plan's order of the fixes
  already counts the transposed weights, the cross-entropy weighting, accumulation, the schedules and the positional
  arguments as such.
- **INTENTIONAL DIFFERENCE**: mathematically legitimate, to document or to align: another default value of a numeric
  option (Glorot initialisation, `RMSNorm`'s eps), another representation (float 0/1 for bool, a trailing axis of 2 for
  complex values, handles for tensors), a missing optional argument, another name, and a loud refusal of an input torch
  accepts (empty tensors, number bounds of `clamp`, `batch_first=False`).
- **FORCED**: by our guarantees: float32 computation, a fixed reduction or scan order (the same bits on every vendor),
  seeded counter-based random streams, deterministic duplicates in scatters, float32 finite-difference tolerances.

### The Session's tensors, read once (lane w595)

These hold for every Session row and are written once here instead of in each:

- A session tensor holds float32 values or int32 ids (`Session.ids`). Every float input (float64, float16, bfloat16) and
  every integer array given to `tensor` is stored as float32, cast once at admission
  (`src/autograd/session_op_admit.mojo:549-577`); results are float32: comparisons and logical operations give 0.0 / 1.0
  where torch gives bool, `argmax` / `argmin` give float positions (exact below 2^24) unless `int32=True`, `one_hot` gives
  float32 where torch gives int64. FORCED for float64 inputs (the identity contract is float32); INTENTIONAL for bool and
  int64 results (no bool tensors).
- A host array of rank 1 becomes an (n, 1) column, a scalar (1, 1) (`session_op_admit.mojo:537-541`), while the session
  itself can hold rank-1 shapes (`Session.full`, `ops_api.mojo:2154`; `tensor_ops.mojo:104-114` gives (1, n)). This is
  DEFECT D3 below.
- An empty array is refused (`session_op_admit.mojo:546-547`), and no operation returns an empty tensor (`slice`, `arange`
  raise): INTENTIONAL (documented refusal).
- Broadcasting is NumPy's, as torch's: two matrices broadcast row or column vectors of length 1 (`autograd/tape.mojo:1530-1535`),
  other ranks through `rankn_binary` (`ops_api.mojo:3619-3631`).
- Every element body flushes subnormal results to zero (`autograd/import_ops.mojo:19-26`, `ftz`), where torch keeps
  subnormals: FORCED; the transcendental bodies are pinned float32 functions within about 1 ulp of torch's vendor
  libraries; special values follow IEEE as torch (`checks/numerics.mojo:366-375` exp, `:412-426` log).
- NaN: minimum / maximum / max / min / clamp propagate it, argmax / argmin / topk / sort rank it above +inf, max pools let
  it win, as torch (`import_ops.mojo:222-232`, `session_ops_extra_ops.mojo:12-20, :80-90`, `x_cnn/ops.mojo:16`).
- Ties go to the lowest index (argmax, argmin, topk, max pool, sort is stable), which torch documents for argmax and
  max pool and leaves unspecified for topk and sort (a valid answer to both).

## (b) The differences, ranked by class

DEFECTS first, ranked by reference correctness, then by how badly they break "change the import, keep the workflow";
then the intentional differences; then the forced ones. Each line: ours / torch. NEW marks a defect lane w595 found.

### DEFECTS (24 rows, 15 items; 8 items, 12 rows, NEW from lane w595)

1. **`Sequential.parameters()` / `named_parameters()` return COPIES** (`src/sequence/sequential_member.mojo:2284`); the
   standalone optimizers update the arrays they are given in place (`nn_optim.json:21`), so
   `opt = Adam(model.parameters()); opt.step(grads)` changes nothing in the model and raises nothing. Order 1.
2. **`Session.linear(x, weight, bias)` takes the weight as (in, out)**, the transpose of `F.linear`; a square torch weight
   is accepted and gives a wrong answer (`nn_session.json:119` / `torch/nn/functional.py:2382`). Our own
   `training.linear_forward` takes torch's layout (`functions/nn_training.json:15`). Order 2.
3. NEW **`Session.multihead_attention` reads `in_proj_weight` as (E, 3E) and `out_proj_weight` (E, E) in the (in, out)
   layout**, the transpose of torch's (3E, E) and (E, E): a torch module's square `out_proj.weight` is accepted and read
   transposed (`nn_session.json:267` / `torch/nn/functional.py:6664`). Order 2, with linear.
4. **`Session.cross_entropy(weight=)` is ONE VALUE PER POSITION**; torch's `weight` is per class, which ours calls
   `class_weight`; `ignore_index` defaults to None where torch's is -100 (`nn_session.json:146` /
   `torch/nn/functional.py:3478`). Order 3.
5. **`Session.backward(loss, accumulate=False)` replaces stored gradients**; torch's `backward` always accumulates into
   `.grad` (`nn_session.json:150`). Order 4.
6. **`ConstantLR` is a warmup-then-constant rate** (`nn_schedule.json:116, :120`); torch's multiplies the rate by
   `factor` for `total_iters` steps (`torch/optim/lr_scheduler.py:773, :806`). Order 5.
7. **`OneCycleLR` does not cycle momentum**; torch cycles it by default (`nn_schedule.json:74, :78` /
   `torch/optim/lr_scheduler.py:2389`). Order 5.
8. **Positional arguments with another meaning**: `MaxPool2d` / `MaxPool1d` positional 5 is `ceil_mode` where torch has
   `return_indices` (`nn_cnn_layers.json:133, :211` / `torch/nn/modules/pooling.py:55`); `Sequential.conv2d` / `conv1d`
   positional 5 is `bias` where `LazyConv2d` has `dilation` (`nn_sequential.json:50, :63` / `torch/nn/modules/conv.py:1595`);
   `Embedding.from_pretrained(E, True)` binds `padding_idx=True` (`nn_graph_layers.json:186` /
   `torch/nn/modules/sparse.py:214`). Order 5.
9. NEW **`Session.lstm` / `gru` / `rnn`: no gradient reaches `h_0` or `c_0`, and LSTM's `c_n` is a constant copy**
   (`src/autograd/ops_api.mojo:2933-2936`; `rules_recurrent.mojo:946-951`); torch differentiates both, so a learned initial
   state, or a loss that uses `c_n`, trains with missing gradient terms and no error (`nn_session.json:130-132`).
10. NEW **`Session.tensor` turns a 1-D array into an (n, 1) column, and `Session.arange` returns an (n, 1) column**
    (`session_op_admit.mojo:539-540`; `autograd/tensor_ops.mojo:985-1001`); torch's (n,) broadcasts as a row, so
    `s.add(s.tensor(W), s.tensor(b))` with W (n, n) adds b down the columns where torch adds it across them, with no
    error (`torch/_torch_docs.py:9583, :9680`).
11. NEW **`Session.argmax` / `argmin` default to `axis=-1`**; torch's `dim=None` returns the index into the flattened
    input: `s.argmax(x)` of an (m, n) x gives m row positions, `torch.argmax(x)` one index (`nn_session.json:113, :223` /
    `torch/_torch_docs.py:7107, :7795`).
12. NEW **`Session.pad` takes pads in ONNX's order** (every axis's before count from the first axis, then the afters;
    `nn_session.json:114`, `import_api.mojo:442-443`); torch lists (before, after) pairs from the last axis: a torch tuple of
    2 x rank entries is accepted and pads other axes (`F.pad(x, (1, 1, 2, 2))` of a 2-D x) (`torch/nn/functional.py:5761`).
13. NEW **`Session.take(x, indices)` gathers slices along axis 0**; `torch.take` reads the input flat
    (`nn_session.json:77` / `torch/_torch_docs.py:11735`): rows where torch returns elements.
14. NEW **`Session.flatten(x)` defaults to `start=1`**; `torch.flatten`'s `start_dim` is 0: (N, C L) where torch gives
    (N C L,) (`nn_session.json:67` / `torch/_torch_docs.py:4745`).
15. NEW **`Session.equal(a, b)` is elementwise** and returns a tensor handle; `torch.equal` returns one bool, so a
    migrated `if s.equal(a, b):` is always taken (`nn_session.json:103` / `torch/_torch_docs.py:4242`).

### INTENTIONAL DIFFERENCES (186 rows), ranked

Different answers by a legitimate default (to align or document):

1. Default initialisation: `Sequential` linear and conv layers draw Glorot uniform `sqrt(6/(in+out))` for weight and bias
   (`src/autograd/model.mojo:1088-1122`); torch draws U(+-1/sqrt(fan_in)) (`torch/nn/modules/linear.py:117-128`).
   `Sequential.embedding` draws Glorot `sqrt(6/(V+D))` (`model_blocks.mojo:811-812`) where torch's Embedding draws
   N(0, 1); Sequential's attention block draws Glorot per projection (`model_blocks.mojo:813-819`). Already torch's: conv3d,
   the transposed convolutions, the recurrent layers, the standalone `Conv2d`, `MultiheadAttention` block
   (`nn_conv3d_layers.mojo:17-18`, `nn_conv_blocks.mojo:253-263`, `model_blocks.mojo:821-829`,
   `x_cnn/nn_cnn_layers.mojo:300-311`, `nn_attention.mojo:233-240`). Only the distribution can follow torch.
2. `Generator.kaiming_uniform(a=None)` means `a = sqrt(5)` (bound 1/sqrt(fan_in)) where `torch.nn.init.kaiming_uniform_`
   defaults to `a=0` (bound sqrt(6/fan_in), 2.45 times wider) (`nn_generator.json:46` / `torch/nn/init.py:554`).
3. `Session.hard_sigmoid` uses ONNX's default slope 0.2 (`nn_session.json:87`); torch's `hardsigmoid` is 1/6
   (`torch/nn/functional.py:2360`; our Sequential `hardsigmoid` already uses 1/6).
4. `Sequential.rms_norm` / `Session.rms_norm` / `training.rms_norm_forward` eps 1e-6 vs torch's float32 epsilon.
5. `Session.attention` gives a row of zeros for a query whose every key is masked, torch's NaN (`nn_session.json:175`).
6. `Session.logsumexp` gives a zero gradient on a settled (infinite) row, torch's NaN; `Session.var` / `std` refuse
   N <= correction where torch returns inf / NaN; `RMSprop(centered=True)` clamps a rounded-negative variance to 0 where
   torch's sqrt gives NaN (`sequence/ops.mojo:1018-1024` / `torch/optim/rmsprop.py:323`).
7. `clip_grad_norm_(error_if_nonfinite=True)` raises on a non-finite norm; torch's default False returns it and clips
   (`functions/nn_training_top.json:20` / `torch/nn/utils/clip_grad.py:189`).
8. `Sequential.state_dict()` names: batch norm has no `num_batches_tracked`, recurrent tensors `.weight_ih` (torch:
   `.weight_ih_l0`), attention `.q_weight` (`model_blocks.mojo:697-725`); `state_dict()` raises before fit.

Code that migrates and is refused or differs loudly (to align):

9. `batch_first` defaults to True on `multihead_attention`, `transformer_encoder_layer`, `transformer_decoder_layer`
   (`nn_sequential.json:325, :341, :353`), False refused; a Sequential's X is samples-first by `fit`'s contract, so no batch
   is misread. Decided: both served, torch's default.
10. `Sequential(nn_layer, ...)` refused: the first positional is `numeric_mode` (`nn_sequential.json:21`); builder
    arguments `units`, `dropout(p)` without default, no `normalized_shape`, `start_dim`, `beta/threshold`, pool options,
    `nonlinearity`, `bias`, `dim` (rows of the table); `Sequential.forward` has no `eval()`.
11. `Adam`/`AdamW` positional 6 is `lr_schedule` (refused: "lr_schedule must be a built-in schedule or None",
    `nn_optim.json:27`); Mojolearn parameters positional before torch's keyword-only ones; `decoupled_weight_decay` missing
    on Adam; `maximize` missing on RMSprop, Adagrad, Adamax.
12. Schedules take a base rate, not an optimizer (`nn_schedule.json:12`); optimizer `step(grads)` / `zero_grad(grads)`
    take the gradients (warranted for arrays; the Session form keeps torch's loop).
13. Session names and keywords: NumPy's `axis` / `keepdims` (default keeps 2-D results) for torch's `dim` / `keepdim`
    (sum, mean, max, min, any, all, var, std, softmax, sort, topk, gather, stack, logsumexp, cumsum, cumprod); `a`, `b` for
    `input`, `other`; `hard_sigmoid` / `hard_swish` for `hardsigmoid` / `hardswish`; `mse` / `mae` / `huber` for the
    `*_loss` names; `alpha` for `negative_slope`; `permutation` for `randperm`; `concat` for `cat`; `max` / `min` / `cummax`
    / `cummin` return values only (torch: values and indices).
14. Session refusals of torch-valid calls: `squeeze` of a non-unit axis raises (torch: unchanged); `expand` with -1;
    `clamp` with number bounds and `clip` with min > max; `conv1d` / `conv3d` `padding='same'` with an odd total pad;
    `repeat_interleave` with a counts tensor or `dim=None`; `logsumexp` over a tuple of dims; `batch_norm` /
    `group_norm` / `instance_norm` weight without bias and `momentum=None`; `ctc_loss` with 1-D concatenated targets;
    `fftn` over more than three axes; `matmul` with a 1-D operand; `round(decimals=)`, `div(rounding_mode=)`,
    `add(alpha=)`, `softplus(beta, threshold)`; `scatter_reduce` gradients of prod / amax / amin; `layer_norm` /
    `rms_norm` / `embedding` / `attention` / `huber` with torch's positional order.
15. Representation: comparisons, logical ops, `masked_fill`'s mask, `one_hot` in float 0/1; fft results as a trailing
    axis of 2; `optimizer_state_dict` buffers as session handles plus an `'epoch'` key; Session operations on handles, not
    Tensor objects.
16. Duplicates (AGENTS.md "No duplicates"): three spellings of every optimizer (class, `compile(optimizer='adam')`,
    `Session.optimizer(kind=)`) and schedule; `Session.clip`/`clamp`, `bce_with_logits`/`binary_cross_entropy_with_logits`,
    `pow`/`pow_scalar`, `optimizer_state`/`optimizer_state_dict` (and the load pair), `gather_rows`/`index_select`;
    `Sequential.save_checkpoint`/`export`, `from_checkpoint`/`load`, `upsample`/`upsample3d`,
    `global_max_pool`/`adaptive_max_pool(1)`; `ParamGroup(betas=, beta1=, beta2=)`; `Sequential.add('relu')`;
    `importers.onnx.read(binding)` accepted and ignored. Wording (lowest): the SGD/Adam refusal of `differentiable=` says
    "there is no autograd in this library" (`nn_optim.json:36`, `:158`), which is false.

The update formulas agree with torch term by term where they were read (w594: SGD, Adam, AdamW; w595: RMSprop, Adagrad,
Adamax, NAdam, Adafactor): RMSprop `sequence/ops.mojo:1007-1033` / `torch/optim/rmsprop.py:302-339`; Adagrad
`ops.mojo:1099-1107`, `recurrent.mojo:544-545` / `adagrad.py:400-425`; Adamax `ops.mojo:1071-1082` (torch's two-branch
`lerp`, `ops.mojo:945-952`) / `adamax.py:252-300`; NAdam `ops.mojo:1083-1098`, `recurrent.mojo:524-543` / `nadam.py:336-380`;
Adafactor `adafactor_update.mojo:84-147` / `_adafactor.py:372-420`. LAMB (timm's form) and Lion (the paper's form) have no
PyTorch reference and their code references (timm, lion-pytorch) are not on this machine: they were read against their
documented formulas only (`lamb_core.mojo:4-10`; `ops.mojo:1056-1070`). BatchNorm's running variance is unbiased, as
torch, for the standalone class and for every Sequential and Session batch norm (`rankn_conv.mojo:476-521` runs
`x_cnn/ops.mojo:805-812`); training with one value per channel is refused as torch raises.

### FORCED (11 rows)

Masks and draws from our counter-based streams (`Dropout2d`, `Generator`, `Generator.dropout`, `Session.randn_like`);
fixed fold and scan orders (`Session.cumsum`'s leaves of 64, `cumprod`'s log-step tree, `einsum` left to right,
`scatter` / `scatter_add` / `scatter_reduce` folding duplicates in row-major order where torch's GPU order is undefined);
`gradcheck`'s float32 eps 5e-3 and rtol 1e-2. Expected size against torch: a few ulp (sums, scans past 64 terms, about
sqrt(L) ulp), about t ulp in the bias corrections of Adamax / NAdam (float32 running powers, `recurrent.mojo:516-521`),
about 1e-6 relative for float32 matrix products and FFTs, more for ill-conditioned reductions.

## (c) Lane-sized fix tasks

Decisions now made (`REFERENCE_ALIGNMENT_2026-12-21.md`, "Decisions"): construction option D (declarations and the
builder, one native representation, one canonical style per language); the modules `mojolearn.nn`, `mojolearn.nn.functional`,
`mojolearn.nn.init`, `mojolearn.optim`; `compile` renamed `configure`; real `torch.nn` objects only in the whole-model
adapter; `batch_first` both served with torch's default; both convolution bodies kept until measured. The order is the
plan's "Order of the fixes": 1 parameters, 2 transposed weights, 3 cross-entropy, 4 accumulation, 5 schedules and
positional arguments; this audit adds 6, the new Session defects.

**No two tasks share a file.** Where one file carries fixes of several orders (the Sequential schema, the Session schema),
those fixes are the ordered steps of ONE task, done by consecutive lanes in the order given, never side by side. Every
changed behaviour gets a verify test at the C interface and a fault arm in `src/core/sabotage/` (after lane w597's table:
"Native fault tests are reconciled with verify coverage BEFORE any fault arm is added"). References are pinned offline
(PyTorch 2.14.1, CPU, float32, `torch.use_deterministic_algorithms(True)`) by the orchestrator, never in a test; bits
change on every column together where stated; every changed default and name goes into the migration guide (task M).

- **Task S, the Sequential surface (steps S1-S6, one lane after another).** Files, owned by S only:
  `src/core/schema/nn_sequential.json`, `src/core/schema/nn_layers.json`, `src/sequence/sequential_member.mojo`,
  `src/sequence/seq_wide.mojo`, `src/autograd/sequential_admit.mojo`, `src/autograd/sequential_describe.mojo`,
  `src/autograd/sequential_compile_admit.mojo`, `src/autograd/model.mojo`, `src/autograd/model_blocks.mojo`,
  `src/autograd/weight_import.mojo`, `tools/ops/gen_member_schema.py`, `tools/ops/adapter_templates/python_template.py`.
  Units: nnlayer, nnseq.
  - S1 (order 1, F1) `parameters()` / `named_parameters()` return handles the model owns, which `mojolearn.optim`'s
    optimizers step in place (or, until that is served, refuse a standalone optimizer in words naming `configure` /
    `train_step`) (`sequential_member.mojo:2284`, `nn_sequential.json:643, :646`). Verify: new
    `Sequential.parameters-live` (Adam over `parameters()` changes `predict`); fault arm: return copies again. Fixture: none
    (behaviour).
  - S2 (order 3, F3 for configure) `configure`'s cross entropy: `ignore_index=-100` and the per-class `weight`
    (`sequential_compile_admit.mojo:155`). Verify: the cross-entropy arms through `configure`; fault arm: ignore_index None.
  - S3 (order 5, F5) `conv2d` / `conv1d` take torch's positional order (dilation fifth); Mojolearn parameters keyword-only.
    Verify: positional-call cases; fault arm: the old order. Fixture: none (signatures).
  - S4 (T1 declarations, option D) specs generated from the method rows for every layer, `Sequential(*specs,
    numeric_mode=None, input_shape=None, device=None)`, `append`, `__len__`, `__getitem__`, `mojolearn.nn` placement,
    `out_features`, `Dropout(p=0.5)`, `batch_first` both served with default False (one transpose at the model boundary,
    paid once per call), a Python `nn.Module` refused naming ONNX export, the deferred `in_features` check
    (`sequential_describe.mojo:396-400`). Verify: `Sequential.forms` (Part 4); fault arm: one spec word dropped in
    `seq_spec_words`. Fixture: torch's `repr` argument names (docs).
  - S5 (T3 initialisation, bits change) torch's bounds U(+-1/sqrt(fan_in)) for linear and conv weight and bias
    (`model.mojo:1088-1122`, `seq_wide.mojo:5439`), N(0, 1) for embedding and xavier / kaiming for attention as torch
    (`model_blocks.mojo:811-819`). Verify: re-record the Sequential tests; new test of the bounds and first two moments;
    fault arm: the Glorot bound restored. Fixture: the bound formulas (`torch/nn/modules/linear.py:117`, `conv.py:182`,
    `sparse.py:167`, `activation.py` MultiheadAttention `_reset_parameters`).
  - S6 (T2 + T4) `configure` (the rename) taking the loss, optimizer and scheduler specs, the string tables removed (no
    duplicates); loss classes in `mojolearn.nn`; model state: torch's key names (`weight_ih_l0`, `_reverse`,
    `num_batches_tracked`, `in_proj_weight`), initialisation at build, `train()` / `eval()`, `load_state_dict(state_dict,
    strict=True)` returning `(missing_keys, unexpected_keys)`, one `save` / `load` pair (tombstones for `save_checkpoint`,
    `export`, `from_checkpoint`, `upsample3d`, `global_max_pool`). Verify: one test per loss with reduction none / sum /
    mean; state_dict key list of a model with linear, batch_norm, lstm, attention; fault arms: one loss's reduction, one
    renamed key. Fixtures: torch loss values and gradients on a 6 x 4 batch; torch's `state_dict().keys()` and shapes.
    - 2026-12-23, lane w677 (model state, code only, nothing run): state_dict in PyTorch's keys, order and shapes
      (module index per added layer, `weight_ih_l<k>[_reverse]`, `num_batches_tracked`, MultiheadAttention's
      in_proj / in_proj_bias / out_proj order and q/k/v_proj_weight with kdim, transformer layers' submodule names),
      state_dict before a fit (input size known), load_state_dict(state_dict, strict=True, assign=False) answering
      (missing_keys, unexpected_keys) in PyTorch's words; train() / eval() were lane w640's. STILL OPEN in S6: the
      one save / load pair (save_checkpoint + export into one save, from_checkpoint into load) and upsample3d into
      upsample (`global_max_pool` is graph pooling over nodes, another answer than adaptive_max_pool: no duplicate).
    - 2026-12-23, audit lane w677a (code only, nothing run): num_batches_tracked counts loss_and_grads' forward and
      not apply_gradients' step (one counter word a model); a safetensors file's count read; checkpoints store each
      record's module index and count (record version 6; the loaded indices were guessed); the bound optimizer steps
      parameters() only, in its order; the verify round trips load by name; the key order judged as text (new
      .key-order); the save / load pair and upsample3d written as tasks with their call sites
      (`OPEN_WORK_0.9.2.md` B.1 S6 a, b), global_max_pool's reason in `NO_DUPLICATES_2026-12-20.md` N19.
  - S7 (the table's "T5 Tensor wrapper" of the Session rows) the Python adapter's Tensor-like object over session handles
    (`tools/ops/adapter_templates/python_template.py`): methods and operators (`+`, `@`, `__getitem__`, `.shape`,
    `.numpy()`, `.item()`, `.grad`, `.backward()`) each one call of the same C functions, no second implementation.
    Verify: the Python forms test (`tools/ops/adapter_forms.sh`); no core change.

Fix ids used in the table: F1 = S1; F2 = N1; F3 = N2 and S2; F4 = N3; F5 = S3, N4, O and L; F6 = N5; T1 = S4; T2 and
T4 = S6; T3 = S5; T5 = task O for the optimizer and schedule rows and S7 for the Session rows' Tensor wrapper; T6 = N6;
T7 = task I; T8 = task L; T10 = task U.
- **Task N, the Session surface (steps N1-N6, one lane after another).** Files, owned by N only:
  `src/core/schema/nn_session.json`, `src/core/schema/functions/nn_training_top.json`,
  `src/core/schema/functions/nn_training.json`, `src/autograd/session_member.mojo`, `src/autograd/session_op_admit.mojo`,
  `src/autograd/session_loss_options.mojo`, `src/autograd/session_ops_rest.mojo`, `src/autograd/tensor_ops.mojo`,
  `src/autograd/ops_api.mojo`, `src/autograd/rules_recurrent.mojo`. Units: nnsession, nnrt. Every new or changed argument is
  read once per call at admission (Care); no element loop changes except where a step says so.
  - N1 (order 2, F2) torch's (out, in) weight layout for `Session.linear` and torch's `in_proj_weight` (3E, E) /
    `out_proj_weight` (E, E) for `multihead_attention` (the weight read transposed inside the existing GEMM call, no copy
    per call). Verify: linear with a square weight; MHA from a torch module's weights; fault arm: the weight transposed.
    Fixtures: `F.linear` and `F.multi_head_attention_forward` outputs and gradients on fixed 4 x 4 / E = 8 inputs.
  - N2 (order 3, F3) one cross-entropy body and meaning for `Session.cross_entropy` and the top-level `cross_entropy`:
    `weight` per class, `ignore_index=-100`, the per-position weight under its own name; torch's names (input, target).
    Verify: `identity.cross-entropy-arms.*` extended (class weights, -100 labels); fault arm: the class weight applied per
    position. Fixture: `F.cross_entropy` with weight, ignore_index and label_smoothing.
  - N3 (order 4, F4) `backward` accumulates by default, `zero_grad(set_to_none=True)` clears (bits of single-step code
    unchanged). Verify: `identity.composed.grad-accum-masked.*` extended: two backward calls without zero_grad equal the
    summed gradient; fault arm: replace instead of add. Fixture: none (an identity against our own single backward).
  - N4 (order 5, F5) Session positional orders and defaults as torch: `embedding(input, weight)`, `layer_norm(input,
    normalized_shape, ...)`, `rms_norm(input, normalized_shape, weight=None, eps=None)`, `attention(query, key, value,
    attn_mask, dropout_p, is_causal, scale, enable_gqa)`, `huber_loss(input, target, reduction, delta)`,
    `clip_grad_norm_(error_if_nonfinite=False)`, `training.embedding_forward(input, weight)`. Verify: positional-call cases;
    fault arm: the old order of `embedding`.
  - N5 (order 6, the NEW defects 9-15 of (b)) the 1-D shape of `tensor` and `arange` (rank-1 arrays keep (n,)); `argmax` / `argmin`
    `dim=None` flat; `take` flat (the axis form is `index_select`, the old path deleted with its tombstone); `flatten`
    `start_dim=0`; `eq` elementwise and `equal` -> bool; `pad` with torch's pairs from the last axis (converted to the
    importer's words once at admission, `import_api.mojo` unchanged); gradients to `h_0` / `c_0` and from `c_n` in
    `lstm` / `gru` / `rnn` (the scan's adjoint, `rules_recurrent.mojo:940-952`; or a refusal in words until then).
    Bits change for the recurrent gradients only. Verify: one case per item (a square broadcast of a 1-D bias; argmax of a
    matrix; take; flatten; equal; pad (1, 1, 2, 2); a loss on c_n with a learned h_0); fault arm per item: the old default.
    Fixtures: torch outputs of each call; for the recurrent item `torch.nn.LSTM` gradients of h_0, c_0 on a 3-step,
    batch 2, hidden 4 case.
  - N6 (T6 rest) `dim` / `keepdim` (axis accepted as the NumPy alias of one mechanism), the names of row 13 of the
    intentional list, the duplicates removed (one `clamp`, one `pow`, `optimizer_state_dict` only, `index_select` only,
    `binary_cross_entropy_with_logits` only), the refusals of row 14 served where cheap or kept in words, and
    `mojolearn.nn.functional` placement of the functional forms. Verify: the light tape lanes renamed; fault arm: none new
    (names).
- **Task O, optimizers and schedules (order 5, F5 + T5).** Files: `src/core/schema/nn_optim.json`,
  `src/core/schema/nn_schedule.json`, `src/training/optim_member.mojo`, `src/training/schedule_member.mojo`,
  `src/training/optim_schema.mojo`. Units: nnsession, nntrain. `ConstantLR` with torch's meaning (configure's
  'constant_factor' body) and the warmup form under its Hugging Face name; `OneCycleLR` momentum cycling
  (`cycle_momentum=True, base_momentum=0.85, max_momentum=0.95`); schedules taking the optimizer
  (`StepLR(optimizer, step_size, gamma, last_epoch)`); torch's positional order (`amsgrad` sixth; `lr_schedule`,
  `accumulation_steps`, `resident`, `numeric_mode` keyword-only and last); Adam `decoupled_weight_decay` (the AdamW body);
  `maximize` on RMSprop, Adagrad, Adamax; state_dict in torch's `{'state', 'param_groups'}` form; the `differentiable=`
  refusal words corrected; `mojolearn.optim` placement. Verify: the `optim-*` tests extended; fault arms in verify for the
  existing `OPT_SAB_*` defines (after w597). Fixtures: torch trajectories, 20 steps, single-tensor path (`foreach=False`),
  for every schedule.
- **Task L, layer classes (order 5, F5).** Files: `src/core/schema/nn_cnn_layers.json`,
  `src/core/schema/nn_graph_layers.json`, `src/x_cnn/nn_cnn_admit.mojo`. Unit: nnlayer. MaxPool order with
  `return_indices`, `count_include_pad` off MaxPool, `Embedding.from_pretrained(freeze=True)`, Mojolearn parameters
  keyword-only, adaptive pools' `output_size` required. Verify: positional-call cases; fault arm: the old order. Fixture:
  none (signatures). The two convolution bodies (standalone `Conv2d`, Sequential's) both stay until the measurement Andrew
  asks for decides (D6).
- **Task I, `mojolearn.nn.init` (T7).** Files: `src/core/schema/nn_generator.json`, `src/training/generator_member.mojo`.
  Unit: nnsession. `kaiming_uniform_(array, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None)` and the
  others, in place on the existing draw bodies, torch's defaults (a=0). Verify: bounds and moments; fault arm: fan_out for
  fan_in, a = sqrt 5 for 0.
- **Task V1, training behaviour against pinned fixtures (new; after S1, N1-N3, O; after w597).** Files (new):
  `src/core/schema/verify_lanes.d/nn_training_fixtures.json`, `tests/native/fixtures/torch_training/*.json`,
  `src/core/sabotage/nn_train_*.patch`. Small models (a 4-8-1 MLP with tanh, a conv 1x4x4 -> 2 channels, an LSTM of
  hidden 4 over 3 steps), each trained 10 steps under each optimizer (SGD with momentum and Nesterov, Adam, AdamW,
  RMSprop centered and plain, Adagrad, Adamax, NAdam, Adafactor) and each schedule; the loss per step and the final weights
  pinned from PyTorch, judged in verify at a float32 tolerance stated per case (bits are ours; torch's rounding differs),
  with one fault arm per optimizer formula (the existing `OPT_SAB_*` defines as verify arms). LAMB and Lion get our own
  recorded trajectories (no torch reference).
- **Task V2, verify tests for the 37 Session operations no verify test names (new; after w597).** File (new):
  `src/core/schema/verify_lanes.d/session_tensor_ops.json`, its fault arms under `src/core/sabotage/`. One small case
  per operation of (a) above, with the tie, NaN and order rules stated there; fixtures from torch on the same inputs.
- **Task U, UNet verify test (T10).** File: a new `src/core/schema/verify_lanes.d/nn_unet.json` and its fault arm.
- **Task M, documentation and migration guide.** Files: a new `docs-site/user_guide/migration-0.9.2.md` (renamed
  functions, moved modules, changed defaults of every task above) and the docstring text of each intentional difference,
  which each owning task writes in its own schema rows (the docs are generated from the schema; Task M writes no schema
  file). The intentional differences to document, per name: the Session's float32 values and ids, the 0/1 results of
  comparisons, logical ops and `one_hot`, the trailing axis of 2 of the fft results, the empty-tensor refusal, ftz, the
  fully masked attention row of zeros, `logsumexp`'s gradient on settled rows, `var` / `std` refusing N <= correction,
  RMSprop's clamp of a negative centered variance, the always-stable sort and lowest-index ties, the deterministic
  duplicate rule of the scatters, `gradcheck`'s float32 tolerances, the seeded streams of dropout and the draws,
  Glorot or torch initialisation as served after S5, `batch_first`, `clip_grad_norm_`'s default after N4, and the
  handles of `optimizer_state_dict`.

## (d) Interface decisions

Decided by Andrew (2026-12-21; `REFERENCE_ALIGNMENT_2026-12-21.md`): D1 construction option D; D2 `nn`, `nn.functional`,
`nn.init`, `optim`; D3 `compile` renamed `configure`; D4 real `torch.nn` layer objects only within the whole-model adapter;
D5 `batch_first` both served, torch's default; D6 both convolution bodies measured before either is removed.

Still for Andrew (each changes a public interface, which AGENTS.md lists for him before it is done):

- **D7 The new Session defects of task N5** (1-D shapes, `argmax(dim=None)`, flat `take`, `flatten(start_dim=0)`,
  `equal` -> bool, torch's `pad` order, recurrent gradients). Options: fix all as torch (recommended: each is a silent
  answer change for migrated code); or keep and document. Recommendation: fix all.
- **D8 `Session.hard_sigmoid`'s ONNX slope.** Options: rename to `hardsigmoid` with torch's 1/6 and drop the ONNX form
  from the public surface (recommended; the importer keeps its own lowering); or keep both names.
- **D9 Torch's NaN answers where ours are finite or refused** (fully masked attention rows, `logsumexp`'s gradient on
  infinite rows, `var` with N <= correction, centered RMSprop's negative variance). Options: follow torch; keep ours and
  document. Recommendation: keep ours and document (each avoids a NaN that would poison training) except `var`, which
  should return torch's inf / NaN rather than refuse.

## Part 4: the construction question (decided: option D)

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
`residual_block`: `nn_sequential.json:43, :130-:138`), which is warranted. Real `torch.nn` layer objects are read only
by the whole-model adapter (decision D4).

### Training loops

| Form | Served natively? | C calls per step | Where |
|---|---|---|---|
| `model.fit(X, y, epochs=...)` after `configure(loss, optimizer)` | yes: the whole loop in core | none per step | `nn_sequential.json:497` |
| `loss = model.train_step(x, y)` in a user loop | yes | 1 | `nn_sequential.json:541` |
| `loss, g = model.loss_and_grads(x, y); model.apply_gradients(g)` | yes | 2 | `:565`, `:575` |
| torch's loop `opt.zero_grad(); out = model(x); loss = loss_fn(out, y); loss.backward(); opt.step()` | yes, on the Session tape (`Session.backward`, `zero_grad`, `step`: `nn_session.json:150, :168, :170`) once `model(x)` records onto a session and `parameters()` returns tape handles (S1, N3); Python only orders the calls, nothing of the user's runs in the product | about 5 | S1 + N3 |
| `opt.step(closure)` (LBFGS), `LambdaLR(lambda)`, forward/backward hooks, `autograd.Function` with Python methods, a custom `forward` | refused in words (Python callbacks), naming the native alternative (`Session.custom_op` with captured programs, `nn_session.json:184`; ONNX import) | - | - |

The per-step crossings of the torch-loop form are paid only by callers who choose it; `fit` and `train_step` keep
their fused paths (Care: nothing added inside an existing loop).

### The four options and their costs

- **A. Declarations canonical, builder kept as the additional form.** Cost: specs for every layer (generated from the
  method rows, S4), `Sequential(*specs)`, the deferred in_features check; docs lead with declarations in every
  language. Both forms are documented as equals in all languages, which weakens "one canonical interface" for the
  compiled languages, where a builder is the idiom.
- **B. Builder canonical, declarations the additional form.** Cost: the same code as A; Python docs lead with the
  builder, so a PyTorch user still has to learn `.linear(128)` first. Contradicts the PyTorch reference for Python.
- **C. Declarations only, builder removed.** Cost: S4 plus deleting 107 method rows (`nn_sequential.json:30-:419`)
  and every language's generated builder, rewriting the Sequential verify tests that build by `calls`
  (`nn_sequential.json:10-14`, `verify_lanes.json:148, :222`), the docs, and the compiled-language users' idiom (Go's
  `(*Sequential, error)` chain, R's pipe). Andrew's note: a working builder is not removed merely to resemble PyTorch.
  No strong reason found: the builder is not a second implementation (both forms share `seq_layer_words` and
  `seq_add_form`), so the "No duplicates" rule does not require its removal.
- **D (decided). Both front ends, one representation, ONE canonical documented style per language.** Cost: the code of
  A (S4), plus the generator rule that keeps the two forms one: each layer has ONE schema row (the method row); the
  generator emits the builder method and the declaration class from it, with the same parameter names (the method's
  `out_features` is the class's; the class adds the explicit `in_features`/`in_channels`, which the method and the
  `Lazy*` class infer). Construction cost: one C construct per spec (its words computed once by `seq_layer_words`)
  and one append per layer, at model build; per step, zero: after the append the spec is not read again, the fit and
  `train_step` run the same `SeqDesc` program whichever form built it. No-duplicates is kept: one body
  (`seq_layer_words` + `seq_add_record`), one parameter list per layer (generated), no alias (the class is torch's
  name for the operation, the method is the builder form of the same row: a different way to write it, for a
  different workflow, point 4). Proof that the forms build identical models: a verify test `Sequential.forms` (S4)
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

## (e) What could not be determined by reading

- LAMB and Lion against their code references: timm and lion-pytorch are not in the reference tree on this machine;
  only their documented formulas were compared (b).
- Whether a `requires_grad` tensor given as `h_0` / `c_0` to `Session.lstm` / `gru` / `rnn` is refused or silently gets no
  gradient: the admission reads them as initial state (`ops_api.mojo:2923-2955`) and no refusal was found; task N5 settles
  it either way.
- The exact refusal text of the migrated `F.embedding(ids, weight)` call (the swapped operands are refused because the
  index operand must be an ids tensor; the word was not traced).
- The cross-hardware cell of 208 rows stays "not determined": those names (mostly builder layer methods and estimator
  methods) are exercised inside larger verify tests whose calls were not mapped to them one by one; the Session's
  operations were mapped (a).
- Whether `Sequential.load_registry` (C-only in the schema, `nn_sequential.json:637`) is meant to be public in Python.
- Whether the two convolution bodies (D6) share an `@always_inline` math body; the module notes do not say.
- Convergence and stopping of `fit` (`n_iter_no_change=0` off by default, `tol=1e-4`): torch has no reference; not
  compared.
