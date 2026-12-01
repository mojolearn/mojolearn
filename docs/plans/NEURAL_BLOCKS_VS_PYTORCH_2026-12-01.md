# Neural modules against PyTorch (2026-12-01, lane post090-neural-1)

What `torch.nn`, `torch.nn.functional`, `torch.optim` and `torch.optim.lr_scheduler` of current stable PyTorch
(2.x) offer, against what Mojolearn has at tree f2929bd12d: the layer methods of `Sequential`
(`python/mojolearn/_x_sequence_model.py`), the ops of `mojolearn.ops.Session` (`python/mojolearn/ops.py`), the
optimizers and schedules of `Sequential.compile` and `Session.optimizer`. PyTorch's list is written from
knowledge of the library, not fetched.

Status:
- **P** present and public (documented).
- **H** present, held out of the public docs by `docs-site/api_exclude.txt` ("not yet in a release verification").
- **A** absent.
- **n/a** does not apply to a compiled model description (the reason is given).

A `Sequential` layer is named `S.<method>`; a `Session` op `ops.<method>`. "Part" is the part of the lane's brief
that owns the row: 1 publishes what is built, 2 adds what is missing.

## 1. `torch.nn` modules

### Containers

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `Sequential` | `Sequential` | P | |
| `ModuleList`, `ModuleDict` | `S.branch`, `S.concat`, `S.parallel`, `S.residual_block`, `S.gated`, `S.multiply`, `S.residual` | H (residual P) | A model is a description, not a Python object graph: the graph forms are these containers. |
| `ParameterList`, `ParameterDict` | `Sequential.parameters`, `named_parameters`, `state_dict` | n/a | Parameters belong to layers. |
| `Module` (subclass with a Python `forward`) | none | n/a | A Python `forward` is never executed ("No calls back into Python"); free-form models are `ops.Session` programs. |

### Convolution

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `Conv1d` | `S.conv1d`, `ops.conv1d` | H | |
| `Conv2d` | `S.conv2d`, `ops.conv2d` | P | |
| `Conv3d` | `S.conv3d`, `Conv3d`, `ops.conv3d` | H | |
| `ConvTranspose1d` | `S.conv_transpose1d`, `ops.conv_transpose1d` | H | |
| `ConvTranspose2d` | `S.conv_transpose2d`, `ConvTranspose2d`, `ops.conv_transpose2d` | H | |
| `ConvTranspose3d` | `S.conv_transpose3d`, `ConvTranspose3d`, `ops.conv_transpose3d` | P (`ops` form H) | |
| `LazyConv*`, `LazyConvTranspose*`, `LazyLinear`, `LazyBatchNorm*`, `LazyInstanceNorm*` | every layer | n/a | Every layer takes its input size from the model at build, as the lazy modules do. |
| `Unfold`, `Fold` | none | A | Part 2 leaves it out: used to hand-write convolutions, which exist. |

### Pooling

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `MaxPool1d` / `AvgPool1d` | `S.max_pool1d` / `S.avg_pool1d`, `ops.*` | H | |
| `MaxPool2d` / `AvgPool2d` | `S.max_pool2d` / `S.avg_pool2d`, `ops.*` | P | |
| `MaxPool3d` / `AvgPool3d` | `S.max_pool3d` / `S.avg_pool3d`, `ops.*` | H | |
| `AdaptiveAvgPool1d` / `2d` / `3d` | `S.adaptive_avg_pool1d` / `2d` / `3d`, `ops.*` | H | |
| `AdaptiveMaxPool1d` / `2d` | `S.adaptive_max_pool1d` / `2d`, `S.global_max_pool`, `ops.*` | H | |
| `AdaptiveMaxPool3d` | none | A | Part 2. |
| `MaxUnpool1d` / `2d` / `3d` | none | A | Left out: needs the pool's indices as a second output; no layer has two outputs. |
| `FractionalMaxPool2d` / `3d` | none | A | Left out: random pooling regions, rare. |
| `LPPool1d` / `2d` / `3d` | none | A | Part 2 (power-average pool). |

### Padding

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `ZeroPad1d` / `2d`, `ConstantPad1d` / `2d` | `S.zero_pad1d` / `2d`, `S.constant_pad1d` / `2d`, `ops.pad` | H (`ops.pad` P) | |
| `ReflectionPad1d` / `2d`, `ReplicationPad1d` / `2d` | `S.reflection_pad1d` / `2d`, `S.replication_pad1d` / `2d` | H | |
| `ZeroPad3d`, `ConstantPad3d`, `ReflectionPad3d`, `ReplicationPad3d` | none | A | Part 2. |
| `CircularPad1d` / `2d` / `3d` | none as a layer (`sliding_window_inference(padding_mode="circular")` only) | A | Part 2. |

### Activations

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `ReLU`, `Sigmoid`, `Tanh`, `Softmax` | `S.relu`, `S.sigmoid`, `S.tanh`, `S.softmax`, `ops.*` | P | |
| `SiLU`, `GELU`, `Softplus` | `S.silu`, `S.gelu`, `S.softplus`; `ops.silu`, `ops.gelu`, `ops.softplus` | H (`ops` forms P) | |
| `LeakyReLU`, `ELU`, `PReLU`, `Mish`, `Hardswish`, `Hardsigmoid`, `Identity` | `S.leaky_relu`, `S.elu`, `S.prelu`, `S.mish`, `S.hardswish`, `S.hardsigmoid`, `S.identity`; `ops.leaky_relu`, `ops.elu`, `ops.hard_swish`, `ops.hard_sigmoid` (P), `ops.prelu`, `ops.mish` (H) | H | |
| `LogSoftmax` | `S.log_softmax`, `ops.log_softmax` | H (`ops` form P) | |
| `ReLU6`, `Hardtanh` | `S.relu6`, `S.hardtanh` | P (added by this lane, codes 83, 84) | `ops.clip` in a Session. |
| `SELU`, `CELU`, `Softsign`, `Tanhshrink`, `LogSigmoid`, `Hardshrink`, `Softshrink`, `Threshold` | `S.selu`, `S.celu`, `S.softsign`, `S.tanhshrink`, `S.logsigmoid`, `S.hardshrink`, `S.softshrink`, `S.threshold` | P (added by this lane, codes 85..92) | No `ops` method yet. |
| `RReLU` | none | A | Left out: a random slope per element in training; rare. |
| `GLU` | `S.glu` | P (added by this lane, code 94) | `S.gated` is the two-branch form. |
| `Softmin` | `S.softmin` | P (added by this lane, code 93) | |
| `Softmax2d` | none | A | `S.softmax` has no axis argument; owed. |
| `AdaptiveLogSoftmaxWithLoss` | none | A | Left out: a loss with its own clustered parameters; `S.lm_head` is the large-vocabulary head. |
| `MultiheadAttention` | `S.multihead_attention`, `ops.multi_head_attention` | H | |

### Normalization

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `LayerNorm` | `S.layer_norm`, `ops.layer_norm` | P | |
| `BatchNorm1d` / `2d` | `S.batch_norm1d` / `2d`, `ops.batch_norm` | H | |
| `BatchNorm3d`, `InstanceNorm3d` | `S.batch_norm3d`, `S.instance_norm3d` | P | |
| `GroupNorm`, `InstanceNorm1d` / `2d` | `S.group_norm`, `S.instance_norm1d` / `2d`, `ops.group_norm`, `ops.instance_norm` | H | |
| `RMSNorm` | `S.rms_norm`, `ops.rms_norm` | H | |
| `LocalResponseNorm` | none | A | Part 2. |
| `SyncBatchNorm` | none | n/a | One device per model; the multi-device trainers own their statistics. |

### Recurrent

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `RNN`, `LSTM`, `GRU` | `S.rnn`, `S.lstm` (with `proj_size`), `S.gru`; `ops.rnn`, `ops.lstm`, `ops.gru` | H | |
| `RNNCell`, `LSTMCell`, `GRUCell` | `ops.scan` over a captured cell | H | A cell stepped from a Python loop is refused by design; the scan is the native loop. |

### Transformer

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerEncoder`, `TransformerDecoder` | `S.transformer_encoder_layer`, `S.transformer_decoder_layer`, `S.transformer_encoder`, `S.transformer_decoder` | H | |
| `Transformer` (encoder plus decoder) | the two stacks composed with `S.branch` | H | No single method; the composition is the model. |
| (none in PyTorch) | `S.attention` (causal, rotary), `S.rotary`, `S.positional_encoding`, `TransformerBlock` | H (`TransformerBlock` P) | |

### Linear, dropout, sparse, distance, vision, shape

| PyTorch | Mojolearn | status | note |
|---|---|---|---|
| `Linear` | `S.linear`, `ops.linear` | P | |
| `Bilinear` | none | A | Part 2 leaves it out: two inputs; expressible in `ops` with `matmul`. |
| `Dropout` | `S.dropout`, `ops.dropout` | P | |
| `Dropout1d` / `2d` / `3d` | none | A | Part 2 (drop whole channels). |
| `AlphaDropout`, `FeatureAlphaDropout` | none | A | Left out with `SELU`'s self-normalizing pair unless SELU lands with it. |
| `Embedding` | `S.embedding`, `ops.embedding` | H (`ops` form P) | |
| `EmbeddingBag` | `ops.segment_sum` / `segment_mean` over `ops.embedding` | H | No layer; the composition is two ops. |
| `CosineSimilarity`, `PairwiseDistance` | none | A | Left out as layers: two inputs; `ops` expressions. |
| `PixelShuffle`, `PixelUnshuffle` | `S.pixel_shuffle`, `S.pixel_unshuffle`, `ops.*` | H | |
| `Upsample` (nearest, linear, bilinear, trilinear), `UpsamplingNearest2d`, `UpsamplingBilinear2d` | `S.upsample`, `S.upsample3d`, `Upsample`, `ops.interpolate` | H (`upsample3d` P) | |
| `Upsample(mode="bicubic")` | none | A | Left out: named in the docstring as not available. |
| `ChannelShuffle` | none | A | Part 2. |
| `Flatten`, `Unflatten` | `S.flatten`, `S.reshape`, `S.permute`, `S.narrow`, `S.flip` | P (`narrow` H) | |

### Not in `torch.nn`, present here

| module | status | note |
|---|---|---|
| `S.selective_scan`, `S.ssd_scan`, `S.trapezoid_scan` (Mamba 1, 2, 3 scans); `Mamba*Block` | H (blocks P) | |
| `S.lm_head`, `loss="token_cross_entropy"` | H | |
| `S.afno2d`, `AFNO2D`; `UNet` | P | |
| `MoEBlock` (mixture of experts) | P as a class, no layer kind | Part 2. |
| `GCNConv`, `SAGEConv` (PyTorch Geometric) | P as classes, no layer kind | Part 2. |

## 2. Losses (`torch.nn.*Loss`, `Sequential.compile(loss=...)`, `ops`)

| PyTorch | `compile(loss=)` | `ops` | status |
|---|---|---|---|
| `MSELoss` | `mse` | `ops.mse` | P |
| `CrossEntropyLoss` | `cross_entropy` | `ops.cross_entropy` | P |
| `BCEWithLogitsLoss` | `bce_with_logits` (`pos_weight` H) | `ops.bce_with_logits`, `ops.binary_cross_entropy_with_logits` (H) | P |
| `HuberLoss` | `huber` | `ops.huber` | P |
| `L1Loss` | `l1` | `ops.mae` | H (`ops.mae` P) |
| `SmoothL1Loss` | `smooth_l1` | `ops.smooth_l1_loss` | H |
| `NLLLoss` | `nll` | `ops.nll_loss` | H |
| `KLDivLoss` | `kl_div` | `ops.kl_div` | H |
| `CTCLoss` | `ctc` | `ops.ctc_loss` | H |
| MONAI `DiceLoss`, `DiceCELoss` | `dice`, `dice_ce` | none | P |
| `BCELoss` | none | none | A (part 2) |
| `PoissonNLLLoss` | none | `ops.poisson_log_prob` | A as a loss name (part 2) |
| `GaussianNLLLoss` | none | none | A (part 2: needs a variance input; `ops` loss expression) |
| `SoftMarginLoss`, `MultiLabelSoftMarginLoss`, `MultiMarginLoss`, `MultiLabelMarginLoss`, `HingeEmbeddingLoss` | none | none | A (part 2) |
| `MarginRankingLoss`, `CosineEmbeddingLoss`, `TripletMarginLoss` | none | none | A: two or three model outputs; the `ops` loss expression of part 2, not a name |
| `TripletMarginWithDistanceLoss` (a distance callable) | none | none | n/a: a Python callable is refused |
| a user's own loss | none | any `ops` expression with `backward` | A in `Sequential` (part 2: a native loss program) |

## 3. `torch.optim`

| PyTorch | `compile(optimizer=)` | `Session.optimizer(kind=)` | status |
|---|---|---|---|
| `SGD` (momentum, nesterov, weight decay) | `sgd`, `momentum` | `sgd` | P |
| `Adam`, `AdamW` | `adam`, `adamw` | `adam`, `adamw` | P |
| `Adafactor` | `adafactor` | none | P |
| `RMSprop`, `Adagrad` | `rmsprop`, `adagrad` | accepted (arguments present) | H |
| timm `Lamb` | `lamb` | none | H |
| parameter groups | `param_groups`, `no_decay` | `ops.param_group_optimizer` | H |
| `Adadelta`, `Adamax`, `NAdam`, `RAdam`, `ASGD`, `Rprop` | none | none | A (part 2: NAdam, RAdam, Adamax, Adadelta; ASGD and Rprop left out, rare) |
| `SparseAdam` | none | none | n/a: no sparse gradients |
| `LBFGS` | none | none | A, left out: needs a closure re-evaluated inside the step (a callback); the classical solvers own L-BFGS |
| `swa_utils` (averaged model, SWALR) | none | none | A, left out (state design; note in part 2) |
| gradient clipping (`clip_grad_norm_`, `clip_grad_value_`) | `max_grad_norm` (`lamb` only) | `clip_grad_norm`, `clip_grad_value` | P in `ops`; A for the other `compile` optimizers (part 2) |

## 4. `torch.optim.lr_scheduler`

| PyTorch | `compile(schedule=)` | status |
|---|---|---|
| constant rate | `constant` | P |
| `StepLR` | `step` | P |
| `ExponentialLR` | `exponential` | P |
| `MultiStepLR` | `multi_step` | H |
| `CosineAnnealingLR` | `cosine` | H |
| `CosineAnnealingWarmRestarts` | `cosine_warm_restarts` | H |
| `OneCycleLR` | `one_cycle` | H |
| `ReduceLROnPlateau` | `reduce_on_plateau` | H |
| (transformers' linear warmup and decay) | `linear_warmup` | H |
| `LinearLR`, `ConstantLR`, `PolynomialLR` | none | A (part 2) |
| `CyclicLR` | none | A (part 2) |
| `SequentialLR`, `ChainedScheduler` | none | A, left out: schedules of schedule objects; `linear_warmup` and `one_cycle` cover the common chains |
| `LambdaLR`, `MultiplicativeLR` | none | n/a: a Python callable is refused; `cross_vendor.LearningRateTable` takes a table of rates |

`Session.optimizer(schedule=)` documents `constant`, `step`, `exponential` only; the others reach `ops` through
`param_group_optimizer` (H).

## 5. `torch.nn.functional` and tensor ops against `ops.Session`

Every functional form of a module above is the `ops` method named in its row. The rest:

| PyTorch | `ops` | status |
|---|---|---|
| `matmul`, `add`, `sub`, `mul`, `div`, `exp`, `log`, `sqrt`, `abs`, `sign`, `floor`, `ceil`, `round`, `sin`, `cos`, `reciprocal`, `pow`, `minimum`, `maximum`, `where`, comparisons, logical ops, `clip`, `erf`, `lgamma`, `digamma` | same names | P |
| `sum`, `mean`, `max`, `argmax`, `any`, `all`, `cumsum`, `logsumexp`, `topk` | same names | P (`logsumexp`, `topk` H) |
| `reshape`, `flatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`, `expand`, `cat`, `split`, `index_select`, `gather`, `flip`, `pad` | `reshape` ... `concat`, `split`, `take`, `index`, `gather`, `gather_rows`, `flip`, `pad` | P (`gather` H) |
| `scatter_add`, segment reductions, `scatter_nd`, NMS | `scatter_add`, `segment_sum` / `mean` / `max`, `scatter_nd`, `non_max_suppression` | H (`scatter_nd`, NMS P) |
| `F.scaled_dot_product_attention` | `ops.attention` (explicit q, k, v) | H |
| `F.interpolate`, `F.pixel_shuffle`, `F.pixel_unshuffle` | `interpolate`, `pixel_shuffle`, `pixel_unshuffle` | H |
| `torch.fft.*` | `fft` ... `irfft2` | P |
| `torch.autograd.grad`, `functional.vjp` / `jvp` / `hvp`, `autograd.Function`, `utils.checkpoint`, `gradcheck` | `grad`, `vjp`, `jvp`, `hvp`, `custom_op` / `custom`, `checkpoint`, `gradcheck` | P (`custom_op`, `custom`, `checkpoint`, `gradcheck` H) |
| `F.normalize`, `F.cosine_similarity`, `F.pairwise_distance`, `F.one_hot` | none (expressions of the ops above) | A (part 2: `normalize`, `one_hot`) |
| `F.relu6`, `F.hardtanh`, `F.selu`, `F.celu`, `F.softsign`, `F.logsigmoid`, `F.softmin`, `F.threshold`, shrink functions | `clip` covers the first two | A (part 2, with the layers) |
| `F.unfold`, `F.fold`, `F.grid_sample`, `F.affine_grid` | none (`mojolearn.image` resampling functions are not differentiable ops) | A, left out |
| `F.gumbel_softmax`, `F.embedding_bag`, `F.local_response_norm`, `F.channel_shuffle` | none | A (the last two with their layers; the first two left out) |
| `torch.amp.autocast`, `GradScaler` (mixed-precision training) | `predict(dtype="float16")` (inference only) | A: design note in part 2, no code |

## 6. Training loop surface

| PyTorch | Mojolearn | status |
|---|---|---|
| `model(x)`; `loss.backward()`; `optimizer.step()` on a `Module` | `Sequential.fit` only; a custom loop needs `ops.Session` (`backward`, `step`) | A for `Sequential` (part 2: a public native training step) |
| `model.train()` / `model.eval()` | `fit` trains, `predict` evaluates | n/a |
| `DataLoader` | `fit(source=, steps=)`, `ops.BatchSource` | H |
| `state_dict`, `load_state_dict`, `save`, `load` | same names | P |
| dtypes other than float32 | float32; float16 inference | P / A (design note) |

## Counts

Rows are counted by PyTorch name (a row naming several modules counts each).

| area | P | H | A, part 2 does it | A, left out (reason in the row) | n/a |
|---|---|---|---|---|---|
| `torch.nn` layers and containers | 16 | 59 | 30 | 15 | 17 (13 of them the lazy modules) |
| losses | 4 (+ 2 MONAI) | 5 | 8 by name, 3 through the loss program | 0 | 1 |
| optimizers | 4 | 2 (+ LAMB, parameter groups) | 4 (+ clipping in `compile`) | 4 | 1 |
| schedules | 2 (+ constant) | 5 (+ linear warmup) | 4 | 2 | 2 |

Part 1 owns every H; part 2 owns the "part 2" rows, mixture of experts and graph convolutions as layer kinds, the
native loss program and the public training step.

## State after lane post090-neural-1 (same day)

- Added (public, with lane `sequence-composed-activations-2`, two fault arms, fixtures, native cases, boundary test):
  12 of the 30 "part 2" layers: relu6, hardtanh, selu, celu, softsign, tanhshrink, logsigmoid, hardshrink,
  softshrink, threshold, softmin, glu. Still absent of that list: adaptive_max_pool3d, the three LP pools, the four
  3-D pads, the three circular pads, softmax2d, local_response_norm, the three channel dropouts, channel_shuffle.
- Published (their `api_exclude` lines removed): every held-out `Sequential` layer, `compile` option, optimizer and
  schedule, and 25 `ops.Session` members; 60 neural lines stay excluded with their reason.
- Not built: everything in `docs/plans/BESPOKE_NETS_2026-12-01.md` step 1 (training step, loss program, weight
  tying, block layer kinds, mixture of experts and graph layer kinds, the losses, optimizers and schedules by name).
