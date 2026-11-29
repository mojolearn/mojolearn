# New public surface: the checklist the release walks

Everything public added from 2026-11-22 on. Each name is in `docs-site/api_exclude.txt` with the one reason
"not yet in a release verification". The release's one verification records every row below on every vendor
and the CPU column. Then each row's GPU run is done, its gaps are closed or named, and all the names leave
`api_exclude.txt` in ONE commit. Nothing below has been recorded. Do not record before the release.

Columns:
- **verify lane**: the identity lane (`tools/identity_lanes/sequence.py`, routine profile).
- **endpoint row**: the bounded fixture of the verify public endpoints
  (`_verify_api_neural.SEQUENTIAL_LAYER_FIXTURES`, a row of `_verification_api_targets.py`). Its record comes
  from `python -m mojolearn verify` at the release.
- **sabotage**: the fault-injection define shown CAUGHT on the CPU column.
- **recipe**: a shipped `verify --recipe example:<name>`.
- **native case**: the TestSuite file under `checks/native_tests/`.
- **boundary**: the Python test under `python/mojolearn/tests/`.
- **GPU**: the L40S run that is owed.

Lane short names used in the table: sb = seq-blocks, sb3 = seq-blocks-3, nb = neural-blocks, nb2 = neural-blocks-2,
nb3 = neural-blocks-3.

## Sequential layer methods (2026-11-22)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `Sequential.conv1d` | 1-D conv (sb) | sequence-blocks-cnn1d, -resnet1d, -inceptiontime, sequence-composed-conv1d | yes | `MOJOLEARN_SEQ_BLOCKS_SABOTAGE_CONV` | seq-conv1d-residual | sequence_blocks, neural_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.max_pool1d` | pools (sb) | sequence-blocks-cnn1d, -inceptiontime | yes | **none (owed: a pool arm)** | none | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.avg_pool1d` | pools (sb) | **none** | yes | **none** | none | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.adaptive_avg_pool1d` | pools (sb) | sequence-blocks-cnn1d, -resnet1d, -inceptiontime | yes | **none** | none | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.branch` | containers (sb) | sequence-blocks-resnet1d (through residual_block) | yes | **none (owed: a renumbering arm)** | seq-conv1d-residual | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.concat` | containers (sb) | sequence-blocks-inceptiontime (through parallel) | yes | **none** | none | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.residual_block` | containers (sb) | sequence-blocks-resnet1d | yes | **none** | none (the recipes use `residual(source)`) | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.parallel` | containers (sb) | sequence-blocks-inceptiontime | yes | **none** | none | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.gated` | containers (nb) | **none** | yes | **none** | none | neural_blocks | layers | neural_blocks device column |
| `Sequential.silu` | activations (nb) | sequence-composed-transformer, -conv1d | yes | **none (owed: an activation arm)** | seq-transformer | neural_blocks | layers | neural_blocks device column |
| `Sequential.gelu` | activations (nb) | **none** | yes | **none** | none | neural_blocks | layers | neural_blocks device column |
| `Sequential.softplus` | activations (nb) | sequence-composed-mamba1, -mamba2 | yes | **none** | seq-mamba2 | neural_blocks | blocks, layers | neural_blocks device column |
| `Sequential.rms_norm` | norms (nb) | sequence-composed-transformer | yes | **none** | seq-transformer | neural_blocks | layers | neural_blocks device column |
| `Sequential.rotary` | attention (nb) | sequence-composed-transformer (inside attention) | yes | **none** | seq-transformer (inside attention) | neural_blocks | layers | neural_blocks device column |
| `Sequential.multiply` | containers (nb) | **none** | yes | **none** | none | neural_blocks | layers | neural_blocks device column |
| `Sequential.narrow` | shape (nb) | sequence-composed-conv1d, sequence-blocks-*-lengths | yes | **none** | seq-conv1d-residual | neural_blocks, sequential_lengths | blocks, layers | neural_blocks device column |
| `Sequential.embedding` | embedding (nb) | **none** | yes | **none** | none | neural_blocks | layers | neural_blocks device column |
| `Sequential.attention` | attention (nb) | sequence-composed-transformer | yes | **none (owed: an attention arm)** | seq-transformer | neural_blocks (4 forms) | layers | neural_blocks device column; transformer_check |
| `Sequential.lstm` | recurrent (nb, sb3) | sequence-composed-recurrent, sequence-blocks-lstm-lengths | yes | `MOJOLEARN_SEQ_BLOCKS_SABOTAGE_MASK` (lengths only) | seq-recurrent | neural_blocks, sequential_lengths, sequence_blocks | layers | sequential_lengths device column |
| `Sequential.gru` | recurrent (nb, sb3) | sequence-composed-recurrent, sequence-blocks-gru-lengths | yes | `MOJOLEARN_SEQ_BLOCKS_SABOTAGE_MASK` (lengths only) | seq-recurrent | neural_blocks, sequential_lengths, sequence_blocks | blocks, layers | sequential_lengths device column |
| `Sequential.rnn` | recurrent (nb) | **none** | yes | **none** | none | neural_blocks, sequential_lengths | layers | sequential_lengths device column |
| `Sequential.batch_norm1d` | norms (sb3) | sequence-blocks-resnet1d, -inceptiontime | yes | `MOJOLEARN_SEQ_BLOCKS_SABOTAGE_BN` | none | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.batch_norm2d` | norms (sb3) | **none** | yes | `MOJOLEARN_SEQ_BLOCKS_SABOTAGE_BN` | none | sequence_blocks | blocks, layers | sequence_blocks device column |
| `Sequential.selective_scan` | Mamba-1 scan (nb2) | sequence-composed-mamba1 | yes | `MOJOLEARN_MAMBA_SABOTAGE_S9_UNFUSED` | none | neural_blocks | blocks, layers | neural_blocks device column; mamba_tape_backward_check |
| `Sequential.ssd_scan` | Mamba-2 scan (nb3) | sequence-composed-mamba2 | yes | `MOJOLEARN_MAMBA2_SABOTAGE_SEGSUM_DESCENDING` | seq-mamba2 (with rms_norm after the scan since lane mamba2-nan) | neural_blocks | layers | neural_blocks device column; mamba2_check |
| `Sequential.trapezoid_scan` | Mamba-3 scan (nb3) | sequence-composed-mamba3 | yes | `MOJOLEARN_MAMBA3_SABOTAGE_TRAP_LEFT_ONLY` | none | neural_blocks | layers | neural_blocks device column; mamba3_check |
| `Sequential.lm_head` | LM head (nb3) | **none** | yes | `MOJOLEARN_LMHEAD_SABOTAGE_LEAF_DESCENDING` | none | neural_blocks (lm_head_*) | layers | neural_blocks device column |

`blocks` = `test_sequential_blocks_boundary.py`. `layers` = `test_sequential_layers_boundary.py`: every method
is admitted and named, refuses bad arguments in clear words, and gives the same predictions bit for bit after
checkpoint and export.

## Arguments and losses (2026-11-22)

| name | family | verify lane | sabotage | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|
| `Sequential.fit / predict / predict_proba (lengths=)` | recurrent (sb3) | sequence-blocks-gru-lengths, -lstm-lengths | `..._SABOTAGE_MASK` | sequential_lengths | blocks | sequential_lengths device column; `tools/ops/sequence_lengths_timing.py --label lengths` |
| `LSTMRegressor / GRURegressor / ... (lengths=)` | recurrent estimators (seq-blocks-2) | the estimators' sequence_lengths digests | `..._SABOTAGE_MASK` | sequence_lengths | **none (owed: an estimator lengths boundary test)** | sequence_lengths device column |
| `compile(loss="token_cross_entropy")` | losses (nb3-lm) | none | `MOJOLEARN_LMHEAD_SABOTAGE_LEAF_DESCENDING` | neural_blocks lm_head_token_loss_0/_1 | layers (lm_head fixture) | neural_blocks device column |

## Verify tooling and attributes (2026-11-22)

| name | family | tests | GPU owed | docs flag |
|---|---|---|---|---|
| `recipe` / `verify --recipe` | verify tool (verify-recipe) | `tools/tests/test_verify_recipe.py` (27); feature proof of the 8 shipped recipes | `verify --recipe example:<name> --self-test` for the 8 names on the L40S, then `--against` on a CPU box | api_exclude `recipe` |
| `training_digest_` | digest (digest-answers) | `tests/api/test_digest_answers.py` | from a built wheel on a GPU | api_exclude `training_digest_` (a member name; `gen_api.py` accepts it) |

## Consolidated trainers (2026-11-22)

`LanguageModelTrainer(device="cpu")` replaces `LanguageModelHostTrainer`. `ParallelByteLanguageModelTrainer(schedule=
"replica"|"model_pool"|"offload")` replaces `PooledByteLanguageModelTrainer` and `OffloadedByteLanguageModelTrainer`.
The blocks take `device="cpu"` in place of the `*BlockInference` classes. Verify lane byte-lm-host-train is
verified against the shipped table. Owed: GPU runs of the pooled and offloaded schedules.
`ParallelByteLanguageModelTrainer` keeps its multi-GPU exclusion line.

## Modules of the nn-* lanes (2026-11-23)

Each nn-* lane fills its own rows here when it lands. Its rows are: its layer codes, its `Sequential` methods
or `compile` options, its verify lane, sabotage arm, recipe, native case, boundary test and GPU checks. Each
lane adds its own `api_exclude.txt` lines with the one reason, plus rows in `SEQUENTIAL_LAYER_FIXTURES` and
`_verification_api_targets.py` (the 27 rows above show the form).
- nn-activations: layer codes 47 to 53.
- nn-norms: 54 to 55.
- nn-conv: 56 to 66.
- nn-attention: 67 to 72.
- nn-conv3d: 73 to 76.
- nn-losses: loss codes.
- nn-optim: optimizer and schedule codes.
- nn-recurrent: arguments.
- nn-losses-2: layer code 77 (log_softmax); loss code 9 (ctc). Rows:

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `Sequential.log_softmax` | activations (nn-losses-2) | sequence-composed-log-softmax-ctc | yes | `MOJOLEARN_NN_LOSSES_SABOTAGE_LOG_SOFTMAX` | seq-nll-log-softmax, seq-ctc | nn_losses_2 | sequential_ctc, layers | nn_losses_2 device column |
| `compile(loss="ctc", blank=, zero_infinity=)`, `fit(target_lengths=)` | losses (nn-losses-2) | sequence-composed-log-softmax-ctc | yes (`compile:loss=ctc`) | `MOJOLEARN_NN_LOSSES_SABOTAGE_CTC_REPEAT` | seq-ctc | nn_losses_2 | sequential_ctc | nn_losses_2 device column |
| `compile(loss="l1" / "smooth_l1" / "nll" / "kl_div" / "bce_with_logits")`, `pos_weight=`, `beta=`, `reduction=` | losses (nn-losses) | sequence-composed-losses (and -log-softmax-ctc for nll, kl_div) | yes (`compile:loss=<name>`, added by nn-losses-2) | `MOJOLEARN_NN_LOSSES_SABOTAGE_SMOOTH_L1_HALF` | seq-l1, seq-smooth-l1, seq-nll-log-softmax | nn_losses, nn_losses_2 | sequential_losses | nn_losses device column |

- nn-unet-2 (2026-11-28): loss codes 10 (dice), 11 (dice_ce); Sequential door operation 19 (unet). Rows:

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `compile(loss="dice")`, `compile(loss="dice_ce")` | losses (nn-unet-2) | sequence-composed-unet | yes (`compile:loss=dice`, `compile:loss=dice_ce`) | `coverage-autograd-nn_seg_dice_double_{cpu,gpu}` | none | nn_seg_losses | sequential_unet | nn_seg_losses device column |
| `UNet(in_channels, out_channels, size, ...)` | models (nn-unet-2) | sequence-composed-unet | yes (`UNet.call`) | `coverage-autograd-nn_seg_dice_double_{cpu,gpu}` | none | nn_seg_losses (its losses; the layers' own suites) | sequential_unet | sequence-composed-unet GPU side |

- nn-layers-3d (2026-11-29): layer codes 79 (conv_transpose3d), 80 (upsample3d); batch_norm3d / instance_norm3d are
  codes 46 / 55 with dims 3; Sequential door operation 21 (layer_spec); op codes 5570..5572; tag 565. Rows:

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `Sequential.conv_transpose3d`, `ConvTranspose3d(...)` | layers (nn-layers-3d) | sequence-composed-conv-transpose3d | yes (`Sequential.conv_transpose3d`, `ConvTranspose3d.__init__`) | `coverage-autograd-nn_layers3d_{cpu,gpu}` | none | nn_layers3d | sequential_layers3d | nn_layers3d device column |
| `Sequential.upsample3d`, `upsample(mode="trilinear")`, `Upsample(...)` | layers (nn-layers-3d) | sequence-composed-upsample3d | yes (`Sequential.upsample3d`, `Upsample.__init__`) | `coverage-autograd-nn_layers3d_{cpu,gpu}` | none | nn_layers3d | sequential_layers3d | nn_layers3d device column |
| `Conv3d(...)`, `ConvTranspose2d(...)`, `Sequential.batch_norm3d`, `Sequential.instance_norm3d` | layers (nn-layers-3d) | sequence-composed-layer-objects | yes (`Conv3d.__init__`, `ConvTranspose2d.__init__`, `Sequential.batch_norm3d`, `Sequential.instance_norm3d`) | `coverage-autograd-composed_conv3d_scale_{cpu,gpu}` | none | nn_conv3d (the conv3d code) | sequential_layers3d | sequence-composed-layer-objects GPU side |
| `UNet(..., size=(depth, height, width), upsampling="transposed" / "trilinear")` | models (nn-layers-3d) | sequence-composed-unet3d | yes (`UNet.call`) | `coverage-autograd-nn_layers3d_{cpu,gpu}` | none | nn_layers3d, nn_seg_losses | sequential_layers3d | sequence-composed-unet3d GPU side |

- nn-3d-infer (2026-11-29): layer code 81 (flip); session code 189 (flip, frontend 1189); kernel family 7140..7159
  (sliding window); custom tag 162 (RN_FLIP); Sequential door name "sliding_window" on the no-match path. Rows:

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `Sequential.flip(dims)` | layers (nn-3d-infer) | sequence-composed-3d-flip | yes (`Sequential.flip`) | `coverage-autograd-nn3d_flip_stride_{cpu,gpu}` | none | nn_3d_infer (unit 0) | sequential_3d_infer | sequence-composed-3d-flip GPU side |
| `Session.flip(x, dims)` | session ops (nn-3d-infer) | ops-flip | none | `coverage-autograd-nn3d_flip_stride_{cpu,gpu}` | none | nn_3d_infer (unit 0) | sequential_3d_infer | ops-flip GPU side |
| `Sequential.sliding_window_inference(X, ...)` | inference (nn-3d-infer) | sequence-sliding-window | none | `coverage-autograd-nn3d_swi_{flipback,weights}_{cpu,gpu}` | none | nn_3d_infer (units 1-4) | sequential_3d_infer | sequence-sliding-window GPU side |

- fp16-infer-1 / fp16-infer-2 (2026-11-29): half-precision inference, the `dtype=` keyword of existing methods
  (`predict_autocast` was replaced before any release); transform flag OUT_AUTOCAST_F16 = 256; op 1047
  (OP_AGM_ROUND_HALF); option mark MODEL_RESIDENT_MARK (the kept float16 weights). Row:

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `Sequential.predict / predict_proba(..., dtype="float16")`, `sliding_window_inference(..., dtype="float16")`, `medimage.predict_labels(..., dtype="float16")` | inference (fp16-infer-1, -2) | sequence-autocast-{unet,dense,conv1d,conv3d,sliding-window} | none | `coverage-autograd-autocast_round_toward_zero_{cpu,gpu}`, `coverage-autograd-autocast_resident_unrounded_gpu` | none | autocast_half | predict_float16 | every lane's GPU side |

## Table output (2026-11-28, lane frame-output-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `set_output(transform="pandas" / "polars" / "arrow" / "default")` on `KNNImputer`, `KernelPCA`, `PolynomialCountSketch`, `AdditiveChi2Sampler`, `SkewedChi2Sampler` | shared boundary (frame-output-1) | none: the table holds the transform's array bytes, which the transformers' own lanes record (coverage_declared `frame_output_*_native_call` n/a) | yes (`<Class>.set_output`, the default container) | none (no arithmetic of its own) | none | none (no kernel) | dataframe_boundary | none |

## Output names on every transformer (2026-11-28, lane set-output-names-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `get_feature_names_out(input_features=None)` and so `set_output(...)` on the 56 transformers of `_verification_api_targets._NAMED_TRANSFORMERS` (scalers, encoders, imputers, discretizers, selectors, decompositions, embeddings, kernel approximations, k-means family, PLS, LDA, IsotonicRegression, voting, stacking, RandomTreesEmbedding) | shared boundary (set-output-names-1; `bindings/feature_names_pack.mojo`) | none: names are strings built from fitted metadata, no bits (coverage_declared `feature_names_out_native_call` n/a) | yes (`<Class>.get_feature_names_out`, `<Class>.set_output`, 112 rows) | none (no arithmetic) | none | none (no kernel) | feature_names_out, dataframe_boundary | none |

## Marker genes (2026-11-28, lanes sc-stats-1, sc-rank-identity-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `rank_genes_groups(X, groups, method=, reference=, tie_correct=, corr_method=)` | x_prep (sc-stats-1; identity sc-rank-identity-1) | fn-rank-genes-groups (exactly and nearly tied genes, unequal groups; RECORD OWED) | not checked by this lane | `coverage-x_prep-rank-genes-expected-{cpu,gpu}`, `coverage-x_prep-rank-genes-ranksum-bit-{cpu,gpu}` | none | x_prep_markers_check (the top-N total order on a tied fixture) | test_rank_genes_groups.py | every GPU column |

## Diffusion pseudotime (2026-11-28, lane sc-dpt-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `DiffusionMap.pseudotime(root, n_dcs=, n_branchings=0)`, `manifold.diffusion_pseudotime(map, root, n_dcs=, n_branchings=0, device=)` (Scanpy `tl.dpt`, n_branchings 0) | spectral (sc-dpt-1) | spectral-dpt (RECORD OWED) | yes (`DiffusionMap.pseudotime`, `manifold.diffusion_pseudotime.call`) | `coverage-spectral-dpt-components-{cpu,gpu}` | none | spectral_dpt_check | diffusion_pseudotime | spectral_dpt_check device column (device words == host words); spectral-dpt on the L40S |

## UMAP from a supplied graph (2026-11-28, lane sc-umap-graph-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `UMAP.fit / fit_transform(X, graph=...)` with `metric="precomputed"` (k-NN distances, UMAP_OP_FIT_KNN) and without (connectivities, UMAP_OP_FIT_CONN) | umap (sc-umap-graph-1) | umap-supplied-graph (RECORD OWED) | **owed** (`UMAP.fit(graph=)`: the payload of `_verification_api_targets.py` is regenerated by tool, not by hand) | `coverage-umap-supplied-knn-row-{cpu,gpu}` | none | umap/checks/supplied_graph_check.mojo | test_umap_graph, test_anndata_adapter (tl.umap), test_mudata_adapter | umap-supplied-graph GPU side |
| AnnData / MuData `tl.umap` laying out the stored graph | adapters (sc-umap-graph-1) | none (adapter: `_adapters.md`) | none | none | none | none | test_anndata_adapter, test_mudata_adapter; adapter_wheel_smoke `anndata` | none |

## Sparse (CSR) PCA and TruncatedSVD (2026-11-28, lane sc-sparse-pca-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `PCA.fit` / `fit_transform` / `transform` on a SciPy CSR X (exact covariance solver: 'auto' up to d*d <= 2^26, 'covariance_eigh', 'jacobi'; randomized: 'randomized', 'auto' past the bound) | decomp (sc-sparse-pca-1) | x-decomp-pca-csr (RECORD OWED) | existing (`PCA.fit`, `PCA.transform`) | `coverage-x_decomp-csr-cov-shift-{cpu,gpu}`, `coverage-x_decomp-csr-rsvd-centre-{cpu,gpu}` | none | csr_pca_check (host, sparse vs dense), csr_pca_columns (device == host bytes) | test_decomp_csr_boundary | csr_pca_columns on the L40S; the lane's GPU side |
| `TruncatedSVD.fit` / `fit_transform` (algorithm='randomized') and `transform` on a SciPy CSR X | decomp (sc-sparse-pca-1) | x-decomp-pca-csr (RECORD OWED) | existing | `coverage-x_decomp-csr-rsvd-centre-*` do not move it (uncentred): owed, a product arm on `csr_dot_cell` | none | csr_pca_check case 2, csr_pca_columns case 2 | test_decomp_csr_boundary | as above |

## Doublet detection (2026-11-28, lane sc-scrublet-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `Scrublet(sim_doublet_ratio=, n_neighbors=, expected_doublet_rate=, stdev_doublet_rate=, n_prin_comps=, gene_mask=, log_transform=, threshold=, random_state=, device=)`, `fit`, `fit_predict` | prep (sc-scrublet-1) | x-prep-scrublet (RECORD OWED) | yes (`Scrublet.fit`, `Scrublet.fit_predict`) | `coverage-x_prep-sc-scrublet-{pair,score}-{cpu,gpu}` | none | x_prep_scrublet_check | test_scrublet | x-prep-scrublet GPU side (the one-call device fit DB_OP_FIT: the threshold kernel, the PCA table's PCA_OP_FIT_DEVICE_X and the neighbors table's NB_OP_SEARCH_DEVICE on the x_prep context, lane sc-scrublet-2) |
| PCA table op `PCA_OP_FIT_DEVICE_X`, neighbors table op `NB_OP_SEARCH_DEVICE` (device-view entries, the existing bodies over device words; internal, no public name) | decomposition, neighbors (sc-scrublet-2) | x-prep-scrublet (their only caller) | none (internal) | the Scrublet arms (their only caller) | none | x_prep_scrublet_check (layouts) | none | x-prep-scrublet GPU side |

## Credit scorecards and inference statistics (2026-11-29, lane scorecard-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `woe_binning`, `woe_transform`, `select_features_by_iv` | prep (scorecard-1) | fn-woe-binning (RECORD OWED) | yes (`<name>.call`) | `coverage-x_prep-scorecard-woe-{cpu,gpu}` | none | x_prep_scorecard_check (binning by hand) | test_scorecard | fn-woe-binning GPU side (SC_OP_BIN_FIT, SC_OP_BIN_APPLY) |
| `scorecard_points`, `scorecard_score` | prep (scorecard-1) | fn-scorecard-points (RECORD OWED) | yes | `coverage-x_prep-scorecard-points-{cpu,gpu}`, the WoE arms | none | x_prep_scorecard_check (pdo_odds scale) | test_scorecard | fn-scorecard-points GPU side (SC_OP_POINTS) |
| `population_stability_index`, `characteristic_stability_index` | prep (scorecard-1) | fn-stability-index (RECORD OWED) | yes | `coverage-x_prep-scorecard-psi-{cpu,gpu}` | none | x_prep_scorecard_check (PSI by hand) | test_scorecard | fn-stability-index GPU side (SC_OP_PSI) |
| `ks_2samp`, `scorecard_ks` | prep (scorecard-1) | fn-ks-2samp (RECORD OWED) | yes | `coverage-x_prep-scorecard-ks-{cpu,gpu}` | none | x_prep_scorecard_check (exact p by hand) | test_scorecard | fn-ks-2samp GPU side (SC_OP_KS) |
| `logistic_inference` | prep (scorecard-1) | fn-logistic-inference (RECORD OWED) | yes | `coverage-x_prep-scorecard-llf-{cpu,gpu}` | none | x_prep_scorecard_check (intercept-only) | test_scorecard | fn-logistic-inference GPU side (SC_OP_LOGIT) |

## Records to take at the release (named, not recorded here)

1. `python -m mojolearn verify`. The public endpoints include the 27 `mojolearn.Sequential.<method>` rows above.
   The neural family's source closure changed, so every neural endpoint record is new for this release.
2. `python -m mojolearn verify --lanes sequence-blocks-cnn1d,sequence-blocks-resnet1d,sequence-blocks-inceptiontime,`
   `sequence-blocks-gru-lengths,sequence-blocks-lstm-lengths,sequence-composed-transformer,sequence-composed-mamba1,`
   `sequence-composed-mamba2,sequence-composed-mamba3,sequence-composed-recurrent,sequence-composed-conv1d`
   on every vendor and the CPU column.
3. `python -m mojolearn verify --recipe example:<name> --self-test` for the 8 shipped recipes on every device.
4. `python -m mojolearn verify --self-test` ("THE VERIFIER WORKS").

## Gaps to close before the names leave api_exclude

- Sabotage arms: pools, containers (branch / concat / residual_block / parallel / gated / multiply), activations,
  rms_norm, rotary, embedding, attention, the recurrent cells without lengths.
- Verify lanes: avg_pool1d, gated, gelu, multiply, embedding, rnn, batch_norm2d, lm_head.
- An estimator `lengths` boundary test.
- Every GPU column named above, on the L40S.

## Imported tree models (2026-11-29, lane gbdt-import-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `ImportedTreeModel(model_file=, model_str=, format=, numeric_mode=, device=)`, `predict(X, output_margin=, pred_leaf=, iteration_range=, raw_score=, start_iteration=, num_iteration=, missing=, validate_features=, strict_shape=, ...)`, `close` | trees (gbdt-import-1) | trees-import-model (RECORD OWED) | yes (`ImportedTreeModel.predict`, `ImportedTreeModel.close`) | `coverage-xtrees-tree-import-{fold,lgb-le}-{cpu,gpu}` | none | xtrees_tree_import_check | test_trees_import | trees-import-model GPU side (xtrees/tree_import_device.mojo: the margin, transform and leaf kernels) |

## SHAP interaction values; TreeExplainer over imported models (2026-11-29, lane shap-interact-1)

| name | family (lane) | verify lane | endpoint row | sabotage | recipe | native case | boundary | GPU owed |
|---|---|---|---|---|---|---|---|---|
| `TreeExplainer.shap_interaction_values(X)`; `TreeExplainer(ImportedTreeModel, data=None)` | trees (shap-interact-1) | trees-shap-interactions (RECORD OWED) | yes (`TreeExplainer.shap_interaction_values`) | `coverage-xtrees-shap-inter-half-{cpu,gpu}`; `coverage-xtrees-tree-import-fold-{cpu,gpu}` now also move LightGBM's float-float margins | none | xtrees_shap_interactions_check | test_trees_shap_interactions | trees-shap-interactions GPU side (xtrees/shap_device.mojo interaction kernels, xtrees/tree_import_shap_device.mojo) |
