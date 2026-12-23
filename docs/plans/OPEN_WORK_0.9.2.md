# Open work for 0.9.2: everything that is waiting, in one place (started 2026-12-22)

Andrew, 2026-12-22: "if there are other things important that you are waiting on doing please add those to a
planning document as well". This is the one list. It is kept current: an item leaves only when it is done (with the
commit) or Andrew retires it (with his words). Each line says where the detail is. Nothing here is a release date:
Andrew says when to release, and the order is depth before expansion ("absolutely would not rush 0.9.2").
The running record of each session is outside the repo (`~/mojolearn-evidence/HANDOFF_*.md`,
`~/mojolearn-evidence/briefs-20261221/FOLLOWUPS.md`); what matters from them is copied here.

## A. The integration branch must compile and run (in progress)

1. Compile tier, round 3 (2026-12-22, at a761838355, with verify's tables as data): host identical ALL 30 libraries
   built; NVIDIA target (sm_80 fast) ALL 29 built; AMD target (gfx942 fast) 28 built, `cluster` crashes the compiler
   (LLVM AMDGPU pass "SI Fix SGPR copies" recursing on FlowSOM's `fs_mst_kernel`, changed 2026-12-20; the same crash
   in round 2). The compile-fix lane restructures the kernel (same tree, same bits) and writes the reproducer and ask
   for Modular as a local file. Then one more compile tier (only `cluster` for gfx942 rebuilds; the rest is stored).
   Tooling to fix: a truncated unit log must always keep the lines around "Stack dump".
2. The full `main` tier. FIRST RUN 2026-12-22 at f3d45a9a58 (round 4): the compile tier is GREEN on all three
   targets (host, NVIDIA target, AMD target; the FlowSOM kernel fix got past the AMD backend crash); native checks
   914 of 958 PASS, 44 FAIL (4 compile errors in check programs; crashes in the ensemble / meta / forest checks,
   neighbors graph, ONNX-ML round trip, label dtype after load, lifetime checks and others); the C adapter's replay
   crashed (signal 4) after 1,813 cases with 70 failed; the verify smoke did not get its turn. Fix rounds until green. Then audit-and-fix lanes
   on everything that ran for the first time (about 50 lanes of work have never run).
3. Evidence still owed for verify's tables as data (`REFERENCE_ALIGNMENT_2026-12-21.md`, the four conditions):
   proven: equivalence of all 4,087 lanes; a fixture edit rebuilds no product library. NOT yet: the failure tests
   (missing, corrupted, incompatible, substituted tables: `verify_data_check` and 7 fault arms), the installed-package
   smoke with tampered tables, the run-time cost (no load at import, fit or predict), the release seal at a freeze.
4. Then: merge the integration branch to main (it has never been green; main still holds 0.9.1).
5. Box tooling doubts to check on the first runs: `stop_fast_units` needs `ps` on the box image; `summary` / `wait`
   end on the job's own end; busy cores of the box against the plan.

## B. Alignment defects, in the order Andrew set (in progress: lanes w600, w601, w602)

Plans: `PYTORCH_ALIGNMENT_2026-12-21.md`, `SCIPY_NUMPY_ALIGNMENT_2026-12-21.md`, decisions in
`REFERENCE_ALIGNMENT_2026-12-21.md`. Every fix lane gets a separate audit-and-fix lane.

1. PyTorch Sequential chain (Task S): S1 `parameters()` handles (running), S2 cross-entropy (running), S3 schedules
   and positional arguments, S4 declarations (`nn.Sequential(nn.Linear(...))`, option D), S5 initialization, S6
   `compile` renamed `configure`, S7 the Tensor wrapper.
   STATE 2026-12-22: S1 and S2 are written and audited on lane/w600-nn-s1 (d07bb87393; merges after the Session
   lane): the bound optimizer steps the model's own storage in place on the CPU library (no copy, transfer or
   allocation per step), binding is a construction parameter `module=` in every language, optimizer copies are
   refused in the core, one optimizer over several models, per-class cross-entropy weight in `configure`.
   STATE 2026-12-22 (lane w605, lane/w605-device-bound-step; written, NOT yet compiled or run, its audit lane
   next, its first GPU run the release's): THE GPU STEP runs inside the model's own library on its training-session
   device buffers, on every column the same body (sequence/model_live_step.mojo: the compiled fit's op_opt,
   lamb_core, adafactor_update, clip and unscale), with each optimizer's state in one block there
   (sequence/model_live_device.mojo, _host.mojo): a device gradient moves nothing; parameter groups over models in
   every language (`groups=[ParamGroup(...)]`); one model accepted where the list is taken (`module=model`).
   AUDIT 2026-12-22 (lane w605a, same branch): SGD / Adam / AdamW have one element body
   (sequence/opt_torch_body.mojo: op_opt, the standalone oracle and the bound step; bits change for the compiled
   fit's three); a bound trio uses the standalone bias corrections (bound == over arrays); the clip makes no wait of
   its own; the one-state C entries and free lock an optimizer's held models; groups= on Adam / AdamW too. OWED, with
   their reasons ((a), (d) and (f) done by lane w703a, 2026-12-26: written, NOT compiled or run): the member-case twin
   of the verify tests of a caller's DEVICE gradient (identity.sequential-parameters-live.sgd.lent and
   .grad-scaler.lent) needs the C case runner to make a device array, which is new C (Andrew's word); (b) done (array form lane w667, over a model lane w703: every optimizer's
   groups are update ranges; RAdam and Adadelta step a model; joined with the NN branch); (c) the standalone optimizers'
   GPU kernels (training/checks/optimizer.mojo adam_update_kernel, sgd_update_kernel and their gated forms, with the
   contract's inline fault seams) and adam_lanes (training/optimizer_host_rows.mojo, the SIMD schedule twin checked
   against the oracle) still spell the contract's statements themselves, and the compiled fit's own clip
   (autograd/nn_optim.mojo NnTrainLane) keeps its flat fold where the bound and the array optimizers share the contract's
   order (autograd/optim.mojo clip_tensors_norm); (e) the
   compiled fit's bias corrections are a running product (sequence/recurrent.mojo opt_scalars, the AMP cell's
   op_amp_prepare), the standalone's are powers by squaring (training/checks/optimizer_contract.mojo pow_int_f32):
   from step 4 the fit's Adam differs from the same Adam over arrays in the last bit of its step scalars.
   S6 MODEL STATE, 2026-12-23: written by lane w677, audited and fixed by w677a on lane/w677-nn-state-dict-init
   (state_dict / load_state_dict in PyTorch's keys, order, shapes and words; num_batches_tracked; Sequential record
   version 6 storing each record's module index and count). Its two leftover tasks (a: one save / load pair; b:
   upsample3d into upsample) were done by lane w685 (2026-12-23, same branch; docs/TOMBSTONES.md has both; its
   audit-and-fix lane follows) and are removed from this list. Audit w685a (2026-12-23, same branch) fixed what it
   found (capi/removed_names.mojo, the Mojo adapter's save_bytes, the retired query 24's refusal, the parity_a
   suites' configure objects) and left three items, each to start now:
   d. LanguageModelTrainer's `export_checkpoint_binary(path)` / `from_checkpoint_binary(path)` into `save(path, *,
      format='json')` / `load(path, ...)`. NOT folded by w685a, by reading the bodies: the JSON save answers None
      (training/byte_lm_member.mojo `byte_lm_trainer_export_checkpoint`) and the binary save the file's SHA-256 (a U8
      text RESULT field, `LM_Q_EXPORT_CHECKPOINT_BINARY`), so one `save` changes a public answer (None for both,
      dropping the digest, or the digest for both, which also asks whether Sequential.save answers its digest: it
      computes one, `save_checkpoint_sha256`); AGENTS.md "No duplicates" counts names with different answers as no
      duplicates and lists an interface-changing merge for Andrew first. The decision for Andrew: which answer.
      Then the work, all in one lane: lm_byte.json (save gains keyword-only `format` 'json' / 'binary', one output
      form; export_checkpoint_binary's row removed, query 13 retired; LanguageModelTrainer.from_checkpoint_binary's
      estimator removed: table_order.txt base 463 -> 462), load reads the format from the file's first bytes (one
      small read per load; no parameter) or takes `format=` through byte_lm_schema.mojo `byte_lm_source_hook` into
      NEW word 9 (1 JSON, 2 binary: `_restore_trainer`); capi/removed_names.mojo rows; tombstones with patches (both
      names are on main); every caller: tests/native/parity_a_lm_check_suite.mojo, tests/native/release_byte_lm.mojo,
      core/multi_gpu_evidence.mojo, core/schema/verify_lanes.d/cover2.json (identity.cover2.byte-lm.from-checkpoint-
      binary), tools/ops/verify_coverage_exempt.tsv, docs-site language_models.md and cross_vendor_training.md,
      CHANGELOG and docs/MIGRATION_0.9.2.md.
   e. upsample of a number with 'nearest' on an input not known when the layer is added keeps the 1-D / 2-D record,
      so a volume reaching it at the build is refused (naming the triple, 'trilinear' and dims=3) where PyTorch's
      Upsample(scale_factor=2) runs on any rank. Late choice needs one of: the build rewriting that record to the 3-D
      one once the sample shape is known (autograd/sequential_describe.mojo beside `seq_check_declared`, the 3-D
      record kept from `seq_upsample_by_rank_words` in SeqDesc: a store layout and version bump), or the 1-D / 2-D
      record's shape, forward and backward taking a volume with the 3-D nearest kernel (autograd/nn_conv_blocks.mojo
      `nnc_shape` LAYER_UPSAMPLE and its CPU / GPU forward and gather: one rank compare per layer per program build,
      never per element). No layer has a late rank today (conv / pooling are per-rank methods; the Upsample
      specification chooses when added), so neither is a confined change; written here with its files.
   f. The two restore patches the tombstones owe (experiments/removed/SEQUENTIAL_SAVE_CHECKPOINT_EXPORT_FROM_CHECKPOINT
      .patch and SEQUENTIAL_UPSAMPLE3D.patch; the names were public on main, 0.9.1): the orchestrator writes each with
      the git command in its docs/TOMBSTONES.md section (lanes do not redirect) and adds its removed_patches.tsv row.
   c. `global_max_pool` stays beside `adaptive_max_pool`: it is graph pooling over a graph's nodes (one row per
      graph), another answer than adaptive pooling over a spatial axis (PyTorch Geometric's `global_max_pool`, a
      reference with its own name); written in `NO_DUPLICATES_2026-12-20.md` (audit w677a).
2. PyTorch Session chain (Task N): N1 weight layouts, N2 cross-entropy, N3 `backward` accumulates (running); N4
   positional arguments; N5 the eight Session defects (attention weight transposed, no gradient to `h_0` / `c_0`,
   1-D `tensor` as a column, `argmax` / `argmin`, `pad`, `take`, `flatten`, `equal`); N6 the rest.
3. PyTorch others: task O (optimizers: `ConstantLR`, `OneCycleLR` momentum, Adam's argument order,
   `clip_grad_norm_`), task L (layers' positionals, `batch_first` both with PyTorch's default), task I
   (`mojolearn.nn.init`), the `nn`, `nn.functional`, `optim` modules, V1 (training behaviour against pinned PyTorch
   fixtures: loss per step and final weights per optimizer), V2 (verify tests for the 37 Session operations with
   none), U (the UNet verify test).
   Task I written by lane w682, audited and fixed by lane w682a (branch lane/w682-nn-init; merge note
   ~/mojolearn-evidence/w682/merge_note.md): owed are its first generators, compile and runs. Its two items are fixed
   in the sources: C++ lends a required in-place array as the writable mojolearn::InOut (cpp_template.py,
   mojolearn.hpp, language_facts.json), so `clip_grad_norm_` and every `nn.init` function are offered in C++; and
   tools/oracle/gen_generator.py names nn.init's functions in torch's order (the generated
   checks/oracle_fixtures/generator/Generator.oracle's `call` header changes at its next offline regeneration, which
   needs torch: its consumer reads no method name). Lane w682b fixed the writable arrays in every language (merge
   note ~/mojolearn-evidence/w682/merge_note.md; the rule per language in src/capi/tests/stand_in/language_facts.json):
   Rust's `ArrayMut` (a shared slice where the core writes no longer compiles; `ArrayRef::inout` removed), R / MATLAB /
   Lean fresh buffers with the values returned and no `out=`, Python's read-only refusal, and the default `a` judged
   (kaiming-uniform.default-a / .a-none, arm w682b-init-kaiming-default-as-none). Lane w682c did w682b's two tasks:
   THE WRITE-BACK (core/admission_array.mojo `admission_write_back`, core/function_call.mojo, core/member_array_block.mojo:
   an in-place array of any layout is written, a layout-copied one through a private C-order copy written back after
   the call succeeds; R's aperm and MATLAB's permute deleted; verify lanes identity.nn-init.constant.column-major-rank3
   and five more, arm w682c-write-back-last-slice-dropped, member cases member_cases_w682c.json) and the Mojo adapter's
   writable form (function_call_in_place's `mut` list, function_call read-only; WritableMatrix for a method's inout
   arrays); audit w682d: the success-only write-back, the aliasing and overlap refusals, the dirac rank-3 lane, Rust's
   FunctionArray by path, MOJOLEARN_FUNCTION_WRITES_IN_PLACE. Owed for all of task I: the
   generators, the compile and the runs (merge note ~/mojolearn-evidence/w682/merge_note.md).
4. SciPy / NumPy tasks in order: T2 `bootstrap` / `permutation_test` to `stats` (running); T3 `linalg` follows SciPy
   (`qr`, `svd`, singular `solve` raises, empty and stacked input, `expm` size) with the bf16 consolidation (one
   rounding rule: nearest-even keeping subnormals); T1 `minimize` bounds on the one L-BFGS body, options, `linprog`
   NaN check and marginals; T12 ndimage names with bool results; T5 `fft` follows SciPy, `fftshift` keeps dtype;
   T4 `cumsum` / `cumprod` dtypes; T6 signal windows, `gust`, two-sided `istft`, exact integer convolve; T7
   Mojolearn's parameters keyword-only everywhere; T9 float64 ranks, frozen distributions; T11
   `RandomStream(seed=None)` the fixed seed 0; T8 bool input to `special`; T14 `LinAlgError` reaches Python as
   `LinAlgError`; T13 generator and docstrings; T10 fault arms last.
5. scikit-learn: the 12 existing estimators that refuse parameters which change the mathematics (309 refused
   parameters; `CAPABILITY_AUDIT_2026-12-21.md`), before any new estimator.
6. Later audits, not started: statsmodels, CatBoost and Hugging Face forms; the 208 PyTorch verify-coverage cells
   still "not determined"; LAMB and Lion against their reference packages (not installed here).
7. For every change: `docs/MIGRATION_0.9.2.md` (renamed, moved, changed default) and each intentional difference
   stated in the public docstring. Both documents are owed whole before the release.
8. SpectralEmbedding sign rule (audit w674a, 2026-12-23). scikit-learn 1.9 applies `_deterministic_vector_sign_flip`
   (sklearn/manifold/_spectral_embedding.py:473; sklearn/utils/extmath.py:1267) to the embedding on every route,
   AFTER the division by sqrt(degree): each column's largest-magnitude entry (the first on a tie) made positive.
   Mojolearn: the direct route (k == n - 1) signs the Laplacian eigenvector BEFORE the division (the dense eigh's
   sign_flip_kernel, x_decomp/eigh_ops.mojo, through DevExec.eigh_into and its host twin eigh_op_sym_host), the same
   answer only when the largest entry keeps its rank after the division; the Lanczos route has no rule on the
   embedding (spectral/IDENTICAL_SPECTRAL_CONTRACT.md, rule (d)). The task: one device pass over the gathered
   embedding (spectral/impl/preprocessing/detail/spectral_embedding.mojo `compute_eigenpairs_keep`, after
   `embedding_gather_kernel`: per column the first index of the largest |value| by a fixed-order reduction, then the
   column times that entry's sign) and its host twin (spectral/host/spectral_oracle.mojo `oracle_embedding_capped`,
   after the division), applied only to SpectralEmbedding fits and manifold.spectral_embedding through one request
   word resolved once per fit (not to SpectralClustering, whose kept prediction state must stay consistent with its
   embedding; not to UMAP's spectral start, which umap-learn does not flip; not to DiffusionMap / DPT), both columns
   in one order, bits change for those two names; then rule (d) of the contract and both docstrings; re-work
   identity.judged.spectral-embedding and identity.judged.spectral-embedding-fn (the same answer on their fixture)
   and add a judged test on the Lanczos route (n > k + 1). Not done by w674a because it is not confined to one body:
   a new device reduction kernel and its host twin on every SpectralEmbedding route (dataset, graph, dense, rbf, knn,
   resident) and a request word through the member, none of which this lane can compile.

## C. Fault coverage and verify (in progress: lane w598)

Plan: `FAULT_COVERAGE_MAP_2026-12-21.md` (1,177 public names).
1. T0 DONE (lane w598, merged 2026-12-22): every fault arm names only real verify tests (570 named an unknown
   one, now 0; 1,990 of 1,998 reach a test); the apply check fails on an unknown name; the runner refuses before any
   build. LEFT: 8 arms with no lane (`nn_composed_group_state` cpu / gpu, `scaler_fit_impl`,
   `sequential_inputs_impl`, gbdt `host_eval_dim_plane`, `native-sequence-release`, `stream_fit_val_ahead` cpu / gpu):
   each needs a verify test that runs its body; per-arm test choices were made by reading and are proven only when
   the arms run at the release.
2. The 360 names that are ARMED BUT NOT JUDGED (an arm moves the digest, no verify test checks a value; 313
   estimators, among them LinearRegression, Sequential, SGD, Adam): each gets a judged answer. This is reference
   correctness, the verdict that is weakest today.
3. 172 names with a lane and no arm; 46 covered only by a native check; per-unit tasks in the map's part (c), each
   changing one unit's verify data and patches (no product rebuild).
4. Duplicates to remove after T0: 37 patches named by both a verify arm and a native row; 5 pairs on the same line.
5. Define-based fault arms still compiled into 162 product files (editing one rebuilds a product unit):
   `DEFINE_ARMS_PLAN_2026-12-21.md` (conversion to patches, family by family; 14 families in no lane yet; 54 fault
   defines named nowhere: prove dead and delete, one at a time).
6. The verify runner stays in the front library; it moves only if measured to cost (baseline: 11,629 lines, 13
   modules, also compiled into the evidence unit).
7. (lane w644 / audit w644a, 2026-12-23) Native rows to REMOVE after the first fault run, each once its verify arm
   reads CAUGHT (kept until then so no proven arm is lost): the five covariance rows (faults-covariance-lw-delta,
   -oas-den, -shrunk-keep, -loglik-term, -empirical-divisor) and faults-core-formats-nifti-scl-inter, whose patches
   the lane-w644 arms reuse, and the native rows of the 37 audit-w644a arms that reuse a native patch (ecg, survival
   time-varying, portfolio CVaR, signal CSP / multitaper / Lomb-Scargle, stats-t-ppf-dof, lm3-plan-head-dim, combat):
   each such arm's note in `tools/identity_lanes/coverage_sabotage.tsv` names its native twin. Then the remaining
   list, `FAULT_COVERAGE_MAP_2026-12-21.md` "Coverage on 2026-12-23": 110 names with a test and no verify arm
   (`fault_coverage_remaining_2026-12-23.tsv`; the one definition of armed is `native_fault_runner.py armed_tests`).
8. (audit w684a, 2026-12-23; lane w688 the same day: units trees, kernel and prob DONE, 30 names judged, their entries
   removed below; their audit-and-fix lane w688a done the same day; lane w692 the same day: unit meta DONE, 12 judged and 3
   recorded with their exact obstacle; unit lmtok DONE, 6 judged with lm_corpus.prepare and 1 recorded; unit lmbyte DONE, 4 judged; unit lmcausal DONE, 6 judged and
   2 recorded; its audit-and-fix lane w692a the same day: a NAMED estimator oracle added to the generators, the three
   conformal estimators and HFConfig / HFConfig.from_json judged by it, so meta 15 of 15 and lmcausal 8 of 8; left in the
   four units: lm_corpus.require_vocabulary, with its exact obstacle) Judged answers for the six remaining units: READY TO
   START, one lane per unit, each then its own audit-and-fix lane. 174 names are ARMED, NOT JUDGED outside the twelve units done by lanes
   w666 / w668 / w674 / w681 / w684 / w688 / w692 (counted from `fault_coverage_map_2026-12-21.tsv`: the status field, by the unit
   field). Each lane follows the model files `src/core/schema/verify_lanes.d/judged_prepsel.json` (estimator tests:
   `expect`, `expect_attributes` with `"shape": []` on scalars) and `judged_metricsfn.json` (function tests: `expect`
   lists, `"verify"` with makes passed by reference, an after call's own `expect` for a state answer), the standard of
   the dated sections of `FAULT_COVERAGE_MAP_2026-12-21.md` (every answer worked by hand in exact fractions FROM THE
   PRODUCT'S CODE, tolerances derived, settings the schema admits, one fault arm per answer in the function's own
   arithmetic, `git apply --check --directory=src`, one row per patch), new tests in
   `verify_lanes.d/judged_<unit>.json`, arms in a `# ---- lane <id>` block of `tools/identity_lanes/coverage_sabotage.tsv`,
   the unit's map rows updated. The units and what each will find hard:
   - stats (52): MCMC samplers (RandomWalkMetropolis, HMC, NUTS, MCMC) are seeded draws: judge a fixed point (a point
     mass or a posterior whose every step is accepted at the same place) or a draw-free statistic; causal learners
     (S/T/X/DR, IPW, matching) on two-row-per-arm data whose effects are exact; copulas at closed-form CDF points;
     kriging and the variogram on 3 to 4 points (exact solves); GEE / MixedLM / MixedGLM / NonlinearMixedEffects and
     the families at a saturated or balanced design; survival fitters (Kaplan-Meier, Cox, Aalen-Johansen, Fine-Gray,
     the AFT family, RandomSurvivalForest) on 3 to 4 subjects with hand-countable risk sets; Sobol / Halton's first
     points exactly; mcrisk, chem fingerprints, ballistic_trajectory, read_nmtran, logistic_inference.
   - series (41): the Kalman family (Kalman, Extended, Unscented, LinearGauss, BearingsOnly) on scalar models whose
     gains are rational; ParticleFilter is seeded (a one-particle or degenerate-noise fixture); ARIMA-type fits
     (AutoARIMA, VAR, GARCH, ExponentialSmoothing, Croston x3, STL, Prophet, Pelt) where the optimum is closed form;
     the spherical harmonic transforms by a round trip; signal filters (cheby1 / cheby2 coefficients at a known order,
     sosfiltfilt, istft, spectrogram, online_changepoint_detection); the neuralops graph convolutions and their
     backward by a 2-node graph with exact sums; medimg registration by an identity or one-voxel shift.
   - nnsession (38, plus ParamGroup shared with nnlayer): every optimizer and schedule (Adam, AdamW, SGD, RMSprop,
     LAMB, Lion, Adagrad, Adafactor, NAdam, Adamax; StepLR, ExponentialLR, OneCycleLR, Warmup*, ConstantLR,
     ConstantWithWarmupLR) after ONE step on a one-weight model, worked in closed form; seeded neural training needs fixed-point
     or closed-form fixtures (a zero gradient, a quadratic loss); the Mamba / Transformer blocks, states and decode
     sessions on a tiny width with weights set to identity or zero; gradcheck and rms_norm_backward exact.
   - nnlayer (25, plus ParamGroup): each layer's forward on weights set by hand (Conv, ConvTranspose, the pools, the
     norms, Embedding, Upsample, Dropout2d in eval, GCNConv / SAGEConv on 2 nodes, BasicBlock / UNet / MoEBlock /
     AFNO2D / Sequential / LanguageModel with identity or zero weights): exact sums and means.
   - nnmodels (16): the MLP / RNN / GRU / LSTM classifiers and regressors are seeded training: zero-iteration,
     constant-target or separable fixtures whose answer does not depend on the draws; the Theta family, ETS and ARIMA
     on series whose fits are closed form.
   - (lane w692 and its audit w692a, 2026-12-23: units meta (15 of 15), lmcausal (8 of 8) and lmbyte (4 of 4) DONE; lmtok
     6 of 7 with lm_corpus.prepare. The named estimator oracle (tools/ops/gen_member_schema.py lane_expect_oracles,
     tools/ops/gen_verify_table.py oracle_lines: {"name": a RESULT field, "values": the field whole, "atol"}) is in, and
     every later unit's lane may use it for an answer that is not a call's first numeric field.) Left of them, ready to
     start: lm_corpus.require_vocabulary (its output is the caller's own handle: a form that judges a given-param handle
     without freeing it, or a refusal test of a mismatched record; its map row holds the exact obstacle, file:line);
     CrossConformalRegressor's predict_interval interval (its fold aggregate is judged; the interval can now be judged by
     name in the same form as the split conformal tests); HashingVectorizer's hashed columns other than 0 (a MurmurHash3
     worked by hand).
   - nnscvi (1): SCVI is seeded variational training: a zero-epoch or fixed-point fixture, or its exact obstacle.

## C2. The one-time cross-vendor test (Andrew, 2026-12-22)

Ad hoc, never part of a release: an NVIDIA GPU and an AMD GPU train one model AT THE SAME TIME (not two NVIDIA, not
one after the other), and the evidence is stored in the repository (`docs/verification/cross-vendor-training.json`).
State on 2026-12-22: the test exists (`tools/ops/cross_vendor_once.sh`, `docs/verification/CROSS_VENDOR_ONCE.md`;
AGENTS.md part 2) but it has NEVER BEEN RUN (no record in the repository) and its model is two small distributed
programs, NOT a transformer. Andrew: "it should be for transformer training".
1. Lane w604 (started): the test's required case trains one causal transformer language model with two workers
   joined to one Coordinator; the compare checks two different vendors, that the roles overlapped in time, and four
   equal digests (both workers, both one-process references); a no-GPU rehearsal mode; then its audit-and-fix lane.
2. The orchestrator runs the rehearsal on the laptop / CPU box, then the real run on the NVIDIA pod and the AMD
   droplet together (needs the AMD-target and NVIDIA-target libraries to build at that commit), and commits the
   passing record. It is run once, on Andrew's request (this is that request), and again only when he asks.

## C3. Evidence for the paper's claims: in the repository, in the release archive, the right kind of test (Andrew, 2026-12-23)

Andrew, 2026-12-23: "can we make sure in 0.9.2 we do this properly with tests and the evidence stored directly inside
of mojolearn"; the two experiments below are "AD HOC. THEY SHOULD NOT ... be in verification and part of ci cd. ONE
TIME ... RUN ONLY"; the model imports are cheap and belong in CI; "does any of our evidence not show up in zenodo?".

THREE TESTS, TWO KINDS:
1. AD HOC, run once on request, never by verify, a release, CI or a box tier; the record committed in the repository
   BEFORE the release commit so the release archive holds it:
   a. BITWISE-IDENTICAL RESULTS ACROSS PROGRAMMING LANGUAGES AND GPU AND CPU VENDORS (the paper's ten-language row,
      dropped from the milestones table for 0.9.1 because no results were recorded anywhere; it returns with 0.9.2).
      To build: one command (like `tools/ops/cross_vendor_once.sh`) that runs the SAME set of cases from every
      language's installed package (Python, C, C++, Rust, Go, Julia, MATLAB, R, Mojo, Lean) on the CPU, an NVIDIA GPU
      and an AMD GPU (and Apple), collects each language's output digests, and requires them all equal; the record
      `docs/verification/cross-language-identity.json` (commit, date, per language and device: versions, digests,
      status); only a passing record is written. NOT STARTED: a lane writes it, an audit lane follows, the
      orchestrator runs it once.
   b. JOINT NVIDIA PLUS AMD TRAINING (the paper's 0.8.15 row): `tools/ops/cross_vendor_once.sh`, now training a
      causal transformer (lanes w604 + w604a, merged); record `docs/verification/cross-vendor-training.json`. NEVER
      RUN YET. Order: rehearsal on the laptop's Apple GPU, then the one real run on an NVIDIA and an AMD machine at
      the same time, the passing record committed. Section C2.
2. IN CI AND IN EVERY RELEASE'S VERIFICATION (cheap): MODEL IMPORT (ONNX exported from PyTorch; Hugging Face
   checkpoints and tokenizers): the three packaged pretrained networks (MNIST, MobileNet V3 Small, BERT-Tiny pinned
   to its Hugging Face revision; `python_capi/mojolearn_capi/models/`), the ONNX read / write lanes and the Hugging
   Face tokenizer and causal-LM lanes are verify lanes; their references live in `src/core/verify_references/` and
   their verdict rows in `docs/tests/latest/`. TO CONFIRM AT THE FIRST GREEN RUN: each of these lanes has a recorded
   reference on the CPU column and a fault arm, and runs in the `main` tier (today the `main` tier's verify smoke is
   one unit; the model lanes must be in what CI runs, not only in the release's full verification). The CPU column
   can be recorded as soon as the branch's units pass on the box.

WHAT A RELEASE ARCHIVE (AND SO ZENODO) HOLDS. Zenodo archives the GitHub release's source archive, which leaves out
every path marked `export-ignore` in `.gitattributes`. Measured on 2026-12-23 at lane/w506: 19,955 tracked files,
106 NOT in the archive:
- 56 under `bench/results/` (bench_board 24: the measurement boards; paper_compare 11; opponent-archive 9;
  runpod_leases 4; dataset_store 4; board_best_ever 2; two index files): MEASUREMENT EVIDENCE IS NOT IN ZENODO.
  (`bench/results/release089` and `parallel-next` are kept in.)
- 49 Mamba test fixtures (`src/checks/native_tests/fixtures/mamba/`, 60 MB: fixtures, not evidence).
- 1 `experiments/six_lane_integration/build_coverage.json`.
IN the archive, whole: `docs/tests/latest/` (2,098 files: every test's verdict), `docs/verification/`,
`src/core/verify_references/` (the identity references), `experiments/removed/` (2,592 restore patches),
`docs/measurements/`. Nothing git-ignored is evidence the repository claims (ignored evidence lives in
`~/mojolearn-evidence` and R2 and is not cited as being in the repository).
LANE w621 (2026-12-23): the map is `docs/verification/PAPER_EVIDENCE.md` with `paper_evidence.tsv` (35 rows, its run
list in order); (ii) is `tools/tests/test_evidence_in_archive.py`; the model-import lanes (49) run in the `main` tier's
verify smoke (listed once, as data, in `src/capi/tests/verify_smoke_lanes.txt`; a lane with no reference is REFERENCE
OWED in the smoke's row), each with a fault arm; `/verification/records/* export-ignore` removed. Audit w621a: the
archive test follows `git archive` (a directory's rule), `docs/measurements/` is not an evidence home (Andrew decides
whether it leaves the archive), the run list corrected (`--full-verify`, fault arms at the release). Not yet run.
TO DO: (i) Andrew decides whether the measurement boards under `bench/results/` go into the archive (they were
excluded on 2026-10-08 for a 24 MiB cap of the release legs' tree archive: 21.7 MB today); (ii) a tool test that
FAILS when any file under an evidence home (`docs/verification/`, `docs/tests/latest/`, `src/core/verify_references/`,
`experiments/removed/`, `experiments/tombstones/`, `docs/measurements/`) is git-ignored or export-ignored, so
evidence can never silently fall out of the archive; (iii) the release checklist compares the release's source
archive with the evidence homes before publishing.

## D. Cross-language device interoperability and Python's remaining work (planned, after B)

`CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md`: GPU buffers in every language through one device execution
interface; AnnData / MuData string and mask work out of Python; MAX and Torch copy and synchronization claims
corrected, then measured; the four framework workflows tested in every language.
Added 2026-12-22: the single-cell workflow is planned AND executed in the core (today Python interprets the plan);
a native AnnData-compatible container (`X`, `obs`, `var`, `obsm`, `varm`, `layers`, `uns`, `obsp`; sparse and dense;
borrowed buffers) with `read_h5ad` and a new native `write_h5ad`, so a complete AnnData workflow runs in Rust, Go,
Julia, MATLAB or C++ without Python; Python keeps its AnnData integration as packaging only. Lane w603 (audit and
fix) started 2026-12-22; optimizer binding in every language is in lane w600a. w603's inventory is
`cross_language_parity_2026-12-22.tsv`; it fixed the boolean mask, the autocorr columns, R's empty optional output and
the overstated texts, and wrote the designs and lanes L2-L10 (files named) into the plan; L3 waits for w600a / w601a
(it edits `nn_session.json` and `session_member.mojo`).
Standing order (Andrew, 2026-12-22): every lane audits AND fixes; no lane only reports. The alignment audits of
2026-12-21 listed defects as tasks; each of those tasks is now a fix lane with its own audit-and-fix lane.
- (lane w687, 2026-12-23; settled by audit lane w687a) THE DEVICE RUN'S END-OF-CALL SYNCHRONIZE: NOT OWED. A device
  run given the caller's stream waits on it with one event (autograd/program_device_execution.mojo) and ends with the
  executor's one sync, which blocks the calling thread until every write of the call is done: the outputs are complete
  when the call returns, so a second event for the caller's stream would order nothing. Beside the sync stands the one
  condition that changes this: removing the sync (a stream-ordered release in DeviceExec) makes the second event
  REQUIRED in the same change. Judged on the GPU by L5's foreign-stream device-run lane.
- (lane w687, 2026-12-23) CATBOOST STATUS EVENT: xtrees/tree_import_device.mojo's hashing batch synchronizes twice
  because an old note said DeviceContext had no create_event (wrong: max 26.7.0 has it). Owed: on CUDA / ROCm, the
  status copy's completion as an event the host waits on (DeviceEvent.synchronize) in place of the first whole-queue
  synchronize; Metal keeps the synchronize (no stream()); a same-box A/B decides it (AGENTS.md part 3).
- (lane w691, 2026-12-23; written for its audit-and-fix lane; the two entries above it, the direct DLPack form in
  functions and the cross-language CPU DLPack element, are DONE in lane w691 and removed: plan
  CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, the L3 amendment's w691 note) WHAT IS LEFT OF THEM, after audit lane
  w691a (which did (1) and (2)): (1) DONE: Python lends too (`mojolearn.dlpack_lend`, `DLPackTensor`, the core's
  mojolearn_dlpack_lend over a host array), its runner runs the CPU DLPack element and its declaration is gone; only
  MATLAB declares it not applicable. (2) DECIDED: mojolearn_function_outputs and mojolearn_function_output_dtypes stay
  as they are in signature (mojolearn_function_call_form's body and the column forward of the sizing,
  core/column_forward.mojo column_call16, reach the other library through the exported outputs symbol; the Triton
  backend and the C runner function_smoke.c call outputs with dense host arrays); output_dtypes now refuses a strided
  / DLPack / device word in words naming call_form (it read such a word's element type as float32, silently), and
  call_form passes its element words to the shared body. (3) RUN OWED at the merge (the orchestrator):
  tools/ops/hand_numbers_slots.tsv records the verify C slot under its V3 names; the code holds V5 (23 entries):
  re-record with tools/ops/check_hand_numbers.py --record-slots HEAD.

## E. New capabilities (after B; depth first)

`CAPABILITY_AUDIT_2026-12-21.md`: linalg (general `eig`, Schur, Hessenberg, `lu` P/L/U, null space); the other
`minimize` methods, scalar minimization, root finding; `least_squares`, `curve_fit`, `nnls`; distribution functions
and the discrete distributions; `solve_ivp` on the existing RK45 / BDF; sparse Krylov solvers, `eigsh` / `svds` on the
Lanczos body; rank, k-sample, KS, normality and exact tests; Bessel functions; the six GP kernels and Matern's
general nu; HiGHS-class linear programming (toward SciPy's `linprog` default). scikit-learn's missing computational
names: GraphicalLasso(CV), Birch, FeatureAgglomeration, spectral bi- and co-clustering, MiniBatchNMF, NCA, NuSVC /
NuSVR, BallTree / KDTree, image feature extraction. Each: a parameter or variant of an existing body where one
fits, a judged verify lane, a fault arm, one library unit.

## F. Leftovers from finished lanes (small, owned, not to be forgotten)

- (lane w689, 2026-12-23) `selection='random'` is served for `Lasso`, `ElasticNet`, `LassoCV`, `ElasticNetCV`, the
  four `MultiTask*` forms and `lasso_path` / `enet_path` (item 1 of the lane; items 2 and 3, `early_stopping` /
  `average` of the SGD family and `early_stopping` of the MLPs, are served by lane w698). Owed by w689: (1) a random fit takes
  the in-place row form (`cd_update_coef_kernel`, six launches per coordinate on NVIDIA / AMD; the three-launch form
  on Apple) because the fused / two-step forms read each coordinate from the epoch's start buffer: a fused variant
  that reads the coordinate's newest word (a draw with replacement can repeat a coordinate inside an epoch) is a
  measured optimisation for the random path only (an opt-in define and an A/B; the cyclic default is untouched); (2)
  no deterministic fault arm exists for "the selection word ignored" (the cyclic order also reaches the orthogonal
  lanes' exact answer); the repeat lanes' cross-column digests cover it only as far as the stream's first epochs differ
  from 0, 1, ..., so an arm that ignores the word on BOTH columns at once can pass unseen. Audit w689a narrowed (2):
  the three same_as twins now run the same problem through another route or class (the weighted ElasticNet, ElasticNet
  with l1_ratio 1 on the Gram kernel, MultiTaskLasso), so a route or a class's schema row that drops the selection or
  the seed moves its twin (unless the dropped order equals the drawn one in all three epochs). (3) found by audit
  w689a, not w689's: a saved `Lasso` / `ElasticNet` model file (`mojolearn-cd-1`, core/native_archive_writer.mojo
  `native_archive_cd_members`) keeps alpha, l1_ratio, tol, fit_intercept and max_iter only, so a loaded model's
  get_params() shows the defaults of selection, random_state, positive, precompute and warm_start whatever was fitted;
  the fitted coefficients load right. The fix adds those words to the format's `hyper` / `meta` members (writer and
  reader in core/, a shared-core change that owes every family's rebuild: the orchestrator's call, with the next
  change to the archive format).

- (lane w665, 2026-12-23) `warm_start=True` is served for `RandomForest*`, `ExtraTrees*` and `RandomTreesEmbedding`.
  Owed, each refused in words until done: (1) `IsolationForest(warm_start=True)`: its member keeps the forest resident
  under a token keyed on the one borrowed training view and refits from it after an eviction, so a warm forest (two
  fits, two X's) needs the image's fit from a tree index, the member owning the compact forest and scoring it as an
  imported state does (IF_OP_FOREST_RUN), and `offset_` recomputed over every tree (docs/plans/refused_params_2026-12-23
  .tsv row isolation_forest.json 219); (2) `oob_score=True` while adding trees to a `RandomForest*`: an out-of-bag pass
  after the fit over the RF draws of every tree (the host oracle's `host_sampled_rows` arms and the device's), as
  `_et_oob` is for ExtraTrees: the exact piece is a compile-time RF-draw variant of the ExtraTrees pass's mask step on
  both columns (refused_params row forest.json 243); (3) DONE by audit w665a: a loaded forest warm-starts (the model
  file's optional `importance_accumulator`); (4) the gradient boosting estimators' `warm_start` (the four gbdt.json
  rows: adding stages, `_resize_state`); (5) (audit w665a) `oob_score=True` with `n_estimators` unchanged on a forest
  fitted without it: scikit-learn computes the out-of-bag score over the existing trees, here refused in words (the
  ExtraTrees pass could serve it from `_warm_plan`'s early return with the fit's X and y; the RF layout needs (2)).
- (audit w656a, 2026-12-23) SciPy's frozen distribution methods that have no function form here yet: `mean`, `var`,
  `std`, `median`, `support` (closed forms of the shape parameters, loc and scale: inf / NaN where undefined, as each
  distribution's `_stats` in scipy/stats/_continuous_distns.py), `interval(confidence)` (two ppf calls), `stats`,
  `moment`, `entropy`, `expect`, `rvs`. Owed, as function forms `stats.<dist>.<method>` of the one tail body and then
  as frozen methods through the schema: (1) the tail table's codes (core/special_tails_eval.mojo: 8 a distribution,
  all used since logcdf / logsf) widened to 16 a distribution, every `"operation"` of the six stats_<dist>.json files
  renumbered with it; (2) a method that takes no argument of its own (mean, var, std, median, support): every
  template's frozen emitter (plan.frozen_modules and the ten `frozen_*` functions) taught a method whose signature is
  exactly the held names, and gen_function_schema.py `frozen_problems` admitting it; (3) a pair answer (support,
  interval): the tail entry (core/special_tails_entry.mojo `_run`) minting two fields of one broadcast. `rvs` needs
  the seeded samplers (core/seed_none.mojo's group) and is the C9 capability.
- (audit w656a, 2026-12-23) The frozen form's call is checked against its function form's call record in the Python,
  Julia and C++ forms tests (they read stub_last_call); the Go, Rust, R, MATLAB, Lean and Mojo forms tests read no
  call record (their stub reaches no symbol outside the glue), so their frozen forms are compiled and constructed
  there only when a case is added that compares two answers of a stub function which echoes its call (stub.echo's
  "call" output) under a frozen form: owed with the stand-in's echo of a distribution-shaped function.

- (lane w652, 2026-12-23) `monotonic_cst` on the random-split route: `ExtraTreesClassifier` / `ExtraTreesRegressor` and
  `DecisionTree*(splitter='random')` refuse it by name. Owed: the ExtraTrees builder's constrained variant (a
  constrained candidate kernel beside `_score_to_candidate_body`, extratrees/impl/decisiontree/batched_levelalgo/
  builder.mojo :2235, per-node bounds in `EtDeviceLoop` :6677 and its host twin host_builder.mojo, the leaf clip),
  on the one body ensemble/monotonic_cst.mojo. Also owed with the trees' constraint: `ccp_alpha > 0` together with
  it (refused: `_ccp_prune` gives a collapsed node its unclipped mean; scikit-learn's pruned leaves keep the clipped
  node value).
- (audit w652a, 2026-12-23) `tree_` of a tree fitted with `monotonic_cst` differs from scikit-learn's where a node
  was clipped: ensemble/forest_member_run.mojo `_tree_arrays` folds the internal nodes up from the leaves
  (`_fold_tree_moments`), so an internal node's `value` is its unclipped mean (scikit-learn stores every node's value
  clipped into its bounds, `_tree.pyx:266-267`), a regression leaf's `value` is its moments' unclipped mean beside the
  clipped leaf it predicts, and a classifier's `impurity` is formed from the clipped leaf fractions (scikit-learn's
  from the class weights). Owed, with the `ccp_alpha` route above (the same missing piece): each node's bounds
  (Builder `mono_lo` / `mono_hi`, the host column's `_HostMonoTree.lo` / `hi`) and a classifier leaf's unclipped
  class-0 weight kept in the fit's export beside the node moments (a new export block, a store version and the
  model file's block), so `_tree_arrays` clips every node's value and forms the impurity from the true weights, and
  `_ccp_prune` gives a collapsed node its clipped value.
- `partial_dependence(method='auto')` is always 'brute' (scikit-learn: 'recursion' for trees); the inspection
  functions have no end-to-end judged answer.
- `cv_results_` (RidgeCV, RidgeClassifierCV) has no fault arm; RidgeCV with one alpha reports `best_score_` 0.
- RANSAC's infinite defaults are written `1e308` in the schema, not the schema's infinite-default form.
- TF-IDF converts its counts float64 -> float32 -> float64 around the device call (keep weights as float32 state).
- ETS re-estimates its parameters at every predict (estimate once, keep); KalmanFilter lacks pykalman's
  `filter_update`; a sparse-input case for the csgraph Laplacian; a verify test for reuse + refit with two devices.
- Softmax copies still outside the one body: neuralops edge and molecule softmax, the glm cuML kernel, the training
  LM vector rows, `nn_attention` / `nn_qkv` hardware max.
- `metrics.check_scoring` and the other 57 functions with no verify test (mostly diagnostics): judge or exempt each.
- `src/mixture/NOT_IMPLEMENTED.tsv:3-11` lists options the schema now serves (stale).
- Tombstones: `experiments/removed/RadiusNeighbors.patch` has no manifest row; refresh the R2 copy of the store; 95
  patches are regenerations (recorded as such).
- SciPy's names outside SciPy's modules beyond T2 (ndimage under `image` / `medimg`, QMC, `dpss`, `expm_multiply`):
  moved by their tasks; check none is left after B.
- DONE by lane w649 (item 1; compile, run and the arm owed to the orchestrator): `linalg.expm` of one matrix of order
  >= 64 takes gemm/linalg_expm_wide.mojo `lin_expm_wide` (the kit's GEMM, `LinKit.onenorm` / `max_word` over the
  image's existing max reduction XD_DEV_REDUCE / XD_REDUCE, `LinKit.gesv`); the decisions are pkpd/expm_bodies.mojo's
  shared scalar functions. Still one thread per matrix below order 64 (a stack fills the column there).
- DONE by lane w649 (item 2; compile, generator run and the arm owed to the orchestrator): `linalg.matmul` of stacks
  through the generator's new output form "lead_of" (core/function_call.mojo `function_output_lead`: sized, checked,
  allocated and minted by the call; the rank-2 path is the plain form) and gemm/linalg_fn_entry.mojo `_matmul_stack`
  (one GEMM per product). Audit w649a: a 1-D operand is served as numpy promotes it (the core's shape words,
  `function_output_drop`), a stack by one matrix is ONE GEMM, and the fast float64 route serves stacks. STILL OPEN: a
  general stack (b stacked, or a stretched or transposed) is one GEMM launch per product: the linalg table has no
  batched GEMM (no batched or strided-batched op in gemm/ or x_decomp/); one launch over the stack needs a new table
  operation (host and device bodies, one fold order per cell, the batch-invariance clause of
  gemm/IDENTICAL_FP32_CONTRACT.md 6.1), then the per-product loop of `_matmul_stack` is removed.
- Audit w649a: `linalg.expm`'s wide route reads 4 to 10 small downloads per matrix (was up to 86); the degree and
  scaling decisions stay on the host because each decides whether the next product is computed. Its threshold (order
  64) is cost reasoning in gemm/linalg_expm_wide.mojo; a measurement of the cross-over (orders 32 to 128, NVIDIA)
  is owed when Andrew asks for measurement.
- Lane w620b (2026-12-23), PARITY DEFECTS: names of the schema that a language's template leaves out (each listed in
  its generated header's "NOT OFFERED" block; inventory `~/mojolearn-evidence/w620b/not_offered_whole.txt`, counts per
  file `not_offered_counts.txt`). FIXED by w620b: Julia's cumsum and cumprod (unexported, `Mojolearn.cumsum`), Julia's
  Checkpoint.open (`Base.open(::Type{Checkpoint}; ...)`), and the Mojo API's X-only fit of every fit whose y is
  optional (UMAP's and 35 others). FIXED by w620c (2026-12-23, lane/w620-cross-language-once; each in its template's
  general mechanism, regenerate and compile): C++ `clip_grad_norm_` (a required in-place array is the caller's own
  Input, cpp_template `function_reason`); C++ and MATLAB ProphetForecaster (a rank-1 X; Rust already offered it);
  Python FeatureHasher and DictVectorizer (a keyword is refused only when the method takes an input of its name);
  Lean TfidfTransformer, FeatureHasher, DictVectorizer and the other 126 methods of another operation returning the
  model (lean/c/mojolearn_lean.c routes them to the RESULT call); C++ the same 141 methods (`self_call`); Mojo
  GradientBoosting and ParamGroup (`kwargs_keys` / `kwargs_values`), Mamba1/2/3Block and TransformerBlock (an array
  block's method is the admit form; `with_arrays`), the 21 table constants (a function of the constant's name:
  List[String] / List[Int] / List[Float64] or TreeValue), and a rank-3 X in every generated method (rows, steps,
  features: `steps_variant`, mojo_api/member.mojo `f32_steps`), so the cross-language test has the spoc case
  (SIGNAL_SPATIAL). STILL OPEN, method-level, each a general mechanism of its template (inventory of every header line:
  `~/mojolearn-evidence/w620c/not_offered_blocks.txt`, by reason `reasons.txt`): RESULT attributes with no reader
  (Julia 102, C++ 102, Mojo 101); Mojo's text attributes (34), rows / self through call_named (47), a result-form
  method taking y (22), X of dtype "given" (21: a "given" X is also a ragged U8 text, so List[Float32] is not its form
  in general), I64 and C64 outputs (12), method keywords (24: Member's call takes none), "a method without X" (85, less
  the array-block methods now admit); C++ dtype ESTIMATOR outputs (14) and byte-string lists (5); Julia's Base.close
  methods (11: the runtime's close frees the model; the core's close of a Checkpoint / session needs its own name) and
  the 6 names that meet a model field; R's in-place arrays (17: R has copy semantics; the nearest form returns the
  written arrays); scalar answers of a non-SCORE operation (Julia 5, Lean 5); Go and Rust AdaBoost staged_score (y on a
  PREDICT call). By a language's own rule, not a defect: BF16 in R and MATLAB (no bfloat16 type: the other dtypes of
  the same array are passed), R / MATLAB out= (no caller array is written: the product is returned), molecule and
  term parts in R and Julia (the language passes the whole value, the core reads no separate part), Lean's hidden
  construction methods (the adapter's own call).
- Lane w646 (2026-12-23, lane/w646-method-parity), METHOD PARITY: the grouped table is
  `docs/plans/method_parity_2026-12-23.tsv` (class, languages, before, after, decision). FIXED by a mechanism each:
  RESULT attributes in C++ (Model::attribute_result), Julia (the one `_present` read) and Mojo (Member.attribute_answer);
  Mojo's text-list and dtype-by-read attributes, named methods taking y / sample_weight, rows methods with y (AdaBoost
  staged_score: Member.call_sized) and I64 rows outputs; R's in-place arrays (returned copies, rich$returns); Julia's
  Base.close of a class (its own type, then the free) and `in` (Python __contains__). STILL OPEN (the table's OPEN rows,
  each with what it needs): Mojo X of dtype given / C64 (23), rows / self through call_named (47), X-less methods (85),
  non-fit keywords and scalar queries (~45); Lean namespace clashes (~32); a non-fit call returning the model in C++ and
  Lean (273); C++ ESTIMATOR / byte-string attributes (19); non-SCORE scalars in Julia and Lean (10); y on a rows call in
  Go, Rust and C++ (6); a shared cross-language case that reads an attribute (the case runners run methods only: lane
  w632 owns them).
- Lane w660 (2026-12-23, lane/w660-parity-rest), THE LAST FOUR OPEN GROUPS of `method_parity_2026-12-23.tsv`, each
  a mechanism of its template and runtime (regenerate Julia, Lean, C++, Mojo and compile): one number from a non-SCORE
  call in Julia (julia_template `scalar_call`, runtime.jl `_one_number`) and Lean (the stale reason deleted: the C shim
  already reads the RESULT); C++ ESTIMATOR attributes and byte-string lists (Model::estimator_attribute,
  Model::byte_items_attribute); Mojo keywords on non-fit methods (mojo_template `call_keywords` / `_keyword_lines`,
  Member.call_keyworded / score_keyworded, NamedOutputs.into); Lean taken names (the core name for `public_taken`, a
  trailing "_" for any other, `taken_name`). Audit w660a closed what w660 left: Lean's 4 binder clashes (Session.eye,
  Sobol.random_base2, LanguageModelTrainer.load_state_dict, Sequential.load_state_dict: the argument escaped by the
  same trailing "_", lean_template `method_binder_map`), Mojo's `_labels` / `_text` companions with the keywords, Julia's
  C64 rows (RealSHT) and Julia / Lean's non-fit class-code y (as Go). Left by rule only (method_parity row "WHAT EACH OF
  THE FOUR LANGUAGES STILL LEAVES OUT"). Owed: the orchestrator's generator run, tool tests and the compile of the
  regenerated Julia, Lean, C++ and Mojo adapters.
- Lanes w620b / w620c: ONNX import and a Hugging Face checkpoint are not cross-language cases. The packaged models ARE
  in every language's package (the native archive's models/, lane w526: bert_tiny.onnx 17,562,134 bytes,
  mobilenet_v3_small.onnx 10,442,774, mnist-12-opset13.onnx 26,143), and since w620c
  `models.verify_catalog_entry(name, inputs=...)` with no source reads the entry's packaged file by its catalog name
  (core/package_models.mojo, the one resolver, moved out of verify). Still open: a case form for a call whose check
  inputs are a LIST of arrays of rank 4 and whose answer is a JSON report holding the run's time (or a program state to
  run in a second call), in the ten runners; its digest is the report's output digest, which the core already compares
  with the catalog's recorded one ("match").
- (2026-12-23, audit w643a of lanes w643 / w643b) ccp_alpha's refusals that scikit-learn serves (a multi-output y is
  served since lane w702a): RandomForest oob_score=True with pruning (scikit-learn scores the pruned
  trees: the RF draws' in-bag masks regenerated after `_ccp_prune` and the RF out-of-bag body over the pruned forest,
  as `_et_oob` does), criterion='poisson' (each node's sum of w y log y beside the export's moments);
  `cost_complexity_pruning_path` (a method row); Lasso / ElasticNet precompute=True in `fast` mode on one NVIDIA / AMD
  device takes the row sweeps (no fast Gram sweeps there); a precomputed Gram array for precompute (refused in words).
  Owner: the tree family's and the CD family's next lanes (docs/plans/refused_params_2026-12-23.tsv rows).
- (audit w671a of lane w671, task T6, 2026-12-23) scipy.signal work inside T6's functions that the lane and its
  audit did not serve, owner: the signal family's next lane. (Lane w678 served the median average, csd of different
  shapes and SciPy 1.18.1's get_window refusal words, items 1, 2 and 5 of this list.)
  (3) `convolve` / `correlate` of two integer inputs in less than O(n m): an integer-exact transform (a
  number-theoretic transform modulo primes with a CRT, or a split-precision float FFT whose limbs keep every product
  exact), on both columns; today every method sums them directly (the rule beside `_conv_fn`: the float32 FFT rounds
  back exactly only for inputs the direct sum serves as cheaply). Timed against the direct sum on one wide and one
  narrow shape before any switch.
  (4) the Gustafsson tables of `filtfilt(method='gust')` (O, S, M, pinv(M), W: signal/gust.mojo) are made on the
  host for both columns, as lfilter_zi's and istft's norm table are: O(n order^2) host work before a device call when
  irlen is None. The device form needs the reflectors and the Jacobi sweeps in float64 words on every vendor (Apple
  has no float64: the design family's D64 words), the same words as the host's. Decide with Andrew whether a
  coefficient-only table sized by n is a host step under "The GPU path" (AGENTS.md part 2) before building it.

## F2. Untangling for compilation (lane w622, 2026-12-23; AGENTS.md part 5 "Compilation and verification are untangled")

Measured at lane/w506 (reach-25, `tools/ops/core_reach.py`). Done by lane w622 (the orchestrator measures it with
`bash tools/ops/untangle_demo.sh`; `tools/tests/test_untangle_demo.py` pins the ceilings):

- The estimator list is compiled into ONE library: `core/member_schema_directory.mojo` (generated) is in the new
  `index` unit only; every other library reads its words once per column (`SEAM_SCHEMA_DIRECTORY`) through one body
  (`core/member_schema_directory_read.mojo`). Audit w622a: an estimator's TABLE INDEX is also in every unit's
  generated rows (`_R<index>`) and inside rows (C56 `constructs`, `out_state_index`, `delivered_by`), so an estimator
  inserted in its family's file still moved every unit holding a later estimator, and meta through every
  `SCHEMA_INDEX_*`. The table order is now append-only (`src/core/schema/table_order.txt`: the base kept in file
  order, every estimator added since appended there; the generator refuses a forgotten line) and only the three
  `SCHEMA_INDEX_*` a door names are written (`gen_member_schema.py` `INDEX_NAMES`). An estimator added: about 21
  libraries or more before, 4 after (the owner, the index unit, the front, evidence for the hash). Removing an
  estimator of the base still moves the indexes after it once.
- A new member family and a new notice code are leaves (`core/member_family_<name>.mojo`,
  `core/member_notice_code_<name>.mojo`); `MEMBER_FAMILY_COUNT` is `core/member_family_count.mojo`, which no unit
  imports. A family number: 29 libraries before, at most 2 after. A notice: 16 before, 9 after (its renderer).
- The schema decoder holds no estimator: its bytes move only with a struct field of `core/member_schema_types.mojo`,
  which every library compiles anyway, so it adds no rebuild of its own (not split).

Open, by lines x libraries and how often a routine change edits them (`git log 619595f21f..`):

- `core/split_unit_map_families.mojo` (generated by the stage; 20 libraries): a family given to a unit, or moved,
  rebuilds all 20. Audit w622a: NOT cut through the directory. Those calls (`seam_admit`, `seam_archive`,
  `seam_schema_finish`, `seam_split`, `seam_capi_results`, `member_route_resolve`) run per fit, predict, route or
  call; the map answers them with a compile-time compare chain, and the directory's owners' byte costs a slot lookup
  per call in a split library (Care: no lookup added on a repeated call; the rows' one ask per estimator per binary is
  the only one moved). The cut needs a compile-time form that does not move with the map: each split form compiled
  with only the families it names (a generated leaf per seam caller), or the unit index carried in the caller's plan
  (resolved once at construction). Cost now: about 20 library rebuilds per family given to a unit (rare: once per
  new family).
- `core/core_verify.mojo` compiles `SCHEMA_HASH` into the evidence unit (`verify_ready`): every adapter-visible
  schema edit rebuilds evidence. Move `verify_ready` and its two callers into a front-only module, or compare the
  run-time word only. Cost: 1 library per schema edit.
- `core/member_host_door.mojo` (5,599 lines x 9 libraries, 13 edits since the last green tree): the largest routine
  hub; split by door (attributes, refusals, state reads) so a door edit rebuilds the libraries that call that door.
  Cost: about 9 libraries per edit, 13 edits.
- `core/member_schema.mojo` (3,176 x 9, 7 edits) and `core/member_schema_run.mojo` (1,236 x 18): the reader; split
  the per-family readings out of the shared reader. Cost: 9 to 18 libraries per edit.
- `core/member_schema_types.mojo` (2,318 x 28, 6 edits: new value fields for array params, the default rank rule,
  the retired records container, coefs_paths_): each edit adds a struct field, which also changes the decoder and the
  stamp of every rows module, so splitting the file would move the same 28. Not split; batch field additions.
- `core/member_abi.mojo` (1,715 x 28, 3 edits: the fit history, the rank-4 step span, the state-space keywords):
  each was a word every family's call reads. Not split.
- `core/member_notice_text.mojo` (8 libraries): the renderer names every notice; a notice's text could travel with
  its code (per-leaf words) so the renderer stops naming them. Cost: 8 libraries per notice.
- `core/function_schema_rows_<unit>.mojo`: the git history shows them all regenerated together in most schema
  merges (a shared stamp or pool); find why and keep them per function. Cost: up to every function unit per merge.
- `core/native_archive_reader.mojo` (2,423 x 16, 3 edits) and `core/soft_f64.mojo` (962 x 24, 2 edits): stable;
  not routine.

## G. Measurements owed (each needs a GPU run Andrew approves; none is decided on reasoning)

- `fast` softmax / cross-entropy rows: the serial `fast` branches were deleted without an A/B (old vs new, NVIDIA).
- AFT's native fused float64 step (speed unmeasured); the IVF seeding copy kept beside the one k-means++ body.
- The two convolution bodies (keep both until measured).
- MAX / Torch device copies and whole-device synchronization (plan D, item 3).
- The verify runner's cost in the front (size, import latency, memory), if it grows.
- Apple CNN rules that replaced timings taken at run time (lane w710, 2026-12-22; `src/x_cnn/device.mojo`
  `_apple_tn_plan` and the BatchNorm block kernels; no `identical` bits depend on them). On an Apple GPU, when Andrew
  asks: `tools/apple_speed_cnn/gemm_plans.mojo`'s forced-plan sweep for the weight gradient with both output sides at
  least 64 (the large tile against the small one on a 10-core M4, whose sweep predates the large tile), with 2 to 7
  columns or 1 to 7 rows, and for the bias gradient's one column (the matrix form against the 16 x 16 scalar tile),
  each also at a neighbouring shape (60 x 300, 70 x 243); and `fast` BatchNorm with fewer than 2048 values per channel
  (the block fold against the element launch).
- `fast` answers that can differ from run to run on one machine (lane w710a, 2026-12-22): eight places add floats in
  the order threads arrive, and none has a fixed order that is provably free. To time first, on Apple: the split
  matrix products of `src/x_decomp/device_fast.mojo` and `src/x_decomp/pca.mojo` with one slice per split, folded in
  order. Second, on NVIDIA: boosting's binary and half-byte histograms with the Int32 flush `identical` compiles
  (`src/checks/kernel_matrix.mojo` `deterministic_flush_for`). The others: the embedding's scatter
  (`src/autograd/kernels/embedding_fast.mojo`), MinCovDet's products (`src/x_decomp/mcd_bmma.mojo`, `mcd_bgemm.mojo`),
  sparse naive Bayes on fractions (`src/x_prep/fastnb_csr.mojo`), DART's leaf sums
  (`src/xtrees/dart_leaf_sum_fast.mojo`) and the pointwise histograms (`src/gbdt/methods/kernel/pointwise_hist2_*`).

## H. Decisions waiting for Andrew

- Julia: how the native library is shipped (section I), and making the organisation membership public.
- Fault arms: an arm counts as caught only if EVERY verify test it names moves; arms that inherit many tests from
  one map row will read "not seen": give each such arm its own test names (the lane's recommendation, the default
  unless Andrew says otherwise) or let any one test moving count.

- SciPy audit D9 (accept bool in `special`), D10 (answer empty `linalg` input as SciPy does), D11 (pull HiGHS's dual
  simplex forward or keep it under E).
- PyTorch audit part (d) D7-D9 (Session defaults).
- Defaults that moved to the reference's value and cost something (lane w710a, 2026-12-22): `SpectralClustering`'s
  affinity 'rbf' (a dense n x n matrix; 0.9.1: the 10-neighbour graph); `LogisticRegression`'s max_iter 100 (0.9.1:
  1000; no warning when it stops early, only `retcode_` 3); `GaussianProcessRegressor`'s optimizer (0.9.1: None, a
  caller's own kernel used as given).
- Unseeded draws that repeat (older than 0.9.2): layers made on their own (`Conv2d`, `GCNConv`, `MoEBlock`, the
  recurrent ones) all start from seed 0, and `Session.dropout`, `randn_like` and `randperm` give the same draw at every
  call; `nn.init`'s advancing default sequence (`src/core/default_stream.mojo`) could serve them, or they stay.
- The 103 verify fault arms that sit in the native listing beside the main arm table: one table or two.
- Worktrees kept because they are dirty or unmerged: admit-tree, apple-release, records-091, release-091, src-move.
- A text value holding a NUL byte in the AnnData-compatible container (audit lane w669a, 2026-12-23). TODAY: `set`
  refuses it in words in both forms (a list of str: every adapter refuses it where it packs the list, and the core
  refuses a rank-2 [values, bytes] list whose bytes hold more values; the Arrow form: `_arrow_text`), because every
  TEXT answer of `get` ends a value at its NUL. `read_h5ad` does NOT refuse it: an HDF5 fixed-length string keeps an
  inner NUL (only trailing NULs are stripped, numpy's 'S' rule) and a variable-length one is read by its stored
  length (h5py refuses to write such a value, another writer may not), and `formats/hdf5_data.mojo h5_text_bytes`
  copies the bytes as they are (UTF-8 accepts NUL), so the element holds n values in its shape but n + k NUL-ended
  values in its bytes: `get` answers n + k values for an n-value column, `write_h5ad` miscounts it. Silent today.
  The two options:
  (A) refuse it at the read too, in words naming the element (one compare per byte inside the copy the reader
      already makes, so no extra pass; the cost is that such a file cannot be read at all, as `set` cannot take it);
  (B) carry it: the container already stores Arrow offsets + bytes, so `get` would answer a text part as bytes and
      offsets (Design 2's out form, `mojolearn_result_arrow`) and every language's reader would build its strings
      from the offsets instead of splitting at NULs. Cost: a C call, an offsets allocation (8 (n + 1) bytes) and a
      release per text answer in every language (ten readers changed), and a NUL-free answer pays it too; `set` of a
      list of str would then need the Arrow form or a byte count to carry the NUL as well.
  The audit lane's recommendation is (A) now (no silent answer; nothing changes for valid files) and (B) only if a
  user needs NULs inside names.

## I. Release-line items carried from 0.9.1

- JULIA IS NOT REGISTERED (corrected 2026-12-22; an earlier note said done: only the request was posted).
  JuliaRegistries/General pull request 181415 is OPEN and blocked by a reviewer's comment of 2026-12-21 (saved:
  `~/mojolearn-evidence/briefs-20261221/julia-pr-181415-comments.txt`): (1) the published 0.9.1 package SEGFAULTS on
  Apple silicon in its default path (README's first example, KMeans `fit!`, inside the Metal identical cluster
  library; the CPU library works; the reviewer ran Julia 1.13.0 on macOS 27.2.1, aarch64). NOT REPRODUCED here on
  2026-12-22: on this laptop (Apple M4, macOS 26.5.2, Julia 1.13.4), a fresh depot, the published b116775429, the
  default path loads the Metal identical libraries, the README example fits and `Pkg.test` passes
  (`~/mojolearn-evidence/julia-segv-0.9.1/`). So the crash depends on something we do not have: macOS 27 (newer than
  the machine that built 0.9.1), the reviewer's chip, or Julia 1.13.0. NEXT: a GitHub Actions job on the free macOS
  runners (every macOS image offered, Julia 1.10 / 1.13 / latest) that installs the published package and runs the
  README example and `Pkg.test` on the default path and with `MOJOLEARN_LIB_NAME=mojolearn_core`: it is the CI the
  reviewer asks for in (3) and the only way we can see another macOS; if a runner has no usable Metal device the
  selector must fall back to the CPU library in words, never crash (check what the selector does when Metal
  initialization fails: a crash there is our defect whatever the OS); the same question for Python and the other
  languages on macOS 27 (the Python wheel was verified on this laptop's OS only);
  Andrew, 2026-12-22 ("do not dismiss this"): macOS 27 is NOT assumed to be the cause: Julia version, hardware,
  binary compatibility and library initialization remain possible. To do: permanent Julia CI; test the reviewer's
  exact Julia 1.13.0; obtain the reviewer's crash trace (a request on the pull request: drafted locally for Andrew
  to post); test the CPU and the Metal libraries independently; find out whether every language sharing the native
  libraries is affected; (2) binaries must come through Yggdrasil as `Mojolearn_jll`, not our own release assets (the Mojo
  toolchain is not buildable there today): ANDREW DECIDES (pursue Yggdrasil / install by URL or our own registry
  for now / ask the reviewer for an exception); (3) `Pkg.test` on GitHub Actions across Julia versions, with
  coverage; (4) the tag is created after registration (TagBot), not before; (5) ANDREW: make his membership of the
  `mojolearn` GitHub organisation public; a second owner is asked for. Nothing is posted on the pull request without
  Andrew; replies are drafted as local files.
  STATE 2026-12-23: (a) Andrew's membership of the organisation is PUBLIC (done). (b) A GitHub Actions job on branch
  `ci/julia-pkg-test` (`.github/workflows/julia-package.yml`; free runners; actions pinned to full commits as the
  repository requires) installs the published package and runs the README example and `Pkg.test`: macOS 26.7 pass
  (Metal and CPU), Ubuntu pass, macOS 15.8: the DEFAULT (Metal) path FAILS with "Failed to create Metal library ...
  deployment target ... not supported on this OS", the CPU library passes. The crash is not reproduced with Julia
  1.13.0 or 1.13.4 on macOS 26. (c) The reply is POSTED on the pull request (2026-12-23, Andrew: "do what you think
  is best"): results, the macOS 15 defect, a request for the reviewer's crash trace and chip, agreement on CI and tag
  order, and a question on the registry's preferred path for binaries (no exception asked; the pull request stays on
  hold). Text: `~/mojolearn-evidence/julia-segv-0.9.1/COMMENT_posted.md`.
  (d) 2026-12-22: the workflow is carried onto the integration branch (lane w700, two commits of `ci/julia-pkg-test`
  unchanged), so it reaches main with 0.9.2 and can be started by hand for any revision (`rev` input); the default
  revision it installs is the 0.9.1 records commit until the 0.9.2 records exist: set it at the release.
  THE METAL MINIMUM AND THE CPU FALL-BACK (every language on macOS): WRITTEN by lane w704, 2026-12-22, not yet run.
  The minimum is macOS 15.0, stated once (`tools/ops/macos_floor.py` METAL_MINIMUM_MACOS) and read by the build's
  target, the pack, the rows of columns.json and the docs; it is the lower of the two targets the Mojo compiler has.
  The one selector (`adapters/select/mojolearn_select.c` THE METAL RULE), which every language asks, takes the CPU
  library with one message when the macOS is older or the start check fails, on any macOS, and refuses a named Metal
  library in the same words. AUDITED by w704a: the start check loads and builds the set's own kernel and runs one tiny
  kernel whose answer it compares, in a process of its own (a crash or a hang there is a reason in words); each
  language says the message its own way; a program linked with the Metal library asks the same rule where it runs
  (`src/core/column_forward.mojo`) and uses the CPU library beside it; the build refuses a Metal library compiled for
  another macOS than the minimum. To run: `tools/tests/test_select_choice.py`, `tools/tests/test_macos_floor.py`; the
  first Metal unit built with `apple-m1` (the build now checks its target itself); the C++ row of
  `tools/ops/install_checks.sh` on the Mac; then `julia-package.yml` with the 0.9.2 records commit as `rev` (its jobs
  `old-macos` and `metal-refused` test the fall-back on a real Mac). STILL OPEN: the reviewer's crash on macOS 27 is
  not reproduced; the start check sees a Metal that crashes on a first kernel, not a crash in one later kernel.
  The Julia job becomes permanent (on main), with coverage and `stub_forms.jl` in the test suite; tags after
  registration (TagBot).
- CRAN waits until after the next release (Andrew).
- The Arm CPU column workflow (`cpu-column.yml`) must be on main before it can be dispatched.
- Package size: the macOS wheel with the verify models was about 252 MB against a 250 MiB limit; measure again
  after the wheel-size packing and the verify data files.
- At the freeze: the one cross-vendor verification (NVIDIA once, AMD once, Apple, CPU first), the verify seal, the
  sealed files, then channels.

- (2026-12-23, the orchestrator, after merging lanes w630 / w631) THE FORMATS LIBRARY GREW from 36,856 to 103,363
  compiled lines (+180%) when the SingleCellData container (a member family) and the HDF5 writer joined it: the
  member machinery a family brings is expected, but 66,000 lines is large for a container that does no arithmetic.
  Owed: `python3 tools/ops/core_reach.py --out DIR` (chains.tsv, hubs.tsv) for the formats unit, name the imports
  that brought the lines, and cut what the container does not need (section F2's method).
