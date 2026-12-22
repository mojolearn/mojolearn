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
   NOT DONE, its own lane next (w605, after w600 merges; needs a compile and a GPU run to be trusted): THE GPU
   STEP: on a GPU library a bound `step` still uploads and downloads parameters and gradients each step (the
   resident form `params_to_device` / `step_device` / `params_to_host` avoids it). The step must run inside the
   model's own library on its training-session device buffers, with each optimizer's state held in that session
   (an address from one library cannot be used by another on Apple GPUs). Also for that lane: parameter groups
   over models in the languages other than Python (they have no dict form today); a single model accepted where
   the list is expected in every language.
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
   `RandomStream(seed=None)` fresh entropy; T8 bool input to `special`; T14 `LinAlgError` reaches Python as
   `LinAlgError`; T13 generator and docstrings; T10 fault arms last.
5. scikit-learn: the 12 existing estimators that refuse parameters which change the mathematics (309 refused
   parameters; `CAPABILITY_AUDIT_2026-12-21.md`), before any new estimator.
6. Later audits, not started: statsmodels, CatBoost and Hugging Face forms; the 208 PyTorch verify-coverage cells
   still "not determined"; LAMB and Lion against their reference packages (not installed here).
7. For every change: `docs/MIGRATION_0.9.2.md` (renamed, moved, changed default) and each intentional difference
   stated in the public docstring. Both documents are owed whole before the release.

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

## H. Decisions waiting for Andrew

- Julia: how the native library is shipped (section I), and making the organisation membership public.
- Fault arms: an arm counts as caught only if EVERY verify test it names moves; arms that inherit many tests from
  one map row will read "not seen": give each such arm its own test names (the lane's recommendation, the default
  unless Andrew says otherwise) or let any one test moving count.

- SciPy audit D9 (accept bool in `special`), D10 (answer empty `linalg` input as SciPy does), D11 (pull HiGHS's dual
  simplex forward or keep it under E).
- PyTorch audit part (d) D7-D9 (Session defaults).
- The 103 verify fault arms that sit in the native listing beside the main arm table: one table or two.
- Worktrees kept because they are dirty or unmerged: admit-tree, apple-release, records-091, release-091, src-move.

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
  DEFECT TO FIX IN 0.9.2 (every language on macOS, not only Julia): the Metal libraries are built on macOS 26 and
  fail to load on macOS 15; the package neither declares that minimum nor falls back. Decide and implement: the
  minimum macOS for the Metal library (build with the lowest deployment target Metal's features we use allow), and
  below it a fall-back to the CPU library with a clear message at selection time (never an error from inside a fit,
  never a crash); the same check for an OS NEWER than the build (macOS 27: the reviewer's crash); every language's
  selector goes through the one core rule. The Julia job becomes permanent (on main), with coverage and
  `stub_forms.jl` in the test suite; tags after registration (TagBot).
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
