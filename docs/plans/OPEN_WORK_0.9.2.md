# Open work for 0.9.2: everything that is waiting, in one place (started 2026-12-22)

Andrew, 2026-12-22: "if there are other things important that you are waiting on doing please add those to a
planning document as well". This is the one list. It is kept current: an item leaves only when it is done (with the
commit) or Andrew retires it (with his words). Each line says where the detail is. Nothing here is a release date:
Andrew says when to release, and the order is depth before expansion ("absolutely would not rush 0.9.2").
The running record of each session is outside the repo (`~/mojolearn-evidence/HANDOFF_*.md`,
`~/mojolearn-evidence/briefs-20261221/FOLLOWUPS.md`); what matters from them is copied here.

## A. The integration branch must compile and run (in progress)

1. Compile tier on the CPU box at the head that holds verify's tables as data (every unit rebuilt once), then the
   GPU-target libraries (the `unit_linalg` / `linear_owner` failures on gfx942 and sm_80 from round 2 are fixed by
   reading only).
2. The full `main` tier: native checks, adapters, the verify smoke. Fix rounds until green. Then audit-and-fix lanes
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
2. PyTorch Session chain (Task N): N1 weight layouts, N2 cross-entropy, N3 `backward` accumulates (running); N4
   positional arguments; N5 the eight Session defects (attention weight transposed, no gradient to `h_0` / `c_0`,
   1-D `tensor` as a column, `argmax` / `argmin`, `pad`, `take`, `flatten`, `equal`); N6 the rest.
3. PyTorch others: task O (optimizers: `ConstantLR`, `OneCycleLR` momentum, Adam's argument order,
   `clip_grad_norm_`), task L (layers' positionals, `batch_first` both with PyTorch's default), task I
   (`mojolearn.nn.init`), the `nn`, `nn.functional`, `optim` modules, V1 (training behaviour against pinned PyTorch
   fixtures: loss per step and final weights per optimizer), V2 (verify tests for the 37 Session operations with
   none), U (the UNet verify test).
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
1. T0 (running): every fault arm names real verify tests (570 of 1,998 arms name a string that is no test, so no
   verify arm can be proven today); a static check keeps it so.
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

## D. Cross-language device interoperability and Python's remaining work (planned, after B)

`CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md`: GPU buffers in every language through one device execution
interface; AnnData / MuData string and mask work out of Python; MAX and Torch copy and synchronization claims
corrected, then measured; the four framework workflows tested in every language.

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

## G. Measurements owed (each needs a GPU run Andrew approves; none is decided on reasoning)

- `fast` softmax / cross-entropy rows: the serial `fast` branches were deleted without an A/B (old vs new, NVIDIA).
- AFT's native fused float64 step (speed unmeasured); the IVF seeding copy kept beside the one k-means++ body.
- The two convolution bodies (keep both until measured).
- MAX / Torch device copies and whole-device synchronization (plan D, item 3).
- The verify runner's cost in the front (size, import latency, memory), if it grows.

## H. Decisions waiting for Andrew

- SciPy audit D9 (accept bool in `special`), D10 (answer empty `linalg` input as SciPy does), D11 (pull HiGHS's dual
  simplex forward or keep it under E).
- PyTorch audit part (d) D7-D9 (Session defaults).
- The 103 verify fault arms that sit in the native listing beside the main arm table: one table or two.
- Worktrees kept because they are dirty or unmerged: admit-tree, apple-release, records-091, release-091, src-move.

## I. Release-line items carried from 0.9.1

- Julia registration of 0.9.1 (needs a good connection); CRAN waits until after the next release (Andrew).
- The Arm CPU column workflow (`cpu-column.yml`) must be on main before it can be dispatched.
- Package size: the macOS wheel with the verify models was about 252 MB against a 250 MiB limit; measure again
  after the wheel-size packing and the verify data files.
- At the freeze: the one cross-vendor verification (NVIDIA once, AMD once, Apple, CPU first), the verify seal, the
  sealed files, then channels.
