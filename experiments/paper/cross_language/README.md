# The paper's cross-language experiment

What it is for: the paper's claim that every language interface of Mojolearn returns the same bits. Four estimators,
each through all ten language interfaces (C and the nine adapters: C++, Go, Rust, Julia, Python, R, MATLAB, Lean,
Mojo), against the SAME released native library, with the same input bytes and the same settings, `identical` mode,
CPU device. Per estimator, the ten fitted-state digests (the library's own, `mojolearn_member_digest`) and the ten
prediction files are compared: 40 language-estimator combinations, one execution each. The CPU isolates the language
from the hardware; the cross-vendor verification covers the hardware.

It is a one-time paper experiment, not a test, a gate or a tier. No gate, tier, check list, workflow, install check,
`verdict_table.py` row or release step names it, nothing imports it, and no merge check runs it. Each adapter is
tested by its forms test (AGENTS.md part 2, "All testing is in verify"). The cross-language identity test that the
paper's record comes from is the ONE-TIME, AD HOC test of `docs/verification/CROSS_LANGUAGE_ONCE.md`
(`tools/ops/cross_language_once.sh`: the same cases from all ten languages on the CPU, NVIDIA, AMD and Apple columns,
its passing record committed as `docs/verification/cross-language-identity.json`); it, too, is never part of CI, verify,
a release or a tier.

## How it is ordered

Andrew, 2026-12-15: "i don't want it run EVER without my express permission and it should save the evidence INSIDE
the repo and ONLY inside the repo and OVERWRITE when it is redone."

It runs only when Andrew has said so, with the date he said it, and only with both the flag and the variable:

```sh
MOJOLEARN_PAPER_EXPERIMENT_PERMISSION=express \
    python3 experiments/paper/cross_language/run_experiment.py --andrew-said-run <YYYY-MM-DD> \
    --library <the release's CPU core library: the core wheel's mojolearn/lib/libmojolearn_core.dylib (or .so)> \
    --python <a Python with numpy>
```

The date must be a real calendar day, YYYY-MM-DD, not later than today; it is written into the evidence. Without
either one it prints one sentence and exits 2 before doing anything. `--plan` prints the 40 combinations and
the command each would execute, and runs and writes nothing. The tool test
`tools/tests/test_paper_cross_language.py` proves both; no test runs the experiment.

It runs on one machine that has the ten toolchains (the laptop: cc, c++, go, cargo, julia, R / Rscript, GNU Octave,
lean / lake, pixi's mojo, and a Python with numpy), against the release's own CPU library given by path. It never
rents, never connects to another machine and downloads nothing of ours (Go and Rust build offline; Julia's `Pkg`
reads the General registry only when the depot has none). MATLAB is not installed on the laptop: the matlab row runs
under GNU Octave and says so in its toolchain column. The default is one worker (the laptop's one-job rule);
`--workers N` runs the ten builds and then the 40 combinations N at a time where more is allowed.

## Where the evidence lands

Only in the repository, in one place: `docs/paper/cross_language/` of the checkout the tool sits in (never a path from
an argument or the environment; checked to be exactly that directory, with no symbolic link in it, before the run and
again before it is emptied). The run writes its evidence into its temporary directory first; when the run has
finished, the repository's directory is emptied and the new evidence copied in whole, so a run stopped half way leaves
the repository as it was:

- `README.md`: written by the tool. The header (the commit, the library file's sha256, the library version, schema
  hash and C interface version as the library reports them, the machine's CPU and OS, the date, and the sentence that
  the run was ordered by Andrew with the date he gave), the result per estimator, the settings and the toolchains.
- `results.tsv`: one row per combination: language, interpreter or compiler version, estimator, settings digest
  (sha256 of the settings text the program used), state digest, prediction sha256, dtype, shape, seconds, outcome,
  and notes (how that language hands the inputs over and holds the answer: the table below).
- `inputs/`: the three input files the programs read and their `SHA256SUMS`.
- `logs/`: one small log per combination (`<language>-<estimator>.log`: the command, exit code, seconds and the last
  200 lines of output) and one per language build (`<language>-build.log`).

No dated or sha-named file, no upload (no R2, no `box_persist`, nothing under `~/mojolearn-evidence/`). This is
narrower than the general evidence rule on purpose: Andrew's words above, for this experiment. The builds, the
prediction files and every other working file go to one temporary directory (refused when it lies inside the
repository or `~/mojolearn-evidence/`) that is removed at the end, on success and on failure. The logs name that
temporary directory; the programs read the bytes that are in `inputs/` (`inputs/SHA256SUMS`).

## What a clean result looks like

Every row's outcome is `same` (the reference row, C, says `same (the reference)`; the R rows of the float32 answers
(GradientBoostingClassifier, MLPClassifier) say `same (state digest equal; prediction values equal by exact widening:
this language's F64 against the reference's F32)`, see below), the tool exits 0, and the result per estimator reads
"all 10 languages the same" with the one state digest and the one prediction sha256. C is the reference; when C did
not run, the first language that ran is, and the summary names it. A difference is a result, written as such: the language, the
estimator, and the state digest that differs or the first differing byte (or element) of the prediction. The tool
never retries, never rounds and never excludes a language to get agreement; a language that cannot build or run is a
row that says so.

## The four estimators and their settings

Each chosen for what it exercises: KMeans iterative numerics; RandomForestClassifier seeded randomness and discrete
split decisions; GradientBoostingClassifier tree training (the labels are 0 and 1); MLPClassifier
gradients and optimizer updates. MLPClassifier is the smallest neural estimator every adapter exposes: it is
generated from the schema into all ten interfaces (Python `MLPClassifier`, Go `NewMLPClassifier`, Rust
`MLPClassifier::builder`, C++ `mojolearn::MLPClassifier`, Julia `Mojolearn.MLPClassifier`, R `mlp_classifier`,
MATLAB `mojolearn.MLPClassifier`, Lean `MLPClassifier.new`, Mojo `MLPClassifier`, and C by name); one hidden layer of
16 units, adam, 20 epochs of minibatches of 32 with a seeded shuffle.

The settings text (each program writes it beside its result; the table is `SETTINGS` in `run_experiment.py`):

| Estimator | Settings | Prediction |
|---|---|---|
| KMeans | n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean oversampling_factor=2.0 | predict(X_test), int32 |
| RandomForestClassifier | n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 min_samples_leaf=1 min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 bootstrap=True random_state=11 ccp_alpha=0.0 n_bins=128 | predict_proba(X_test) |
| GradientBoostingClassifier | n_estimators=16 max_depth=4 learning_rate=0.1 subsample=0.8 random_state=5 | predict_proba(X_test) |
| MLPClassifier | hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 | predict_proba(X_test) |

Every estimator also has numeric_mode=identical and device=cpu. The classifiers' prediction is `predict_proba`, the
library's numbers, rather than `predict`, whose labels each language hands back in its own label type.

Left at their defaults, and why: parameters whose default is None (KMeans init_centroids; RandomForest
max_leaf_nodes, max_samples, class_weight, monotonic_cst; GradientBoosting od_type, od_pvalue, od_wait,
use_best_model, class_weights, max_leaves, min_split_gain, min_child_hessian, monotone_constraints,
interaction_constraints, reg_alpha, max_delta_step, scale_pos_weight: no limit, no weights, no constraint, no
overfitting detector) are not given, because None is not spelled the same way in every adapter and "not given" is;
parameters the library ignores or requires at their default (verbose, copy_x, n_jobs, warm_start, oob_score,
early_stopping, validation_fraction, max_fun); parameters that do not reach this work (RandomForest n_streams and
max_batch_size, the GPU tree builder's; inference_engine 'auto', which is the sequential engine in `identical` mode;
max_leaves -1, no limit; GradientBoosting bagging_temperature, the Bayesian bootstrap's; fold_len_multiplier and
fold_permutation_block, ordered boosting's; border_build_max_samples 200000, more than the 192 rows; MLPClassifier
momentum, nesterovs_momentum and power_t, the sgd solver's).

## The inputs

Written by the tool from integer arithmetic only (a 32-bit linear congruential sequence, seed 20261215; every feature a
whole number below 2^12 over 256, exact in float32), so the bytes are the same wherever it runs: `X_train.f32` 192 x
8 float32, `y_train.i32` 192 int32 labels (0 and 1), `X_test.f32` 64 x 8 float32; row-major, little-endian.

## What each language hands over, and what may honestly differ

| Language | Program | X: how the row-major float32 reaches the library | y | Prediction as written |
|---|---|---|---|---|
| C | `c/xlang_paper.c` (calls only) | the file's float32 words, read in place | int32, `MOJOLEARN_CLASSES_GIVEN` | the dtype `mojolearn_member_outputs` answers |
| C++ | `cpp/xlang_paper.cpp` | `MatrixView<const float>` over the file's words (no copy) | `std::vector<int32_t>` (1-D), as given | the method's documented element type |
| Go | `go/main.go` | `Matrix[float32]` holding the file's words | `Vector([]int32)` (1-D), as given | the method's documented element type |
| Rust | `rust/main.rs` | `MatrixView<f32>` over the file's words | `&[i32]`, as given | the method's documented element type |
| Julia | `julia/xlang_paper.jl` | `Matrix{Float32}`, column-major (the file reshaped and permuted); the core lays it row-major once, values unchanged | `Vector{Int32}`, as given | its element type, written row-major |
| Python | `python/xlang_paper.py` | numpy float32, C order (`np.fromfile`, no copy) | numpy int32, as given | its dtype, C order |
| R | `r/xlang_paper.R` | R doubles holding the float32 values exactly (`readBin(size = 4)`), column-major; the core narrows them to float32 once (exact) and lays them row-major | R integers (int32), as given | R doubles as F64, R integers as I32 |
| MATLAB | `matlab/xlang_paper.m` (GNU Octave) | `single` (`fread 'single=>single'`), transposed into MATLAB's column-major rows x features; the core lays it row-major once | `int32` column (a vector: rank 1), as given | its class (single, double, int32), written row-major |
| Lean | `lean/Main.lean` | the file's bytes, `NDArray.ofBytes .f32` (row-major) | the file's bytes, `NDArray.ofBytes .i32`, as given | the array's bytes as the core wrote them |
| Mojo | `mojo/xlang_paper.mojo` | `List[Float32]` of the file's words | `List[Int32]` through the int32 `fit` with `MEMBER_CLASSES_GIVEN`, as given | the generated method's element type |

- The labels are the same in every language: the int32 values 0 and 1, handed AS GIVEN (C passes
  `MOJOLEARN_CLASSES_GIVEN` to `mojolearn_member_fit`; every adapter's fit is `mojolearn_member_call_named`, which routes
  y the same way; Mojo's int32 `fit` overload hands it as given when its classes word is `MEMBER_CLASSES_GIVEN`). The
  core routes y by the fit's schema and encodes the labels, so `classes_`, which the fitted-state digest hashes, is
  int64 [0, 1] in every language (`src/core/member_labels.mojo`: int32 labels keep int64 classes). A class count in
  Mojo's `fit` would hand class codes instead (a second route; their `classes_` is also int64 0 .. k-1,
  `src/core/member_schema_run.mojo` SCHEMA_ATTR_LABELS) and float labels would make `classes_` float64: neither is used.
- R has no float32. X is read with `readBin(size = 4)` into doubles holding the float32 values exactly; the R
  adapter's estimator methods take X as doubles (its float32 values, `as_float32()`, are for the functions that take
  float32 only), and the core converts them to float32 once at admission, which is exact for any float32 value. A
  float32 or float64 answer comes back as R doubles and the R adapter does not expose which the library returned, so
  the R program writes the doubles it holds as F64 and the tool compares them with the reference's float32 values
  widened exactly to float64 (compared as float64 bits); the row says so. Nothing is narrowed or rounded.
- R and MATLAB send a numeric setting given as a double (tol=0.0001, oversampling_factor=2.0, learning_rate=0.1, ...)
  as an untyped number (`MOJOLEARN_VALUE_UNTYPED`); the core applies its int-or-float rule by the parameter's type,
  and every such parameter here takes a float, so it is the same float C passes. Their integers are given as R
  integers (`3L`) and MATLAB `int32`, the integer C passes.
- The typed adapters (C++, Go, Rust, Mojo) ask for the method's documented element type. For these four estimators
  that is the type the member writes: KMeans predict int32, RandomForestClassifier predict_proba float64,
  GradientBoostingClassifier and MLPClassifier predict_proba float32 (`src/gbdt/gbdt_member.mojo` `_classify` writes
  float32 rows x 2; the float64 answer of a binary model belongs to the loss-generic `GradientBoosting` class, not to
  GradientBoostingClassifier). C writes the type the library answers. A different dtype between them is a result,
  not hidden.
- Lean may hand an integer answer back as int64 (`Value.integers`); the tool compares it with C's int32 by exact
  widening and the row says so.
- MATLAB, Julia and R hold matrices column-major; their programs write the rows one after the other, as the file and
  every other language do.
