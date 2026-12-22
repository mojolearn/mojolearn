# No duplicates in what we ship: findings and plan (2026-12-20)

Andrew, 2026-12-20: "I DO NOT WANT DUPLICATES." "avoid duplicates unless necessary. things that can should be
parameters should be parameters." The rule is AGENTS.md part 2, "No duplicates; what can be a parameter is a
parameter". This file lists every case found where a user of anything Mojolearn publishes has two ways to ask for
the same work, and the plan to leave one.

Read at commit b51c010fa0 (branch `lane/w506`). Nothing was run: every row below was read with `rg`, `sed` and
`git` from the files named. No product code and no generated file is changed by this plan's commit.

## How the search was done

- **The schema.** `src/capi/mojolearn_api.json` has 443 estimator rows (lines 143 to 585) and 559 function rows
  (lines 588 to 1146). Every language package is generated from it, so a twin in the schema is a twin in every
  package: checked in Go (`go/mojolearn/functions_generated.go:1452` `CausalUpliftCurve` and `:1620`
  `UpliftCurve`), Rust (`rust/mojolearn/src/functions.rs:469` and `:10429`), Julia
  (`julia/Mojolearn.jl/src/functions_generated.jl:100` and `:109`), MATLAB (`matlab/mojolearn/+mojolearn/uplift_curve.m`
  and `+causal/uplift_curve.m`), R (`uplift_curve` exported in `r/mojolearn/NAMESPACE:1116` and `causal$uplift_curve`
  in `r/mojolearn/R/estimators_generated.R`), C++ (`cpp/include/mojolearn/functions.hpp`), Lean and Mojo
  (`src/mojo_api/functions_generated.mojo`), and the C header (`src/capi/mojolearn_functions.h:796` and `:907`).
- **Same body, by the entry.** Every function row of the schema sources (`src/core/schema/functions/*.json`) names
  the compiled entry that serves it: `"entry": {"table": ..., "operation": N}`. Two rows with the same table and
  operation run the same code. Grouping the 559 rows by (table, operation) gives 15 groups with more than one row;
  each is in the table below.
- **Same body, by reading.** Where two names have different entries, the entry's source file was read (the file and
  line are in the row).
- **Each package's own files** were read for names the schema does not carry: `python_capi/mojolearn_capi/__init__.py`,
  `__main__.py`, `_runtime.py`, `adapters/`, `python_capi/mojolearn_diagnostics.py`, and the hand-written runtime
  files of `cpp/`, `go/`, `julia/`, `r/`, `rust/`, `matlab/`, `lean/` and `src/mojo_api/`.
- The report of the other agent task (w510, the core table, verify tests and tools) did not exist when this was
  written; nothing here depends on it. Twin verify tests and twin tools are that task's subject and are named here
  only where a public name's merge changes them.

Classes used below:
- **TRUE DUPLICATE**: two public names, one body. One name is deleted.
- **PARAMETER**: two public names for the same work run a different way (which devices, which engine, which file
  form). The difference becomes a parameter of the name that stays.
- **NECESSARY**: kept, with the reason (the reference library has both names, a different operation, or a different
  input form).

## 1. Findings

### 1.1 True duplicates

| # | The two names | Where | Proof | Stays |
|---|---|---|---|---|
| T1 | `compute_propensity_score`, `trim_propensity`, `overlap_diagnostics`, `uplift_curve`, `qini_curve`, `perfect_uplift_curve`, `perfect_qini_curve`, `uplift_auc_score`, `qini_auc_score`: each at the top level and in `causal` (9 pairs) | every package | `src/core/schema/functions/causal_top.json:3` ("a second public path with the same rows ... on the same entry operations"); operations 0 to 8 of `mojolearn.causal.functions.v1` in both `causal.json:7-208` and `causal_top.json:7-208` | `causal.<name>` (causalml keeps them in its own modules, never at its top level) |
| T2 | `matmul` and `linalg.matmul` | every package | `src/core/schema/functions/linalg_matmul.json:3` ("the same Python object ... a second public path with the same row"); operation 0 of `mojolearn.linalg.functions.v1` in `linalg.json:7` and `linalg_matmul.json:6` | `linalg.matmul` (question 3) |
| T3 | `lowbit.unpack` and `lowbit.materialize` | every package | `src/core/schema/functions/lowbit.json:30` (the doc: "lowbit.unpack under its other name (the same function)"); operation 28 at `lowbit.json:12` and `:33` | `lowbit.unpack` |
| T4 | `linalg.expm`, `linalg.expm_multiply` and `pharmacometrics.expm`, `pharmacometrics.expm_multiply` | every package | operations 17 and 18 of `mojolearn.linalg.functions.v1`: `linalg.json:357`, `:377` and `pharmacometrics.json:134`, `:154` | `linalg.expm`, `linalg.expm_multiply` (SciPy: `scipy.linalg.expm`) |
| T5 | `LanguageModelConfig` = `ByteLanguageModelConfig`; `LanguageModelTrainer` = `SmallByteLanguageModelTrainer`; and the function `LanguageModelTrainer.parameter_registry` = `SmallByteLanguageModelTrainer.parameter_registry` | every package | schema `"alias_of"` on both rows (`src/capi/mojolearn_api.json`, the two `LM_BYTE` rows); Python binds one class to two names at `python_capi/mojolearn_capi/_generated_estimators.py:39852` and `:39854`; the function pair is operation 0 of `mojolearn.byte_lm.functions.v1` (`lm_byte.json:6`, `:26`) | one of each (question 4) |
| T6 | `GPT2Tokenizer` = `BpeTokenizer` (a deprecated alias that still ships) | every package | `"alias_of":"BpeTokenizer","public_alias":true,"deprecated_text":...` (`src/capi/mojolearn_api.json:176`); `_generated_estimators.py:39943` | `BpeTokenizer`. There are no users of the old name to protect |
| T7 | Three names for the library's numeric mode: `numeric_mode`, `linalg.numeric_mode`, `training.numeric_mode_used`; two for its vendor: `vendor`, `training.vendor_used` | every package | the docs of the rows: "A C library is one column and one mode, so this is also the mode every estimator of it runs in" (`numeric_mode`), "The numeric mode of this library's linalg kernels" and "The numeric mode the training functions of this library run in": one library, one answer | `numeric_mode`, `vendor`. (The methods `numeric_mode_used` / `vendor_used` on a loaded model answer for that model and stay.) |
| T8 | `cross_vendor.fold_pair(total, shard)` = `cross_vendor.ordered_fold([total, shard])`; `parallel_training.ordered_sum_gradients` = `cross_vendor.ordered_fold` | every package | the doc of `fold_pair` says so; `src/core/schema/functions/parallel_training.json:3` ("the same ordered fold body as cross_vendor.ordered_fold", operation 4 of `training/cross_vendor_fn_entry.mojo`) | `cross_vendor.ordered_fold` |
| T9 | `cross_vendor.trainer_state_hash(trainer)` beside `cross_vendor.state_hash(state)` | every package | the doc: "the same digest state_hash gives for that state" | `cross_vendor.state_hash`, taking a state or a trainer |
| T10 | `verify_identity` = `verify_lanes` | every package; command `python -m mojolearn identity` | `src/core/verify_documents.mojo:1421-1455`: `run_selection(lanes, "", False, repeats, False)` then `evidence_document`, the same two calls as `verify_lanes` at `:531-551`; only the printed lines and the `keep` / `out` argument names differ | `verify_lanes` (its `out` is `keep`; `check` becomes its parameter). Question 6 |
| T11 | `mcrisk.value_at_risk`, `mcrisk.expected_shortfall` beside `mcrisk.var_es` | every package | the docs: "Historical value at risk of a P&L sample (see var_es)"; `var_es` returns both numbers from the same sorted sample | `mcrisk.var_es` (question 10) |
| T12 | 13 functions importable from two places in Python only: `vario_estimate`, `standard_bins` (top level and `geostat`); `models.plan_for` (also `models.config`); `cross_val_score` (top level and `model_selection`); `import_model` (top level and `importers`); `clip_grad_norm_`, `cross_entropy` (top level and `training`); `f_classif`, `chi2`, `f_regression`, `r_regression`, `mutual_info_classif`, `mutual_info_regression` (top level and `feature_selection`) | Python | schema `"also_modules"` on the 13 rows, written by `tools/ops/gen_member_schema.py:4247` and `:8220`, read by `tools/ops/adapter_templates/python_template.py:1212` and `:3400` | the reference's module: `feature_selection`, `model_selection`, `geostat`, `training`, `importers`, `models.config` |
| T13 | 26 classes importable from two modules in Python: `KernelDensity` (`density`, `neighbors`), `DBSCAN` (`cluster`, `density`), `ExtraTreesClassifier/Regressor` (`ensemble`, `extratrees`), `RandomForestClassifier/Regressor` (`ensemble`, `randomforest`), `HDBSCAN` (`cluster`, `hdbscan`), `Nystroem`, `RBFSampler` (`kernel_approximation`, `kernel_methods`), `KernelRidge` (`kernel_ridge`, `kernel_methods`), `UMAP` (`manifold`, `umap`), `CausalLM`, `ParallelCausalLM`, `CausalLMState`, `GenerationStream`, `Checkpoint`, `SafetensorsFile`, `Tokenizer`, `HFConfig`, `ModelPlan` (`models` and one of `models.causal_lm`, `models.parallel_causal_lm`, `models.safetensors`, `models.tokenizer`, `models.config`), `Gaussian`, `Binomial`, `Poisson` (`mixedmodels`, `mixedmodels.families`), `Independence`, `Exchangeable`, `Autoregressive` (`mixedmodels`, `mixedmodels.cov_struct`) | Python | the `"modules"` list of each row in `src/capi/mojolearn_api.json` holds two names; `_generated_estimators.py:39866-39942` (`MODULES`) | scikit-learn's module (`neighbors.KernelDensity`, `cluster.DBSCAN`, `cluster.HDBSCAN`, `ensemble.*`, `kernel_approximation.*`, `kernel_ridge.KernelRidge`); `umap.UMAP` (umap-learn); `mixedmodels.families.*` and `mixedmodels.cov_struct.*` (statsmodels); `models.*` |
| T14 | Every estimator class is also a top-level name in Python: `mojolearn.KMeans` beside `mojolearn.cluster.KMeans` (308 estimator rows name a module) | Python | `python_capi/mojolearn_capi/__init__.py:52-56` (every name of `ESTIMATORS` put in the package's globals) and `:59-62` ("every estimator is also top-level") | question 1 |
| T15 | `verify(tamper=, test=)` beside `verify_lanes(lanes=, tamper=, ...)`: two functions that run verify; Go and Rust add a third, `VerifyTest` / `verify_test` | every package: Python (`python_capi/mojolearn_capi/_generated_functions.py:15512`), Go (`go/mojolearn/functions_generated.go:15065`, `:15586`, `:15592`), Rust (`rust/mojolearn/src/functions.rs:6549`, `:34224`, `:34230`), C++ (`cpp/include/mojolearn/functions.hpp:13423`, `:13844`), MATLAB (`+mojolearn/verify.m`, `verify_lanes.m`), Lean (`lean/Mojolearn/Generated/Verify.lean:44`), Mojo (`src/mojo_api/verify_generated.mojo:67`) | both run the library's verify tests through the exported C functions; `verify` returns one row per test, `verify_lanes` the evidence document and the printed lines | one `verify`, with `lanes=`, `tamper=`, `repeats=`, `out=` and a `rows` / `document` return choice (question 6) |
| T16 | `python -m mojolearn verify --all`, `--classic`, `--neural`: three switches that do nothing | command line | `python_capi/mojolearn_capi/__main__.py:27` and `:133-137` ("each runs every lane") | removed |
| T17 | `Mamba1DecodeSession(block, state)` and `block.decode_session(state)` (also `Mamba2`, `Mamba3`, `Transformer`): two ways to make the same object | every package | the class rows take `block`, `state`; the blocks' method list has `decode_session` (`src/capi/mojolearn_api.json`, `NN_BLOCK` rows) | the method; the four classes stay as what it returns, without a public constructor |
| T18 | `BpeTokenizer(ranks_file)` and `BpeTokenizer.from_ranks_file(...)` | every package | the constructor's only data parameter is `ranks_file`; the named constructor row `BpeTokenizer.from_ranks_file` | the constructor |
| T19 | `DampedETS` beside `ETS(damped=True)` | every package | `ETS` parameters: `season_length, model, damped, alpha, beta, phi, gamma`; `DampedETS` ("Holt's damped additive trend model, ETS(A,Ad,N)"): `season_length, error, alpha, beta, phi` | `ETS` |
| T20 | `Session.multi_head_attention` and `Sequential.multihead_attention`: one operation, two spellings | every package | method lists of the two rows | `multihead_attention` on both (PyTorch: `MultiheadAttention`) |
| T21 | Rust: every estimator at the crate root and under `estimators::` (`mojolearn::KMeans`, `mojolearn::estimators::KMeans`); `verify`, `verify_coverage`, `verify_test` at the root and under `functions::` | Rust | `rust/mojolearn/src/lib.rs:13-18` (`pub mod estimators; pub mod functions; pub use estimators::*; pub use functions::{verify, ...}`) | decided with question 1: one path. Recommendation: the root for estimators (the modules `estimators` and `functions` made private where the root re-exports them), as Rust crates usually do |

### 1.2 Can be a parameter

| # | The names | Where | Proof | Becomes |
|---|---|---|---|---|
| P1 | 35 functions of `parallel_classical` (19), `parallel_ensemble` (6), `parallel_forecasting` (4), `parallel_gaussian_process` (2), `parallel_graph` (2), `parallel_preprocessing` (2) that take `(estimator, ..., devices)`, beside the estimator's own `fit`, `predict`, `transform`, `forecast`, `score_samples`. 23 are GPU only | every package | `src/parallel/parallel_classical_fn_entry.mojo:9-21`: the function checks the estimator's class and the device list, then runs "the plain owner of the estimator ... with the thread's DEVICE PLAN bound"; "a fit function FITS THAT STATE IN PLACE"; `:24-29`: the member's own fit and call admission runs. `src/core/schema/functions/parallel_ensemble.json:3`, `parallel_forecasting.json:3` ("The forecaster's own predict / forecast method ... runs each range"), `parallel_gaussian_process.json:3` ("the member's own one-vs-rest fit under the device plan"), `parallel_preprocessing.json:3`, `parallel_graph.json:3` | `devices=` on the estimator (section 2.1) |
| P2 | `parallel_classical.bootstrap`, `permutation_test`, `monte_carlo_integrate` beside `resample.bootstrap`, `permutation_test`, `monte_carlo_integrate` | every package | `src/parallel/parallel_classical_fn_entry.mojo:1129`: the parallel entry calls `resample_fn_entry_v1` with the same request, "the devices appended after it" (`:32-36`); the result classes are the same (`parallel_classical.json:291`, `:330`, `:364`) | `devices=` on the three `resample` functions |
| P3 | `parallel_model_selection.cross_val_score(..., devices)` beside `cross_val_score(..., device)` | every package | `src/core/schema/functions/parallel_model_selection.json:3`: the same fold source (`model_selection/msel_fn_entry.mojo` `_descriptor_folds`), each fold a clone on device f mod len(devices) | `devices=` on `model_selection.cross_val_score` |
| P4 | Six classes that are an existing estimator spread over several GPUs: `ParallelForestPredictor(estimator, devices)`, `ParallelQueries(estimator, devices, rows_per_shard)`, `ReferenceShardedNeighbors`, `DistributedIVFIndex.from_index(index, devices)`, `ParallelCausalLM` (one device per layer), `ParallelByteLanguageModelTrainer` | every package | their docs: "the answers are the estimator's own" (`ParallelQueries`, `ReferenceShardedNeighbors`), "the answers are the index's own" (`DistributedIVFIndex`), "Output and state mathematics are the ordinary CausalLM path" (`ParallelCausalLM`), "every schedule runs the same identical model kernels" (`ParallelByteLanguageModelTrainer`) | `devices=` on the forest's, the neighbors estimators', `KernelDensity`'s and `IVFIndex`'s predict / query / search; `CausalLM(device_map=...)` (Hugging Face's name for one device per layer); `SmallByteLanguageModelTrainer(devices=, schedule=)` |
| P5 | `linalg_fast.to_bf16`, `from_bf16`, `matmul_bf16` beside `linalg.to_bf16`, `from_bf16`, `matmul_bf16` | every package | `src/core/schema/functions/linalg_fast.json:3-4`: a different entry (`gemm/linalg_fast_fn_entry.mojo`, the Apple `fast` kernel, GPU only) with "their own signatures (no device)". The work is the same conversion and product; the engine differs | the `linalg` names. In a `fast` library on an Apple GPU they run the `fast` kernel (AGENTS.md: `fast` is `identical` with relaxations switched on, never a separate interface). `linalg_fast.has_bf16` moves to `linalg.has_bf16`; the module `linalg_fast` goes |
| P6 | Five named constructors of `SmallByteLanguageModelTrainer`: `from_checkpoint`, `from_checkpoint_binary`, `from_checkpoint_bytes`, `for_inference`, `for_inference_from_checkpoint`; three writers: `save_checkpoint`, `export_checkpoint`, `export_checkpoint_binary` | every package | the 5 constructor rows and 3 method rows in `src/capi/mojolearn_api.json` (`LM_BYTE`) | `from_checkpoint(source, *, inference=False)` (a path or bytes; the file says its own form); `save_checkpoint(path, *, format="json" or "binary")` |
| P7 | `Sequential.from_checkpoint` and `Sequential.load` | every package | two constructor rows on one class | `Sequential.load` (PyTorch and Keras users look for `load`) |
| P8 | `verify_graph`, `verify_distributed_program`, `verify_partitioned_program`: each runs the verify tests of one profile and writes its own report format | every package; commands `verify-graph`, `verify-distributed-program`, `verify-partitioned-program` | `src/core/verify_profiles.mojo:191-193` (`profile_lanes("graph.", ...)` then `verify_outcomes_selected`), `:305-330` (the same for "distributed." and "partitioned."); `verify_lanes` already takes `profile` (`verify_documents.mojo:531`) | `verify_lanes(profile="graph" / "distributed" / "partitioned", expect=...)`. Question 6 |
| P9 | `verify_model` (command `verify-model`), `verify_check_model` (command `verify --check`), `models.verify_catalog_entry`: three checks of a saved model file against recorded digests | every package | their docs in `src/capi/mojolearn_api.json` (rows `verify_model`, `verify_check_model`, `models.verify_catalog_entry`) | one `verify_model(path, inputs=, expect=, sha256=, method=)`. Question 6 |
| P10 | `RadiusNeighbors(radius).radius_neighbors` beside `NearestNeighbors(radius=).radius_neighbors` | every package | `NearestNeighbors` parameters include `radius`, methods `kneighbors, radius_neighbors, radius_neighbors_graph`; `RadiusNeighbors`: `radius, metric, algorithm, p`, method `radius_neighbors`. scikit-learn has no `RadiusNeighbors` class. The two have separate state kinds (`src/neighbors/archive_member_neighbors.mojo:319-348`), so the merge's first step is to compare the two bodies | `NearestNeighbors`; a saved `RadiusNeighbors` file loads as it |
| P11 | On 14 layer classes: `forward` and `forward_tensor`, `backward` and `backward_tensor`; on `SGD`, `Adam`, `AdamW`: `step` and `step_device`; `ImportedProgram.run` and `run_torch` | every package | the method lists; `forward_tensor` takes "a tensor id of `session`", `forward` a host array: the same layer, the argument's home differs | one `forward`, `backward`, `step`, `run`: the argument's type (a host array, a session tensor, a device tensor) selects the path once per call |
| P12 | Two command programs with separate subcommands: `mojolearn doctor / bug-report / unpack-fast` (`python_capi/mojolearn_diagnostics.py:371-382`) and `python -m mojolearn verify / env / identity / ...` (`__main__.py`). `mojolearn doctor` asks the core the same question as `python -m mojolearn env` (`mojolearn_diagnostics.py:8-10`) | Python | the two files | one table of subcommands answered by both spellings (`mojolearn X` and `python -m mojolearn X`, as `pip` and `python -m pip`). The diagnostics stay in their own module, which must run when the library cannot load |
| P13 | `DARTRegressor`, `DARTClassifier` | every package | LightGBM and XGBoost select DART by a parameter (`boosting_type="dart"`, `booster="dart"`); the two classes take LightGBM's parameter names, which no other class of ours takes | question 7 |

### 1.3 Necessary (kept, with the reason)

| # | The names | Reason |
|---|---|---|
| N1 | `Pipeline` and `make_pipeline`, `FeatureUnion` and `make_union`, `ColumnTransformer` and `make_column_transformer`, `make_scorer` | scikit-learn has both |
| N2 | `covariance.empirical_covariance`, `shrunk_covariance`, `ledoit_wolf`, `ledoit_wolf_shrinkage`, `oas` beside `EmpiricalCovariance`, `ShrunkCovariance`, `LedoitWolf`, `OAS` (four of the functions share operation 0 of `mojolearn.covariance.v1`, `covariance.json:7-124`, with the estimator chosen by a request word) | scikit-learn has every one of these functions and classes |
| N3 | `manifold.spectral_embedding` and `SpectralEmbedding`; `sparse_encode` and `SparseCoder`; `fit_transform`, `fit_predict` beside `fit` | scikit-learn has both |
| N4 | `metrics.mean_squared_error` and `root_mean_squared_error`, `homogeneity_completeness_v_measure`, `precision_recall_fscore_support` beside their single metrics; `metrics.regression_report`, `metrics.ranking_report` | the first four are scikit-learn's names; the two reports compute several metrics in one pass over the data, the same pattern |
| N5 | `concordance_index` (lifelines) and `concordance_index_censored` (scikit-survival); `false_discovery_control` (SciPy) and `multipletests` (statsmodels); `mannwhitneyu` and `ranksums` (SciPy, two different tests); `black_scholes` and `black_scholes_merton` (py_vollib); `predict_cumulative_hazard` (lifelines) and `predict_cumulative_hazard_function` (scikit-survival) | each name is the one a different reference's users look for, with that reference's arguments and result |
| N6 | `GradientBoosting` (CatBoost's parameters) beside `GradientBoostingClassifier` / `GradientBoostingRegressor` (scikit-learn's); `SVC` and `LinearSVC`; `PCA` and `IncrementalPCA`; `MDS` and `ClassicalMDS`; the Theta and Croston families (statsforecast's class names); `LSTM*`, `GRU*`, `RNN*` (PyTorch's three modules) | the references have these as separate classes, with different parameters or algorithms |
| N7 | The named constructors `from_pretrained`, `load`, `from_json`, `from_config`, `open`, `from_nmtran`, `from_arrays`, `from_text`, `from_files`, `from_token_bytes` | each takes a different input form (a file, arrays, a config), and is the reference's own idiom (`Embedding.from_pretrained`, `Tokenizer.from_pretrained`) |
| N8 | Tokenizer methods `encode`, `encode_batch`, `decode`, `decode_bytes`, `decode_batch`, `decode_bytes_batch` | tiktoken and Hugging Face tokenizers have them under these names |
| N9 | Layer classes (`Conv2d`, `LayerNorm`, ...), `Session` operations (`session.conv2d`), and `Sequential` builder methods (`model.conv2d(...)`) | PyTorch has the class and the function form (`torch.nn.Conv2d`, `torch.nn.functional.conv2d`); the `Sequential` method appends a layer to a model, which is a different operation from running one |
| N10 | `hdbscan.approximate_predict`, `membership_vector`, `all_points_membership_vectors` as module functions | the `hdbscan` library has them as module functions taking the clusterer |
| N11 | In each language package: the typed class of every estimator and one generic `Estimator` made by name (`cpp/README.md:211`, `lean/README.md:208`, `r/README.md:27-45`, Julia's `Estimator`, Go's and Rust's generic estimator) | the generic form is the base every typed class is built on, and is what `load_model` and `from_framework` return when the class is only known at run time |
| N12 | Rust's two crates, `mojolearn-sys` (the C declarations) and `mojolearn` | Rust's convention for a C library; `mojolearn-sys` is not a second interface to the estimators |
| N13 | AnnData and MuData functions (`pp.neighbors`, `tl.rank_genes_groups`, `gr.spatial_neighbors`, ...) beside the core functions they call (`neighbors_graph`, `rank_genes_groups`, `spatial_neighbors`) | a different input form: the adapter takes the framework's object and writes its slots (AGENTS.md "Adapters map to what the framework's users expect"); it computes nothing |
| N14 | `adapters.max.run(program, *buffers)` beside `ImportedProgram.run` | the same reason: MAX's buffers in, MAX's buffers out |
| N15 | `DistributedProgram`, `PartitionedProgram`, `ImportedProgram` beside `Program` | they are what `Program.distribute`, `Program.partition` and `import_model` return, each with its own state; none has a second way to be made once `Session.load_distributed` / `load_partitioned` are counted as loaders of their own file form |
| N16 | `verify_tamper_test`, `verify_cross_check`, `verify_compare`, `verify_commitment`, `verify_challenge`, `verify_report`, `verify_env`, `verify_check_fixture`, `verify_install_reference`, `verify_show_paths`, `verify_generation`, `verify_causal_lm`, `verify_recipe`, `recipe`, `check`, `check_verdict`, `conformance_export / validate / diff` | each is a different operation (read from their docs and from `src/core/verify_documents.mojo`); public verify stays public and whole (AGENTS.md "Public verify and evidence tests") |
| N17 | `GEEResults`, `MixedLMResults`, `MixedGLMResults`, `UnobservedComponentsResults` bound to their model classes in Python (`_generated_estimators.py:22966`, `:23043`, `:23119`, `:36174`) | statsmodels' `fit` returns an object of these names; code written for statsmodels checks for them |
| N18 | `mojolearn.exceptions.NotFittedError` beside `mojolearn.NotFittedError` (and the other exception classes) | scikit-learn's users import `sklearn.exceptions.NotFittedError`; this is a decision for Andrew only if T14 is decided strictly (question 1) |

| N19 | `Sequential.global_max_pool` beside `Sequential.adaptive_max_pool` (PYTORCH_ALIGNMENT S6 listed the pair; lane w677, audit w677a, 2026-12-23) | two answers: `global_max_pool` is the maximum over each GRAPH's nodes, one row per graph (PyTorch Geometric's `global_max_pool`, a reference with its own name), `adaptive_max_pool` pools a sample's spatial axis to a size (PyTorch's `AdaptiveMaxPool*d`); neither input nor answer is the other's |

### 1.4 Not a duplicate, but found on the way: names in the wrong place

126 functions of the schema have no module (the top level). 46 of them are the library's own (20 about the installed
library: `numeric_mode`, `vendor`, `runtime_report`, `digest`, `resident_open`, ...; 26 verify and conformance
commands). The other 80 are general-purpose functions whose reference keeps them in a module, and for several we
already ship that module with their neighbours in it:

| Top-level names now | Where the reference's users look | Our module |
|---|---|---|
| `lu_factor`, `lu_solve`, `solve`, `lstsq` | `scipy.linalg` | `linalg` (already holds `qr`, `eigh`, `svd`, `expm`) |
| `randomized_svd`, `sparse_encode`, `johnson_lindenstrauss_min_dim` | `sklearn.utils.extmath`, `sklearn.decomposition`, `sklearn.random_projection` | `decomposition`, `random_projection` |
| `mannwhitneyu`, `ranksums`, `wilcoxon`, `ttest_ind`, `ttest_rel`, `ttest_1samp`, `ttest_confidence_interval`, `false_discovery_control`, `ks_2samp`, `rankdata`, `multipletests`, `kpss_test`, `select_d` | `scipy.stats`, `statsmodels.stats.multitest`, `statsmodels.tsa.stattools` | a new `stats` module (the two statsmodels time-series names in `tsa`) |
| `logrank_test`, `multivariate_logrank_test`, `concordance_index`, `concordance_index_censored`, `concordance_index_ipcw`, `cumulative_dynamic_auc`, `brier_score`, `integrated_brier_score`; the classes `KaplanMeierFitter`, `CoxPHFitter`, `CoxTimeVaryingFitter` | `lifelines.statistics`, `lifelines.utils`, `sksurv.metrics` | `survival` (already holds 7 functions) |
| `woe_binning`, `woe_transform`, `select_features_by_iv`, `scorecard_points`, `scorecard_score`, `population_stability_index`, `characteristic_stability_index`, `scorecard_ks`, `logistic_inference`, `logistic_conf_int` | scorecard libraries | a new `scorecard` module |
| `tanimoto_similarity`, `minmax_similarity`, `fingerprint_distances`, `fingerprint_kneighbors`, `fingerprint_radius_neighbors_graph` | RDKit | `chem` (already holds 6 functions) |
| `refine`, `knn_graph`, `neighbors_graph`, `shared_neighbors_graph`, `connected_components`, `spatial_neighbors`, `spatial_autocorr`, `ripley`, `nhood_enrichment`, `co_occurrence`, `rank_genes_groups` | cuVS, Scanpy, Squidpy, `scipy.sparse.csgraph` | `neighbors` for the first four; a `graph` module for the rest (the graph estimators `PageRank`, `Louvain`, `Leiden`, `PAGA`, `PhenoGraph` are top level today and go with them) |
| `layer_norm_forward`, `layer_norm_backward` | they sit beside `training.linear_forward`, `training.rms_norm_forward` | `training` |
| `vario_estimate`, `standard_bins`, `cross_val_score`, `import_model`, `clip_grad_norm_`, `cross_entropy`, the six `feature_selection` functions | see T12 | the module of T12 |
| 107 estimator classes with no module (the forecasting classes, the covariance estimators beside `covariance.MinCovDet`, the layers, the optimizers beside `training.SGD`, the IVF indexes beside `neighbors.NearestNeighbors`, ...) | their reference's module | `forecasting`, `covariance`, `nn`, `training`, `neighbors`, `preprocessing`, `cluster`, `survival`, `graph` |

This is question 2: it is a rename of public names, not the removal of a duplicate, and it belongs to the same change
as T12 to T14 because all four decide what a module is.

## 2. The target interface

### 2.1 `devices`: one parameter instead of 39 functions and 6 classes (P1 to P4)

The one name is the estimator's own method. The parameter is `devices`, already the name on the six classes that
take several devices today (`Sequential`, `Session`, `Program`, `ImportedProgram`, and the ones this plan folds in).

```
est = LogisticRegression(..., device="gpu", devices=(0, 1))   # devices=None: one device, as today
est.fit(X, y)            # what parallel_classical.fit_logistic(est, X, y, devices=(0, 1)) does today
est.predict(X)           # spread over the same devices where the estimator has a spread predict
```

- `devices` is a constructor parameter beside `device`, a tuple of GPU indices or `None` (the default: one device,
  today's behaviour, today's bits). It is read once per fit or call, at admission, where `device` is read: the
  estimator's entry binds the device plan (`core/device_plan.mojo` `device_plan_enter`) that the parallel function
  binds today, and releases it in the same place. Nothing is added inside any loop, and a caller who does not pass
  `devices` pays one compare.
- The shard sizes the functions take become keywords of the same constructor, with today's names and defaults:
  `series_per_shard` (`ARIMA`, `ExponentialSmoothing`), `rows_per_shard` (`RBFSampler`, the neighbors and
  `KernelDensity` queries), `trees_per_shard` (the forests), `columns_per_shard` (`StandardScaler`, `MinMaxScaler`).
- On a library that cannot spread that estimator (the CPU library for the 23 GPU-only drivers), `devices` other
  than `None` is refused at admission with today's words (`parallel/parallel_plan_run.mojo` `plan_vendor_admit`).
- scikit-learn has no such parameter, so there is no reference name to match; `devices` is ours and is already
  public. For `CausalLM` the reference has one: Hugging Face's `device_map`.

| Today | Becomes |
|---|---|
| `parallel_classical.fit_logistic` | `LogisticRegression(devices=).fit` |
| `parallel_classical.fit_gram_estimator` | `LinearRegression`, `Ridge`, `PCA`, `TruncatedSVD` `(devices=).fit` |
| `parallel_classical.fit_coordinate_descent` | `Lasso`, `ElasticNet` `(devices=).fit` |
| `parallel_classical.fit_kmeans` | `KMeans(devices=).fit` |
| `parallel_classical.fit_svm`, `predict_svm` | `SVC`, `SVR` `(devices=)`: `fit`, `predict`, `decision_function` |
| `parallel_classical.fit_gaussian_process`, `predict_gaussian_process` | `GaussianProcessRegressor(devices=)`: `fit`, `predict(return_std=)` |
| `parallel_gaussian_process.fit_gaussian_process_classifier`, `predict_gaussian_process_classifier` | `GaussianProcessClassifier(devices=)`: `fit`, `predict`, `predict_proba` |
| `parallel_classical.fit_dbscan`, `fit_hdbscan` | `DBSCAN(devices=).fit`, `HDBSCAN(devices=).fit` |
| `parallel_classical.fit_gaussian_mixture`, `predict_gaussian_mixture` | `GaussianMixture(devices=)`: `fit`, `predict`, `predict_proba`, `score_samples` |
| `parallel_classical.fit_cholesky`, `solve_cholesky` | `linalg.Cholesky(devices=)`: `fit`, `solve` |
| `parallel_classical.fit_kernel_method`, `apply_kernel_method` | `KernelRidge(devices=)`: `fit`, `predict`; `Nystroem(devices=)`: `fit`, `transform` |
| `parallel_classical.transform_rbf_sampler` | `RBFSampler(devices=, rows_per_shard=).transform` |
| `parallel_classical.fit_arima`, `parallel_forecasting.predict_arima`, `forecast_arima` | `ARIMA(devices=, series_per_shard=)`: `fit`, `predict`, `forecast` |
| `parallel_classical.fit_exponential_smoothing`, `parallel_forecasting.predict_exponential_smoothing`, `forecast_exponential_smoothing` | `ExponentialSmoothing(devices=, series_per_shard=)`: `fit`, `predict`, `forecast` |
| `parallel_ensemble.fit_boosting` | `GradientBoosting`, `GradientBoostingClassifier`, `GradientBoostingRegressor` `(devices=).fit` |
| `parallel_ensemble.fit_ordered_rmse`, `fit_feature_freq` | `OrderedRMSE(devices=).fit`, `ExperimentalTwoLevelFeatureFreq(devices=).fit` |
| `parallel_ensemble.fit_forest`; class `ParallelForestPredictor` | `RandomForest*`, `ExtraTrees*` `(devices=, trees_per_shard=)`: `fit`, `predict`, `predict_proba` |
| `parallel_ensemble.fit_isolation_forest`, `score_isolation_forest` | `IsolationForest(devices=)`: `fit`, `score_samples`, `decision_function`, `predict` |
| `parallel_graph.fit_graph`, `transform_umap` | `AgglomerativeClustering`, `SpectralClustering`, `UMAP` `(devices=)`: `fit`, and `UMAP.transform` |
| `parallel_preprocessing.fit_scaler`, `transform_scaler` | `StandardScaler`, `MinMaxScaler` `(devices=, columns_per_shard=)`: `fit`, `transform`, `inverse_transform` |
| `parallel_classical.bootstrap`, `permutation_test`, `monte_carlo_integrate` | `resample.bootstrap(..., devices=None)`, `resample.permutation_test(..., devices=None)`, `resample.monte_carlo_integrate(..., devices=None)` |
| `parallel_model_selection.cross_val_score` | `model_selection.cross_val_score(..., devices=None)` |
| `parallel_training.ordered_sum_gradients` | `cross_vendor.ordered_fold` (T8) |
| classes `ParallelQueries`, `ReferenceShardedNeighbors` | `NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor`, `KernelDensity` `(devices=, rows_per_shard=)`: their own `kneighbors`, `predict`, `predict_proba`, `score_samples` |
| `DistributedIVFIndex.from_index(index, devices)` | `IVFIndex(devices=)`: `fit`, `search` |
| class `ParallelCausalLM` | `CausalLM(..., device_map=None)`, `CausalLM.load(..., device_map=None)` |
| class `ParallelByteLanguageModelTrainer` | `SmallByteLanguageModelTrainer(..., devices=None, schedule="replica")` (or the name question 4 keeps) |
| `parallel_classical.device_plan_log` | stays, as the top-level `device_plan_log` beside `runtime_report`: it reports on the library, not on one estimator |

After this the modules `parallel_classical`, `parallel_ensemble`, `parallel_forecasting`, `parallel_gaussian_process`,
`parallel_graph`, `parallel_model_selection`, `parallel_preprocessing`, `parallel_training`, `parallel_neighbors`,
`parallel_neighbors_reference`, `parallel_ivf` and `models.parallel_causal_lm` no longer exist in any package.

### 2.2 The other merged groups

| Group | The one name and its signature | Where its reference's users look |
|---|---|---|
| T1 | `causal.compute_propensity_score(X, treatment, p_model, X_pred, treatment_pred, calibrate_p, clip_bounds, *, device)` and the eight others; names, order and defaults unchanged | causalml's modules |
| T2 | `linalg.matmul(a, b, transpose_a, transpose_b, out, identical, *, device)`, defaults unchanged | `numpy.linalg.matmul` |
| T3 | `lowbit.unpack(weights, what, *, device)`, unchanged | ours |
| T4, P5 | `linalg.expm`, `linalg.expm_multiply`; `linalg.to_bf16(x, *, device)`, `linalg.from_bf16(bits, *, device)`, `linalg.matmul_bf16(a, b, transpose_a, transpose_b, out, *, device)`, `linalg.has_bf16()`, defaults unchanged | `scipy.linalg` |
| T5, P6 | one config class and one trainer class (question 4); `Trainer.from_checkpoint(source, *, inference=False, device=None)`; `trainer.save_checkpoint(path, *, format="json")` | PyTorch's `torch.load` / `torch.save` pair |
| T7 | `numeric_mode()`, `vendor()` | ours |
| T8, T9 | `cross_vendor.ordered_fold(gradients, prefix, *, device)`, unchanged; `cross_vendor.state_hash(state)` where `state` is a state or a trainer | ours |
| T10, T15, P8 | `verify(lanes=None, *, units=None, profile=None, quick=False, repeats=1, tamper=False, smoke=False, expect=None, out=None, check=False, as_json=False)`; `python -m mojolearn verify [--profile graph]` | ours |
| P9 | `verify_model(path, *, inputs=None, expect=None, sha256=None, method=None, estimator=None, numeric_mode=None, device=None)`; `python -m mojolearn verify-model` | ours |
| T11 | `mcrisk.var_es`, its signature unchanged, returning both numbers | ours |
| T17 | `block.decode_session(state)` | ours |
| T18, P7 | `BpeTokenizer(ranks_file)`; `Sequential.load(path)` | tiktoken; PyTorch |
| T19 | `ETS(season_length, model, damped, alpha, beta, phi, gamma, ...)`, its signature unchanged | statsforecast's `AutoETS(damped=)` |
| T20 | `multihead_attention` | `torch.nn.MultiheadAttention` |
| P10 | `neighbors.NearestNeighbors(n_neighbors, radius, metric, algorithm, p, ...).radius_neighbors(X)`, its signature unchanged | `sklearn.neighbors.NearestNeighbors` |
| P11 | `layer.forward(x)`, `layer.backward(grad)`, `optimizer.step(...)`, `program.run(*inputs)`: the argument may be a host array, a session tensor or a device tensor | `torch.nn.Module.forward`, `Optimizer.step` |
| P12 | `mojolearn <command>` and `python -m mojolearn <command>` answer the same table: `verify`, `verify-model`, `env`, `doctor`, `bug-report`, `unpack-fast`, `check-fixture`, `install-reference`, `conformance ...`, `cross-vendor coordinator`, `--cite` | `pip` / `python -m pip` |
| T12, T13 | one module per name, the reference's (the "Stays" column of each row) | scikit-learn, statsmodels, umap-learn, GSTools, PyTorch |

## 3. The work, in waves

Each wave is one bundle: every agent task of the wave is merged into the integration branch together, then one
compile and one CPU check (AGENTS.md "One merge, one gate, per wave"). No wave needs a GPU machine before the release.
Agents edit the schema sources, the Mojo code and the generator templates; the orchestrator runs the generators
(`tools/ops/gen_member_schema.py`, `tools/ops/gen_function_schema.py`, `tools/ops/gen_adapters.py --lang <each>`,
`tools/ops/gen_verify_table.py`) at the merge, since agents run nothing. No agent edits a generated file.

What must hold in every wave:
- **Bits.** The same bits on every vendor and the CPU column within the version. A merged name must give the bits
  the deleted name gave on the same inputs (same kernels: no measurement is needed, AGENTS.md "When a removal needs
  a measurement"); where a merge picks one of two bodies (P5, P10), every column changes together and the report
  says "bits change".
- **Verify keeps working and can still fail.** Each wave that removes a public name moves that name's verify test
  onto the name that stays in the same change, and shows it with `tools/ops/wheel_verify_smoke.sh`. No verify
  coverage is dropped: a deleted twin's test is deleted only when the kept name's test runs the same body with the
  same inputs; a parallel function's test becomes a case of the estimator's test with `devices` set.
- **Care.** `devices`, `profile`, `format` and the other new parameters are read once per call, outside every loop.
  Each agent's report has one row per changed function.
- **Removed public names get the tombstone parts**, as `torch.ops.mojolearn.train` did
  (`python_capi/mojolearn_capi/adapters/torch.py:10-12`): an entry added to `docs/TOMBSTONES.md` naming the commit
  the code is recoverable at, and a patch under `experiments/removed/` (in the repository since 2026-12-21). Nothing in
  `docs/TOMBSTONES.md` or `docs/apple-fast/EXPERIMENTS.md` is edited or removed.
- **No old spelling is kept as an alias.** There are no users to carry across, and an alias is the duplicate this
  plan removes. A removed name is refused by name with the new spelling in the message only where the core already
  has such a refusal table; no new compatibility layer is written.

### Wave 1: second paths to one body (T1 to T9, T11 to T13, T16, T18 to T21)

No code path changes; rows are deleted or renamed.
- **Schema sources.** Delete `src/core/schema/functions/causal_top.json` and `linalg_matmul.json`. Delete the rows
  `materialize` (`lowbit.json:29`), `expm` and `expm_multiply` (`pharmacometrics.json:134`, `:154`),
  `LanguageModelTrainer.parameter_registry` (`lm_byte.json:26`), `linalg.numeric_mode`, `training.numeric_mode_used`,
  `training.vendor_used`, `cross_vendor.fold_pair`, `cross_vendor.trainer_state_hash` (its trainer form becomes an
  accepted value of `state_hash`), `parallel_training.ordered_sum_gradients` (and its file), `mcrisk.value_at_risk`,
  `mcrisk.expected_shortfall`. Delete the alias rows of `src/core/schema/lm_byte.json` and `lm_tokenizer.json`
  (`"alias_of"`), the `BpeTokenizer.from_ranks_file` row, the `DampedETS` row (`forecast_seq.json`). Rename
  `Session.multi_head_attention`. Reduce every two-name `"modules"` list to one name.
- **Core.** Remove the route rows, operation codes and refusal texts that only the deleted rows reached (the
  `fold_pair` and `ordered_sum_gradients` operations of `training/cross_vendor_fn_entry.mojo`, the two mode and
  vendor answers of the linalg and training entries, the `DampedETS` member if `ETS(damped=True)` reaches the same
  fit; if it does not, the first step is to make it reach it and the report says "bits change"). Each removal names
  its proof that nothing else calls it.
- **Generators.** Remove `also_modules` (`tools/ops/gen_member_schema.py:4247-4260`, `:8220-8236`;
  `tools/ops/adapter_templates/python_template.py:1212-1214`, `:3400`; `plan.py:668`), `alias_of`, `public_alias` and
  `deprecated_text` handling, and the Python package's deprecated-name hook
  (`python_capi/mojolearn_capi/__init__.py:53-56`, `:66-79`, `:113-116`).
- **Each language package** follows from regeneration; the hand-written runtime files that name a removed function
  are edited in the same wave (search each of `cpp/include/mojolearn/mojolearn.hpp`, `go/mojolearn/runtime*.go`,
  `julia/Mojolearn.jl/src/runtime.jl`, `r/mojolearn/R/model.R`, `rust/mojolearn/src/runtime.rs`,
  `matlab/mojolearn/+mojolearn/*.m` that are not generated, `lean/Mojolearn/Runtime.lean`, `src/mojo_api/member.mojo`
  for the removed names; `tools/ops/adapter_templates/matlab_own_names.txt` and `r_attached_names.txt` lose them).
- **Command line.** Remove `--all`, `--classic`, `--neural` (`__main__.py:27`, `:133-137`, written by the template).
- **Verify and tests.** The verify tests of the deleted rows (`"conformance": {"verify": ...}` inside each deleted
  row, and their entries in `src/core/verify_coverage.tsv`) go with the rows; the kept row's test already runs the
  same operation. The conformance cases of `src/capi/tests/` that name a deleted path are re-pointed at the kept
  path. The forms tests (`tools/ops/adapter_forms.sh`) regenerate.
- **Docs.** `docs-site` pages and README examples that use a removed spelling; `docs-site/api_exclude.txt` loses the
  removed names.

### Wave 2: `devices` (P1 to P4)

- **Schema sources.** Add `devices` (and the shard-size keywords) to the estimator rows of section 2.1 in
  `src/core/schema/*.json` and to the three `resample` rows and `cross_val_score`. Delete
  `src/core/schema/functions/parallel_classical.json` (keeping `device_plan_log` as a `runtime.json` row),
  `parallel_ensemble.json`, `parallel_forecasting.json`, `parallel_gaussian_process.json`, `parallel_graph.json`,
  `parallel_model_selection.json`, `parallel_preprocessing.json`, and the `PARALLEL` family's four class rows in
  `src/core/schema/parallel.json`, `ParallelCausalLM` and `ParallelByteLanguageModelTrainer` with their constructor
  rows.
- **Core.** The per-driver sequence of `src/parallel/parallel_classical_fn_entry.mojo` and
  `parallel_fn_entry.mojo` (the class check is no longer needed; the device list's admission, the driver's
  numeric-mode rule, the per-driver checks, `device_plan_enter` / `device_plan_exit`, the series split and the
  twin cache of `parallel_drive.mojo`) moves behind the member's own fit and call admission, entered only when
  `devices` is set. The function entries, their two route files (`function_rows_p1a.mojo`, `function_rows_p1b.mojo`)
  and the `PARALLEL` member family's wrappers (`parallel_member.mojo`,
  `member_route_rows_parallel.mojo`) are deleted once nothing routes to them. The kernels and the drivers
  (`parallel_drive.mojo`, `parallel_plan_run.mojo`, the shard and forecast files) stay: they are the body.
  `fast` code stays in its marked module (`parallel_classical_fn_entry_fast.mojo` becomes the `fast` side of the new
  seam, AGENTS.md "Separate `fast` at the first divergence").
- **Verify.** The five multi-device tests of `src/core/schema/verify_lanes.d/multi_gpu_drivers.json` and the 39
  functions' own verify entries become cases of the estimators' tests with `devices` set to two ranks on one GPU,
  each required to give the one-device digest (AGENTS.md: "the verify's multi-driver check runs every multi-device
  driver with two ranks on one GPU and requires the one-device bits"). `verify_distributed_program` and
  `verify_partitioned_program` are not touched by this wave.
- **Tools.** `tools/dev/multi_gpu_checks.py` and `tools/ops/cross_vendor_once.sh` call the estimators with
  `devices`.
- **Languages.** Regeneration removes the twelve modules from every package; the hand-written MATLAB classes
  `matlab/mojolearn/+mojolearn/ParallelCausalLM.m` and its neighbours are deleted with their generated listing.
- **Bits.** Unchanged by design (the same plan, partition and join order); any estimator where moving the driver
  behind the member changes an order is reported as "bits change" and changed on every column.

### Wave 3: engines, files and verify commands (P5 to P12, T10, T14 decision, T15, T17)

- `linalg_fast` into `linalg`: the three `linalg` functions dispatch at compile time to the Apple `fast` kernel in
  a `fast` Apple build (`gemm/linalg_fast_fn_entry.mojo` stays the marked `fast` module); `has_bf16` moves;
  `src/core/schema/functions/linalg_fast.json` is deleted. An `identical` build is unchanged.
- Trainer checkpoints: one loader and one writer (P6, P7); the constructor rows and the two extra writer methods go;
  the reader tells the JSON form from the binary form by the file's first bytes, once per load.
- `NearestNeighbors` takes over `RadiusNeighbors` (P10) after the two bodies are compared; the model-file reader keeps
  reading `mojolearn-radius-1` files.
- Layers, optimizers and programs: one `forward`, `backward`, `step`, `run` (P11). The tensor-id and device-tensor
  paths stay as they are in the core; the adapters stop offering the second method name.
- Verify commands (only what Andrew approves in question 6): `verify_identity` folded into `verify_lanes`; the three
  profile commands become `profile=` of it, their report formats kept as an `expect=` comparison; the three model
  checks become one; Python's, Rust's, Lean's and Mojo's `verify` and `verify_lanes` become one function. Files:
  `src/core/schema/functions/verify_commands.json`, `model_verify.json`, `src/core/verify_commands_entry.mojo`,
  `verify_documents.mojo`, `verify_profiles.mojo` (which also holds second copies of seven helpers of
  `verify_documents.mojo`: `_bytes_text`, `_quoted`, `_text_list`, `_write_text`, `_read_text`, `_doc_text`,
  `_answer` at `verify_profiles.mojo:51-109` and `verify_documents.mojo:120-168`; they become one), the Python
  template's `__main__` writer, `src/mojo_api/verify_generated.mojo`.
- Command line (P12): one subcommand table, written by the Python template, used by `__main__.py` and by
  `mojolearn_diagnostics.py`.
- Decode sessions (T17): the four class rows lose their public constructor.

### Wave 4: one home per name (T14, section 1.4), only as Andrew decides in questions 1 and 2

- Schema sources: a `"modules"` entry for each of the 107 classes and a `"module"` for each of the 80 functions
  that have none, per the table of section 1.4.
- Python template: the top level lists the modules, the library's own functions and the exceptions, and no longer
  every estimator, if question 1 is answered that way.
- Every other language: module functions are already grouped by module (Rust `pub mod`, C++ namespaces, MATLAB
  packages, R's module lists, Go's name prefix); the moved names regenerate into their module. Estimator classes are
  flat in those languages and are not changed by this wave.
- Docs and README examples follow.

### Public interface changes Andrew must see before they are done

Every row of sections 1.1 and 1.2 removes or renames a public name. The ones that change how a user writes a call,
in the order they would land:
1. Wave 1: the nine top-level causal functions, top-level `matmul`, `lowbit.materialize`, `pharmacometrics.expm*`,
   one of each language-model class pair, `GPT2Tokenizer`, the mode and vendor twins, `fold_pair`,
   `ordered_sum_gradients`, `trainer_state_hash`, `value_at_risk`, `expected_shortfall`, `DampedETS`,
   `BpeTokenizer.from_ranks_file`, the second module of 26 classes and 13 functions, three `verify` switches.
2. Wave 2: all twelve `parallel_*` modules and six classes, replaced by `devices=` (and `device_map=`).
3. Wave 3: `linalg_fast`, the trainer's constructors and writers, `RadiusNeighbors`, `forward_tensor` /
   `backward_tensor` / `step_device` / `run_torch`, the verify commands of question 6, the command table.
4. Wave 4: where every estimator and general-purpose function is imported from.

## 4. Counts

Counted from `src/capi/mojolearn_api.json` at b51c010fa0 with `rg`. Every generated package carries one name per
schema row, so the schema's counts are each package's counts for estimators and functions; the last column is what
the package adds of its own.

| | Now | After waves 1 to 3 | Of which |
|---|---|---|---|
| Function rows (every package) | 559 | 489 | wave 1: 22 fewer (T1 9, T2 1, T3 1, T4 2, T5 1, T7 3, T8 2, T9 1, T11 2); wave 2: 39 fewer (P1 35, P2 3, P3 1); wave 3: 9 fewer (P5 3, T10 1, P8 3, P9 2). 495 if question 6 is answered "leave verify as it is" |
| Estimator rows (every package; 28 are named-constructor rows) | 443 | 423 | wave 1: 5 fewer (T5 2, T6 1, T18 1, T19 1); wave 2: 9 fewer (6 classes and their 3 constructor rows); wave 3: 6 fewer (P6 4, P7 1, P10 1) |
| Function modules | 48 | 39 | the 8 `parallel_*` function modules and `linalg_fast` |

Per package, names a user can write today and after (functions + estimator rows, then the package's own):

| Package | Now | After waves 1 to 3 | The package's own duplicates, now and after |
|---|---|---|---|
| C (`mojolearn_functions.h`, `mojolearn_estimators.h`) | 559 + 443 | 489 + 423 | none of its own |
| Python (`python_capi/`, PyPI `mojolearn`) | 559 + 443 | 489 + 423 | 13 second function paths (T12) to 0; 26 second class modules (T13) to 0; 2 alias bindings and 1 deprecated alias to 0; `verify` beside `verify_lanes` to 1; 3 no-op switches to 0; about 650 top-level names (15 of the runtime, 410 classes, 133 functions, 88 modules, 4 exception names) to about 150 if questions 1 and 2 are answered yes |
| C++ (`cpp/`) | 570 function definitions, 407 classes counted in the headers | 70 and 20 fewer | `verify` beside `verify_lanes` (T15) to 1 |
| Go (`go/mojolearn`) | 559 functions with their option helpers (3,728 exported `func` in `functions_generated.go`), 443 rows (170 exported `func`, 1,681 types in `estimators_generated.go`) | 70 functions and 20 rows fewer, with their helpers | `Verify` and `VerifyTest` beside `VerifyLanes` (T15) to 1 |
| Julia (`julia/Mojolearn.jl`) | 559 + 443 | 489 + 423 | none of its own beyond N11 |
| R (`r/mojolearn`) | 1,232 exports and 606 S3 methods in `NAMESPACE` | 70 functions and 20 constructors fewer | none of its own beyond N11 |
| Rust (`rust/mojolearn`, `rust/mojolearn-sys`) | 565 `pub fn` in 50 modules of `functions.rs` | 70 fewer, 9 modules fewer | `verify` and `verify_test` beside the generated `verify_lanes` (T15) to 1 |
| MATLAB (`matlab/mojolearn`) | 540 files at the package top, 462 in 44 sub-packages | 70 function files and 20 class files fewer, 9 sub-packages fewer | `verify.m` beside `verify_lanes.m` (T15) to 1 |
| Lean (`lean/`) | 559 + 443 | 489 + 423 | `Mojolearn.verify` forms (T15) to 1 |
| Mojo (`src/mojo_api/`) | 559 + 411 structs | 489 + about 391 | `verify_generated.mojo` beside the generated `verify_lanes` (T15) to 1 |
| Adapters (AnnData 23 functions, MuData, MAX 3 functions, Torch: a refusal module) | 23 + 3 | unchanged | none (N13, N14) |
| Command line | 2 programs; `python -m mojolearn` has `verify`, 13 other commands, `cross-vendor coordinator` and `--cite`, with 9 `verify` selectors and 3 no-op switches; `mojolearn` has 3 commands | 1 table, 2 spellings; 4 commands fewer (`identity`, `verify-graph`, `verify-distributed-program`, `verify-partitioned-program`) and 1 selector fewer (`--check`) if question 6 is yes; 0 no-op switches | P12, T16 |

By class: 21 true-duplicate groups (T1 to T21), 13 parameter groups (P1 to P13), 18 necessary groups (N1 to N18),
and one group of misplaced names (section 1.4).

## 5. Questions for Andrew

1. **Python: should an estimator be importable only from its module (`from mojolearn.cluster import KMeans`), and
   no longer also as `mojolearn.KMeans`?** Recommendation: yes. scikit-learn's users import from the module, and
   the top-level copy is a second name for each of about 300 classes. The cost: every README and docs example that
   writes `mojolearn.KMeans` changes.
2. **Should the 80 general-purpose top-level functions and the 107 module-less classes move to their reference's
   module (section 1.4)?** Recommendation: yes, in the same wave as question 1, so the top level holds only the
   library's own names and the modules.
3. **`matmul`: top level or `linalg`?** Recommendation: `linalg.matmul` only (with `linalg.matmul_bf16`,
   `matmul_int8`, `matmul_int15` beside it). NumPy has both `numpy.matmul` and `numpy.linalg.matmul`, so keeping
   both would also be defensible; one is enough.
4. **Which name stays for the language-model pair: `LanguageModelConfig` / `LanguageModelTrainer`, or
   `ByteLanguageModelConfig` / `SmallByteLanguageModelTrainer`?** Recommendation: the short names; "byte" and
   "small" describe a configuration, which is a parameter.
5. **`devices=` on the estimator instead of the `parallel_*` functions (section 2.1): go?** Recommendation: yes; it
   is the largest merge (39 functions, 6 classes, 12 modules) and the functions' own docs say each equals the
   estimator's method. `CausalLM` would take Hugging Face's `device_map`.
6. **Verify (public verify is yours to change, not an agent's):** may `verify_identity` be folded into
   `verify_lanes`; `verify_graph`, `verify_distributed_program`, `verify_partitioned_program` become
   `profile=` of it; `verify_model`, `verify_check_model` and `models.verify_catalog_entry` become one
   `verify_model`; and the adapters' `verify()` and `verify_lanes()` become one `verify()`? Recommendation: yes to
   all four. Every check that exists today still runs; five command names go.
7. **`DARTRegressor` / `DARTClassifier`:** keep as classes, or make DART a parameter? Recommendation: keep for now,
   with the reason written beside them (no class of ours takes LightGBM's parameter names for them to be a
   parameter of); revisit if a LightGBM-style class is added.
8. **`forward_tensor`, `backward_tensor`, `step_device`, `run_torch` (P11): one method that accepts either
   argument?** Recommendation: yes; PyTorch's users call `forward` and `step` whatever the tensor's home.
9. **One command table for `mojolearn` and `python -m mojolearn` (P12)?** Recommendation: yes.
10. **`mcrisk.value_at_risk` and `expected_shortfall` beside `var_es` (T11): delete the two?** Recommendation: yes;
    `var_es` returns both from one pass. If you would rather keep the two plain names, delete `var_es` instead: one
    of the two forms goes.

## 6. Decisions (2026-12-20, after Andrew's "please fix do everything before the release" and a review he passed on)

Andrew: "please do what you recommend and think best. i want to do everything before the next release. but do the
best thing. no shortcuts". These decisions are the orchestrator's; they replace the recommendation of the question
they name, and every agent task of waves 3 and 4 reads them.

- **Questions 1, 2, T14, T21 (one home per name): the module, as the reference has it.** An estimator or function that
  a reference library puts in a module is importable from that module and only from there
  (`from mojolearn.cluster import KMeans`, as `from sklearn.cluster import KMeans`): AGENTS.md "A user moving from the
  reference changes the import, not the call". A top-level copy of 300 classes is a second path and is what made the
  top level 650 names. The review asked to keep `ml.KMeans()`; with one home only, the top level cannot be it, since
  the reference's own import would then fail. A name whose reference has it at the top level stays there.
- **Question 10 / T11 (`mcrisk`): the three names stay.** `value_at_risk`, `expected_shortfall` and `var_es` return
  different answers, as `precision_score` beside `precision_recall_fscore_support`; they are one body. Not a duplicate.
- **T19 (`DampedETS`): merged only on proof** that `ETS(damped=True)` reproduces every parameter, default,
  configuration, method and fitted attribute; where it does not, `ETS` is extended first.
- **Question 6 / P9 (model checks): two operations, not one.** Checking a saved file's bytes against a recorded
  digest and running a saved model against recorded answers are different claims and keep different names, so that
  nobody takes a file check for a numerical one: `verification.model(...)` runs the model;
  the file check keeps a name that says "file" (`models.verify_catalog_entry` and the `--check` body are merged only
  if they are the same body).
- **P8 and T10, T15 (profiles and the verify entry points): `profile=` is a parameter of `verify`**:
  `verify()`, `verify(quick=True)`, `verify(profile="graph" | "distributed" | "partitioned")`; `verification.lanes`
  keeps the selection of single tests; `verify_identity` merges into it. `verify_coverage` moves to
  `verification.coverage`, beside `compare`, `report`, `cross_check`, `model`. Every command of the command line keeps
  its name, arguments and output. Nothing of verify becomes internal; the docs group the module's names as
  everyday, advanced (tamper test, challenge and commitment) and release tools (`install_reference`), the module
  stays one.
- **P4 (the six Parallel*/Distributed* classes): merged into `devices=`, keeping reusable state.** A predictor or
  index built once and queried many times stays built once: `devices` on the estimator binds the plan at
  construction or first use and the per-device state is reused across calls (AGENTS.md "No refactor adds cost on a
  hot path"); a merge that rebuilds per call is a defect.
- **P11 (`forward` / `forward_tensor` and the like): one name by the argument's type, resolved once per call**, with
  no added lookup inside a loop; the task's report has one row per method.
- **Named constructors.** `make_pipeline`, `make_union` and `make_column_transformer` have no verify lane of their own
  (their fitted body is the estimator's), but what each does itself, the automatic names and the argument
  conversion, has a direct check: `src/checks/native_tests/w28_compose.mojo` case 3 for the first two; the same case
  for `make_column_transformer` was missing and is added in this wave.
- **What a duplicate is not.** Two names that return different answers, or take a different input form, are not
  duplicates even on one body; a name the reference's users look for is kept where they look for it. The aim is a
  library that is easier to learn and harder to misuse; a smaller count follows from that and is not the aim.
