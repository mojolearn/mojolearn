# THE C LIBRARY, PASS 3: EVERYTHING THAT IS NOT YET IN IT (lane PASS3-SPEC, 2026-12-06)

> **AUDITED (lane AUDIT-SPEC3, 2026-12-06, at bcd7f1e03f; files, git and rg only, nothing run).**
> CHECKED: (1) the public surface derived independently (`__init__.py` `__all__` 173 + door names 275 = 448; every
> non-underscore module's and package's `__all__`, `_signal_api` as `signal`, `_metrics_impl` as `metrics`, the
> `_sklearn_modules.LAYOUT` re-exports) and compared name by name with every row of 1.4 / 1.6; EVERY row (not a
> sample) checked mechanically: the cited definition line holds the name, and the line's shape (class / def /
> assignment) agrees with the kind; every cited core entry of table 1.3 and 1.5 opened (all are typed `_v1` / `_v2`
> entries or `run_host` words, none imports Python), every cited door file exists. (2) Every AO and CONST row. (3)
> The E / Ed / R / N status of the 48 keys (device / host entries listed per family directory). (4) Section 7's name
> ownership against 1.7, file ownership per wave, the dependency graph, deciding tests, sizes. (5) The facts of 3.3,
> 4.3, 5.3, 6 (state handle layout, member ops, named record, user callables, archive formats, save / load counts).
> (6) ABI 8, value kinds 0-7, grammar C1-C44 of SCHEMA_READER_SPEC.md, P1-P27 lines.
> ERROR RATE: 978 public names exist, the table had 968: 10 names were missing (0.9 %: the `__all__` of
> `models.config`, `models.safetensors`, `models.tokenizer`, and the documented `importers.onnx.read`); of the 968
> rows, 4 were wrong (0.4 %): `make_scorer` kind (AO, it is a scorer specification of Mojolearn's own metrics:
> CU), `models.FAMILIES` and `models.UnsupportedModel` cited a different object of the same name, `chem.DESCRIPTOR_NAMES`
> the wrong file. Section 2's lane column named lanes (M1 ... M10) that section 7 does not have (every row remapped).
> CHANGED: the 10 rows added and the 4 fixed, every count after them (978; FN 459, CU 75, CONST 49, AO 9); section 2's
> lanes; section 7: owners of read_nmtran, ParallelCausalLM, the numeric profiles, NN2's functions, lr_schedule, the
> DiffusionMap kind's member file, R2's schema edits and the function route lines; fixed family numbers 44-61 for the
> wave-1 lanes; lanes split where one lane held several families' entries and schemas (F2, F3, F6, M-MIX, N-GEO, E3,
> P1) and a second wiring lane W2 for wave 2's own lanes: 78 lanes (the old "70" was 69 by its own lists); the grammar numbers C46-C51 (C45 is
> `available_when`); 4.3's file rule (several files per module); 5.3's list of callables; 6's load count (48); Q12, Q17.
> UNVERIFIED: per-name coverage of `xn_native_v1` (GRAPH) and of the sequence forecasters' glue; whether each META
> configuration falls back to the Python door (Q18); whether `linalg_fast.matmul_bf16 is linalg.matmul_bf16`; where O3's
> fitted shape is kept after an import (S1); `importers.onnx.reader_error` (public by name, in no `__all__`, not
> documented: not added); whether `set_numeric_profile` is adapter-side like `set_numeric_mode` (kept FN, see Q8).

The question (AGENTS.md:212-234, "The core is Mojo only" and "The order"): what does a Python user have today that a
C / R / Rust / Go / C++ / Julia user cannot reach, and exactly what must be built, in what order, so that nothing is
left. This file answers it in eight parts: 1 the inventory (every public name, counted), 2 the member estimators' C
gaps, 3 meta-estimators, 4 functions, 5 the non-member families and models, 6 save / load, 7 the passes (lanes),
8 open questions. Nothing here was run: it was established by reading files with git and rg at
lane/fam1-integ 77389f4a07 (this branch's base). Where a fact could not be established by reading, the row says so.

Sources read: AGENTS.md (whole), docs/plans/SCHEMA_READER_SPEC.md (the grammar and contract that exist),
docs/plans/PYTHON_OUT_OF_CORE.md (the typed entry convention), capi/mojolearn_core.h, capi/mojolearn_api.json,
core/schema/*.json, ~/mojolearn-evidence/briefs-20261205/audit-wire-RESULT.md section 5 (as updated by AUDIT-CFIX),
capi-family-brief-v2.md ("Family inventory", "The function families"), the fam / afam / cfix / audit RESULT files of
that directory, ~/mojolearn-evidence/briefs-20261204/pyout-w5-inventory.tsv (the 413-row door inventory of
2026-12-04), the 0.9.1 table of public names with their reference library and oracle fixture or invariant (deleted
2026-12-16; in git at 7a341c3efd:tools/oracle/endpoint_map.tsv), bindings/mojolearn/__init__.py and every public module's `__all__`.

---------------------------------------------------------------------------------------------------------------------

## 1. THE INVENTORY

### 1.1 How the list was built (so it can be re-checked)

| step | what | evidence |
|---|---|---|
| a | The pinned public-name snapshot of 0.9.1: 894 names (top-level `__all__` plus each public submodule's `__all__`, a name already top-level listed once) | the snapshot taken at commit 6c76eba0a1 (deleted 2026-12-16 with the table built from it; in git at 7a341c3efd:tools/oracle/public_api_0.9.1.json) |
| b | No public name was added or removed since: `git diff -M 6c76eba0a1 77389f4a07 -- python/mojolearn bindings/mojolearn` changes no `__all__` (the package moved python/ -> bindings/ in d644b934fd; rg over the diff for `__all__` lines finds none) | the diff, 17,801 lines, scanned with rg |
| c | Top-level: the static list bindings/mojolearn/__init__.py:431-579 (173 names) plus the door names it appends at :581-582 (`_LAZY_NAMES` values starting `._expansion_`, 275 names) = 448. The snapshot has 447 of them: it dropped `__version__` | rg extraction of both lists, `comm` against the snapshot |
| d | The snapshot's de-duplication by NAME lost four submodule names that are DIFFERENT objects from the top-level name they share: `fft.fft` (the function; top-level `fft` is the module, bindings/mojolearn/fft.py:43), `linalg.numeric_mode` (from `_linalg_impl`, bindings/mojolearn/linalg.py:35-51, not the backend's), `resample.resample` (the function, bindings/mojolearn/resample.py:514), `parallel_model_selection.cross_val_score` (the multi-GPU one, bindings/mojolearn/parallel_model_selection.py:5) | each module's `__all__` against the snapshot counts (32 modules compared) |
| e | `mojolearn.metrics` has no `__all__` of its own: it IS `mojolearn._metrics_impl` (bindings/mojolearn/metrics.py:10-13), whose `__all__` (bindings/mojolearn/_metrics_impl.py:63-134) holds 69 names the snapshot never listed | the file |
| f | Not counted (no `__all__` makes them public): modules without `__all__` (decomposition, density, extratrees, linear_model, neighbors, randomforest: each defines only top-level classes already counted); the scikit-learn layout modules (cluster (cluster.py:514, :522), calibration, covariance, cross_decomposition, discriminant_analysis, feature_selection, gaussian_process, impute, isotonic, kernel_approximation, kernel_ridge, multiclass, multioutput, naive_bayes, random_projection, semi_supervised, tree: each `__all__` re-exports top-level names only, e.g. multiclass.py:7; `_sklearn_modules.LAYOUT` (_sklearn_modules.py:20-44) holds top-level names only); `parallel_training.ordered_sum_gradients` (bindings/mojolearn/parallel_training.py:209: reachable, in no `__all__`: open question Q16); the opt-in framework adapters `mojolearn.adapters.*` (AGENTS.md:264-273: they compute nothing); packaging helpers gpu_plugins.py, host_surface.py | the files |
| g | (audit) The snapshot read only first-level modules. The public modules of the `models` package have their own `__all__`: models/config.py:43, models/safetensors.py:17, models/tokenizer.py:17, models/causal_lm.py:19, models/parallel_causal_lm.py:35. 13 of their names are the objects `models/__init__.py:47-49` already lists; 9 are not: `models.config.FIXED_TODAY` / `INTERFACE_DEFAULTS` / `POSITION_CEILING`, `models.safetensors.DTYPES` / `INDEX_NAME` / `SINGLE_NAME` / `TensorInfo`, `models.tokenizer.pattern_name` / `pretokenize`. And `importers.onnx.read` (bindings/mojolearn/importers/onnx.py:30) is in no `__all__` but is named as the public reader by docs-site/user_guide/autograd.md:513. 10 rows added (LM and NN sections) | the files |

TOTAL: 894 + 1 (`__version__`) + 4 (step d) + 69 (step e) + 10 (step g) = **978 public names**: 448 top-level, 530 in
submodules. A top-level name and the same object re-exported by a submodule (`training.SGD`, `linalg.Cholesky`,
`mamba.Mamba1Block`, ...) is ONE row, at the top level (the snapshot's rule). A MOD row is a module named in the
top-level `__all__` (53); modules reached only by import (ensemble, cross_vendor, linalg_fast, exceptions, geostat,
models.config, importers.onnx, ...) have no MOD row, their names do.

### 1.2 Kinds (each name has exactly one)

| kind | meaning | count |
|---|---|---|
| MS | member estimator SERVED by the C library: `mojolearn_estimator_new_named` makes it (capi/mojolearn_core.h:548), every method and attribute not listed in section 2 works | 143 |
| MP | member estimator `c_pending`: in the schema and the manifest, refused by name before any argument (capi/mojolearn_core.h:116-118; capi/mojolearn_api.json "c_pending") | 15 |
| META | an estimator that takes estimators (section 3) | 28 |
| FN | a function (section 4) | 459 |
| NM | a non-member estimator, model, layer, index, stream or session: a class with state (section 5) | 147 |
| CU | a class utility: a result object, a specification value (kernel, model family, sampler, splitter, scorer), a state record | 75 |
| CONST | a constant or a table of names (`ensemble.LOSSES`, `astro.GM_EARTH`, `__version__`) | 49 |
| AO | adapter-only: a Python idiom with no meaning in another language (the reason is on its row) | 9 |
| MOD | a module (a namespace: each language's adapter lays out its own) | 53 |
| | | **978** |

Top-level 448 = MS 143 + MP 15 + META 22 + MOD 53 + FN 89 + NM 102 + CU 19 + CONST 1 + AO 4.
Submodules 530 = FN 370 + NM 45 + CU 56 + CONST 48 + META 6 + AO 5.
In C today: the 143 MS names only (and the two C-only aliases HostStandardScaler / HostMinMaxScaler,
core/schema/scaler.json:449, :457, which have no public Python name), plus `mojolearn_core_column`
(capi/mojolearn_core.h:378) for part of `numeric_mode` / `vendor` and `mojolearn_member_digest` (:412) for part of
`digest`. **835 of the 978 names have no C form.**

Python-free core entries: every member family has its member entry (table 1.3); of the 48 non-member keys of table
1.5, 29 have a Python-free typed entry (`NativeDescriptorCall`, docs/plans/PYTHON_OUT_OF_CORE.md:36-67) on the host
and the device column, 8 a typed device entry and a Python-free word RUN on the host, 7 only Python-free RUN bodies
the Python door sequences, and 4 compute nothing. None of them is compiled into or exported by the C library
today: capi/mojolearn_core_capi.mojo exports only the member and schema functions of capi/mojolearn_core.h:362-587.
The entries' SharedSlot names carry both modes (e.g. causal/native_entry.mojo:40 "...IdenticalV1" / "...FastV1"),
so each column library can compile its own (the rule of capi/mojolearn_core.h:65-79).

### 1.3 The member families (each one Python-free member entry; the C path is its schema)

| family (number) | schema | member entry (Python-free, file:line) | Python door | public names |
|---|---|---|---|---|
| CD (4) | core/schema/cd.json | core/cd_member.mojo:518 `cd_member_v2` | bindings/member_cd_boundary_door.mojo | 2 |
| CHOLESKY (38) | cholesky.json | cholesky/cholesky_member.mojo:371 | member_cholesky_boundary_door.mojo | 1 |
| CNN (21) | cnn.json | x_cnn/cnn_member.mojo:674 | member_cnn_boundary_door.mojo | 1 |
| DART (17) | dart.json | gbdt/dart_member.mojo:1218 | member_dart_boundary_door.mojo | 2 |
| DECOMPOSITION (31) | decomposition.json | core/decomposition_member.mojo:1312 | member_decomposition_boundary_door.mojo | 2 |
| DENSITY (27) | density.json | dbscan/density_member.mojo:984 | member_density_boundary_door.mojo | 2 |
| DISCRIMINANT (10) | discriminant.json | core/discriminant_member.mojo:937 | member_discriminant_boundary_door.mojo | 2 |
| EXTRA_TREES (15) | extra_trees.json | extratrees/extra_trees_member.mojo:23 | member_extra_trees_boundary_door.mojo | 2 |
| FORECAST (37) | forecast.json | tsa/forecast_member.mojo:825 | member_forecast_boundary_door.mojo | 1 |
| FORECAST_SEQ (43) | forecast_seq.json | sequence/forecast_seq_member.mojo:747 | member_forecast_seq_boundary_door.mojo | 7 |
| FOREST (14) | forest.json | ensemble/forest_member.mojo:23 | member_forest_boundary_door.mojo | 2 |
| GBDT (16) | gbdt.json | gbdt/gbdt_member.mojo:2987 | member_gbdt_boundary_door.mojo | 5 (all MP) |
| GP (23) | gp.json | gaussian_process/gp_member.mojo:1746 | member_gp_boundary_door.mojo | 2 |
| HDBSCAN (28) | hdbscan.json | hdbscan/hdbscan_member.mojo:525 | member_hdbscan_boundary_door.mojo | 1 (MP) |
| HIERARCHY (29) | hierarchy.json | hierarchy/hierarchy_member.mojo:849 | member_hierarchy_boundary_door.mojo | 1 |
| ISOLATION_FOREST (18) | isolation_forest.json | isolation_forest/isolation_forest_member.mojo:1036 | member_isolation_forest_boundary_door.mojo | 1 |
| KERNEL_APPROX (8) | kernel_approx.json | kernel_methods/kernel_approx_member.mojo:692 | member_kernel_approx_boundary_door.mojo | 2 |
| KERNEL_RIDGE (7) | kernel_ridge.json | kernel_methods/kernel_ridge_member.mojo:774 | member_kernel_ridge_boundary_door.mojo | 1 |
| KERNEL_SVM (6) | kernel_svm.json | svm/kernel_svm_member.mojo:1877 | member_kernel_svm_boundary_door.mojo | 2 |
| KMEANS (24) | kmeans.json | core/kmeans_member.mojo:807 | member_kmeans_boundary_door.mojo | 1 |
| LINEAR (0) | linear.json | glm/linear_member.mojo:745 | member_linear_boundary_door.mojo | 2 |
| LINEAR_SVM (5) | linear_svm.json | core/linear_svm_member.mojo:733 | member_linear_svm_boundary_door.mojo | 2 |
| LOGISTIC (1) | logistic.json | glm/logistic_member.mojo:760; QNRegressor core/qn_regressor_member.mojo:393 | member_logistic_boundary_door.mojo, member_qn_regressor_boundary_door.mojo | 2 |
| MANIFOLD (33) | manifold.json | core/manifold_member.mojo:1106 | member_manifold_boundary_door.mojo | 1 |
| MIXTURE (26) | mixture.json | mixture/mixture_member.mojo:588 | member_mixture_boundary_door.mojo | 1 |
| MLP (19) | mlp.json | training/mlp_member.mojo:980 | member_mlp_boundary_door.mojo | 2 |
| NAIVE_BAYES (9) | naive_bayes.json | core/naive_bayes_member.mojo:2014 | member_naive_bayes_boundary_door.mojo | 5 |
| NEIGHBORS (11) | neighbors.json | core/neighbors_member.mojo:2186 | member_neighbors_boundary_door.mojo | 7 (4 MP) |
| PLS (22) | pls.json | x_decomp/pls_member.mojo:742 | member_pls_boundary_door.mojo | 3 |
| PREP (35) | prep.json | core/prep_member.mojo:6296 | member_prep_boundary_door.mojo | 21 (3 MP) |
| SCALER (34) | scaler.json | core/scaler_member.mojo:846 | member_scaler_boundary_door.mojo | 2 |
| SELECT (36) | select.json | core/select_member.mojo:1152 | member_select_boundary_door.mojo | 2 |
| SEQUENCE (20) | sequence.json | sequence/sequence_member.mojo:1200 | member_sequence_boundary_door.mojo, member_rnn_boundary_door.mojo | 6 |
| SGD (3) | sgd.json | core/sgd_member.mojo:961 | member_sgd_boundary_door.mojo | 6 |
| SPECTRAL (30) | spectral.json | spectral/spectral_member.mojo:1622 | member_spectral_boundary_door.mojo | 2 |
| TREE (13) | tree.json | xtrees/tree_member.mojo:24 | member_tree_boundary_door.mojo | 2 |
| TSNE (42) | tsne.json | x_ann/tsne_member.mojo:419 | member_tsne_boundary_door.mojo | 1 |
| XCLUSTER (25) | xcluster.json | x_cluster/xcluster_member.mojo:1856 | member_xcluster_boundary_door.mojo | 6 |
| XDECOMP (32) | xdecomp.json | core/xdecomp_member.mojo:4244 | member_xdecomp_boundary_door.mojo | 19 |
| XLINEAR (2) | xlinear.json | core/xlinear_member.mojo:2401 | member_xlinear_boundary_door.mojo | 15 |
| XNEIGHBORS (12) | xneighbors.json | core/xneighbors_member.mojo:4194 | member_xneighbors_boundary_door.mojo | 11 (2 MP) |
| ENSEMBLE (39) | none (section 3) | core/ensemble_member.mojo:6877 | member_ensemble_boundary_door.mojo | 0 member names (16 META) |
| SEARCH (40), PIPELINE (41) | none | none: placeholders (bindings/member_search_boundary_door.mojo:16-32, member_pipeline_boundary_door.mojo:16-32) | - | 0 |

Every member family above except ENSEMBLE, SEARCH and PIPELINE is routed by every C library on its column, GBDT on
the CPU column only (capi/mojolearn_core.h:258-261; core/member_route_resolve.mojo:126). The Python door paths are
under bindings/; the schema paths under core/schema/.

### 1.4 The member estimator rows (158: 143 MS, 15 MP)

Python definition paths are under bindings/mojolearn/; schema paths under core/schema/. "C" says how C reaches it.

| public name | kind | Python definition | schema (C entry) |
|---|---|---|---|
| ElasticNet | MS | _solver_impl.py:126 | cd.json:8 |
| Lasso | MS | _solver_impl.py:406 | cd.json:111 |
| Cholesky | MS | _cholesky_impl.py:87 | cholesky.json:8 |
| CNNClassifier | MS | _cnn_classifier.py:31 | cnn.json:8 |
| DARTRegressor | MS | _trees_dart.py:61 | dart.json:8 |
| DARTClassifier | MS | _trees_dart.py:185 | dart.json:55 |
| PCA | MS | decomposition.py:58 | decomposition.json:8 |
| TruncatedSVD | MS | decomposition.py:378 | decomposition.json:127 |
| KernelDensity | MS | density.py:355 | density.json:8 |
| DBSCAN | MS | density.py:62 | density.json:180 |
| LinearDiscriminantAnalysis | MS | _prep_classify.py:437 | discriminant.json:8 |
| QuadraticDiscriminantAnalysis | MS | _prep_classify.py:602 | discriminant.json:379 |
| ExtraTreesClassifier | MS | extratrees.py:197 | extra_trees.json:8 |
| ExtraTreesRegressor | MS | extratrees.py:366 | extra_trees.json:573 |
| ARIMA | MS | _arima_impl.py:341 | forecast.json:8 |
| AutoTheta | MS | _x_sequence_theta.py:24 | forecast_seq.json:8 |
| Theta | MS | _x_sequence_theta.py:190 | forecast_seq.json:38 |
| OptimizedTheta | MS | _x_sequence_theta.py:249 | forecast_seq.json:69 |
| DynamicTheta | MS | _x_sequence_theta.py:309 | forecast_seq.json:100 |
| DynamicOptimizedTheta | MS | _x_sequence_theta.py:369 | forecast_seq.json:131 |
| ETS | MS | _x_sequence_ets.py:26 | forecast_seq.json:162 |
| DampedETS | MS | _x_sequence_ets.py:204 | forecast_seq.json:193 |
| RandomForestClassifier | MS | randomforest.py:289 | forest.json:8 |
| RandomForestRegressor | MS | randomforest.py:482 | forest.json:699 |
| GradientBoosting | MP | ensemble.py:542 | gbdt.json:8 (c_pending :14) |
| GradientBoostingClassifier | MP | _gbdt_adapters.py:155 | gbdt.json:90 (:97) |
| GradientBoostingRegressor | MP | _gbdt_adapters.py:291 | gbdt.json:165 (:172) |
| OrderedRMSE | MP | ensemble.py:1475 | gbdt.json:236 (:242) |
| ExperimentalTwoLevelFeatureFreq | MP | ensemble.py:1416 | gbdt.json:264 (:270) |
| GaussianProcessRegressor | MS | _gp_impl.py:546 | gp.json:8 |
| GaussianProcessClassifier | MS | _gpc_impl.py:150 | gp.json:126 |
| HDBSCAN | MP | hdbscan.py:90 | hdbscan.json:8 (c_pending :9) |
| AgglomerativeClustering | MS | _hierarchy_impl.py:116 | hierarchy.json:8 |
| IsolationForest | MS | _iforest_impl.py:93 | isolation_forest.json:8 |
| Nystroem | MS | kernel_methods.py:328 | kernel_approx.json:8 |
| RBFSampler | MS | kernel_methods.py:512 | kernel_approx.json:93 |
| KernelRidge | MS | kernel_methods.py:126 | kernel_ridge.json:8 |
| SVC | MS | _svm_impl.py:346 | kernel_svm.json:8 |
| SVR | MS | _svm_impl.py:929 | kernel_svm.json:215 |
| KMeans | MS | cluster.py:108 | kmeans.json:8 |
| LinearRegression | MS | linear_model.py:243 | linear.json:8 |
| Ridge | MS | linear_model.py:430 | linear.json:122 |
| LinearSVC | MS | svm.py:83 | linear_svm.json:8 |
| LinearSVR | MS | svm.py:270 | linear_svm.json:127 |
| LogisticRegression | MS | linear_model.py:669 | logistic.json:8 |
| QNRegressor | MS | linear_model.py:1018 | logistic.json:112 |
| UMAP | MS | _umap_impl.py:52 | manifold.json:8 |
| GaussianMixture | MS | mixture.py:54 | mixture.json:8 |
| MLPRegressor | MS | _x_sequence_mlp.py:78 | mlp.json:8 |
| MLPClassifier | MS | _x_sequence_mlp.py:225 | mlp.json:446 |
| GaussianNB | MS | _prep_classify.py:167 | naive_bayes.json:8 |
| MultinomialNB | MS | _prep_classify.py:290 | naive_bayes.json:71 |
| BernoulliNB | MS | _prep_classify.py:359 | naive_bayes.json:139 |
| ComplementNB | MS | _prep_classify.py:688 | naive_bayes.json:218 |
| CategoricalNB | MS | _prep_classify.py:762 | naive_bayes.json:292 |
| NearestNeighbors | MS | neighbors.py:99 | neighbors.json:8 |
| KNeighborsClassifier | MS | neighbors.py:508 | neighbors.json:166 |
| KNeighborsRegressor | MS | neighbors.py:751 | neighbors.json:323 |
| RadiusNeighbors | MP | neighbors.py:963 | neighbors.json:478 (c_pending :479) |
| RadiusNeighborsClassifier | MP | neighbors.py:1303 | neighbors.json:601 (:602) |
| RadiusNeighborsRegressor | MP | neighbors.py:1477 | neighbors.json:777 (:778) |
| IVFIndex | MP | _ivf_impl.py:91 | neighbors.json:941 (:942) |
| PLSRegression | MS | _decomp_pls.py:187 | pls.json:8 |
| PLSCanonical | MS | _decomp_pls.py:257 | pls.json:86 |
| CCA | MS | _decomp_pls.py:319 | pls.json:170 |
| RobustScaler | MS | _prep_robust.py:19 | prep.json:8 |
| MaxAbsScaler | MS | _prep_maxabs.py:14 | prep.json:81 |
| Binarizer | MS | _prep_stateless.py:420 | prep.json:125 |
| Normalizer | MS | _prep_stateless.py:244 | prep.json:165 |
| PolynomialFeatures | MS | _prep_stateless.py:331 | prep.json:206 |
| QuantileTransformer | MS | _prep_stateless.py:42 | prep.json:268 |
| PowerTransformer | MS | _prep_stateless.py:151 | prep.json:342 |
| SimpleImputer | MS | _prep_encode.py:425 | prep.json:393 |
| KBinsDiscretizer | MS | _prep_encode.py:531 | prep.json:465 |
| SplineTransformer | MS | _prep_encode.py:646 | prep.json:554 |
| OrdinalEncoder | MS | _prep_encode.py:54 | prep.json:647 |
| OneHotEncoder | MS | _prep_encode.py:168 | prep.json:747 |
| TargetEncoder | MP | _prep_encode.py:297 | prep.json:838 (c_pending :847) |
| Log1pTransformer | MS | _prep_stateless.py:716 | prep.json:917 |
| ArcsinhTransformer | MS | _prep_stateless.py:753 | prep.json:954 |
| TotalCountNormalizer | MS | _prep_stateless.py:660 | prep.json:992 |
| ClippedStandardScaler | MS | _prep_stateless.py:810 | prep.json:1055 |
| RegressOut | MS | _prep_stateless.py:941 | prep.json:1102 |
| HighlyVariableGenes | MS | _prep_stateless.py:863 | prep.json:1135 |
| LabelEncoder | MP | _prep_encode.py:780 | prep.json:1232 (:1241) |
| LabelBinarizer | MP | _prep_encode.py:853 | prep.json:1262 (:1271) |
| StandardScaler | MS | preprocessing.py:337 | scaler.json:8 |
| MinMaxScaler | MS | preprocessing.py:60 | scaler.json:231 |
| VarianceThreshold | MS | _prep_stateless.py:542 | select.json:8 |
| SelectKBest | MS | _prep_encode.py:1484 | select.json:43 |
| LSTMRegressor | MS | _x_sequence_rnn.py:479 | sequence.json:8 |
| LSTMClassifier | MS | _x_sequence_rnn.py:617 | sequence.json:71 |
| GRURegressor | MS | _x_sequence_rnn.py:759 | sequence.json:136 |
| GRUClassifier | MS | _x_sequence_rnn.py:897 | sequence.json:199 |
| RNNRegressor | MS | _x_sequence_rnn.py:1038 | sequence.json:264 |
| RNNClassifier | MS | _x_sequence_rnn.py:1176 | sequence.json:327 |
| SGDClassifier | MS | _linear_sgd.py:19 | sgd.json:8 |
| SGDRegressor | MS | _linear_sgd.py:194 | sgd.json:60 |
| Perceptron | MS | _linear_sgd.py:333 | sgd.json:107 |
| PassiveAggressiveClassifier | MS | _linear_sgd.py:463 | sgd.json:154 |
| PassiveAggressiveRegressor | MS | _linear_sgd.py:584 | sgd.json:200 |
| SGDOneClassSVM | MS | _linear_sgd.py:704 | sgd.json:243 |
| SpectralClustering | MS | _spectral_impl.py:159 | spectral.json:8 |
| SpectralEmbedding | MS | _spectral_impl.py:548 | spectral.json:243 |
| DecisionTreeClassifier | MS | _trees_decision_tree.py:51 | tree.json:8 |
| DecisionTreeRegressor | MS | _trees_decision_tree.py:204 | tree.json:488 |
| TSNE | MS | _manifold_tsne.py:26 | tsne.json:8 |
| MiniBatchKMeans | MS | _cluster_minibatch_kmeans.py:23 | xcluster.json:8 |
| BisectingKMeans | MS | _cluster_bisecting_kmeans.py:13 | xcluster.json:195 |
| MeanShift | MS | _cluster_mean_shift.py:14 | xcluster.json:361 |
| OPTICS | MS | _cluster_optics.py:15 | xcluster.json:471 |
| AffinityPropagation | MS | _cluster_affinity.py:15 | xcluster.json:659 |
| BayesianGaussianMixture | MS | _cluster_bayesian_mixture.py:17 | xcluster.json:798 |
| IncrementalPCA | MS | _decomp_ipca.py:23 | xdecomp.json:8 |
| NMF | MS | _decomp_owner.py:266 | xdecomp.json:60 |
| GaussianRandomProjection | MS | _decomp_owner.py:132 | xdecomp.json:153 |
| SparseRandomProjection | MS | _decomp_owner.py:191 | xdecomp.json:204 |
| FastICA | MS | _decomp_owner.py:448 | xdecomp.json:263 |
| FactorAnalysis | MS | _decomp_owner.py:607 | xdecomp.json:343 |
| DictionaryLearning | MS | _decomp_dl.py:120 | xdecomp.json:407 |
| MiniBatchDictionaryLearning | MS | _decomp_dl.py:253 | xdecomp.json:507 |
| SparseCoder | MS | _decomp_dl.py:609 | xdecomp.json:611 |
| SparsePCA | MS | _decomp_dl.py:460 | xdecomp.json:678 |
| MiniBatchSparsePCA | MS | _decomp_dl.py:537 | xdecomp.json:748 |
| MinCovDet | MS | _decomp_mcd.py:21 | xdecomp.json:820 |
| EllipticEnvelope | MS | _decomp_mcd.py:158 | xdecomp.json:866 |
| LatentDirichletAllocation | MS | _decomp_owner.py:785 | xdecomp.json:924 |
| Isomap | MS | _decomp_manifold.py:36 | xdecomp.json:1014 |
| LocallyLinearEmbedding | MS | _decomp_manifold.py:472 | xdecomp.json:1098 |
| MDS | MS | _decomp_manifold.py:318 | xdecomp.json:1172 |
| ClassicalMDS | MS | _decomp_manifold.py:211 | xdecomp.json:1247 |
| AlternatingLeastSquares | MS | _decomp_als.py:22 | xdecomp.json:1292 |
| PoissonRegressor | MS | _linear_glm.py:59 | xlinear.json:8 |
| GammaRegressor | MS | _linear_glm.py:123 | xlinear.json:37 |
| TweedieRegressor | MS | _linear_glm.py:188 | xlinear.json:67 |
| HuberRegressor | MS | _linear_huber.py:16 | xlinear.json:99 |
| BayesianRidge | MS | _linear_bayes.py:16 | xlinear.json:129 |
| ARDRegression | MS | _linear_bayes.py:147 | xlinear.json:166 |
| Lars | MS | _linear_lars.py:16 | xlinear.json:203 |
| LassoLars | MS | _linear_lars.py:104 | xlinear.json:236 |
| QuantileRegressor | MS | _linear_quantile.py:15 | xlinear.json:271 |
| RidgeClassifier | MS | _linear_ridge.py:17 | xlinear.json:300 |
| RidgeCV | MS | _linear_ridge.py:114 | xlinear.json:333 |
| LassoCV | MS | _linear_cv.py:18 | xlinear.json:364 |
| ElasticNetCV | MS | _linear_cv.py:138 | xlinear.json:404 |
| LogisticRegressionCV | MS | _linear_logistic_cv.py:17 | xlinear.json:446 |
| IsotonicRegression | MS | _linear_isotonic.py:17 | xlinear.json:491 |
| NearestCentroid | MS | _neighbors_nearest_centroid.py:20 | xneighbors.json:8 |
| LocalOutlierFactor | MS | _neighbors_local_outlier.py:18 | xneighbors.json:81 |
| OneClassSVM | MS | _svm_one_class.py:27 | xneighbors.json:191 |
| KernelPCA | MS | _decomp_kernel_pca.py:26 | xneighbors.json:320 |
| PolynomialCountSketch | MS | _neighbors_count_sketch.py:12 | xneighbors.json:458 |
| AdditiveChi2Sampler | MS | _neighbors_chi2_samplers.py:17 | xneighbors.json:485 |
| SkewedChi2Sampler | MS | _neighbors_chi2_samplers.py:145 | xneighbors.json:528 |
| LabelPropagation | MP | _neighbors_label_propagation.py:96 | xneighbors.json:573 (c_pending :574) |
| LabelSpreading | MP | _neighbors_label_propagation.py:183 | xneighbors.json:638 (:639) |
| KNNImputer | MS | _neighbors_knn_imputer.py:20 | xneighbors.json:716 |
| SVGP | MS | _neighbors_svgp.py:19 | xneighbors.json:792 |

### 1.5 The non-member families (820 names)

Status of the core entry: **E** a Python-free typed entry (`NativeDescriptorCall`) on the host column and the device
column; **Ed** a typed entry on the device column only, the host column a Python-free word RUN (`run_host(address,
count)`) the host image calls; **R** Python-free RUN bodies in core but no single entry: the Python door sequences
them (a typed entry must be written); **N** no computation (a value, a constant, a namespace, or adapter state).
None of these entries is in the C library today. Door paths are under bindings/.

| key | rows | core computation | Python-free entry today (file:line) | status | Python door |
|---|---|---|---|---|---|
| META-E | 16 | core/ensemble_member.mojo (kinds :314-343), core/msel_search_run.mojo, core/meta_iterimp_run.mojo, core/prep_select_run.mojo | core/ensemble_member.mojo:6877 `ensemble_member_v2`, but its nested plans are minted only by the Python door (`meta_plan_mint` :662, called from member_ensemble_boundary_door.mojo:615 `ensemble_member_admit`) | R | member_ensemble_boundary_door.mojo, trees_public_meta_door.mojo, member_rfe_boundary_door.mojo, prep_iterimp_native_door.mojo, msel_search_door.mojo |
| MET | 69 | core/metrics_*_run.mojo, core/mcls_classify_run.mojo, x_metrics/, metrics/ | core/metrics_reg_entry.mojo:90, metrics_cls_entry.mojo:163, metrics_cluster_entry.mojo:78, metrics_curve_entry.mojo:101, metrics_rank_entry.mojo:85, metrics/host/cluster_entry_host.mojo:189 (device metrics/cluster_entry_device.mojo:248); `log_loss` none (RUN core/mcls_classify_run.mojo) | E (log_loss R) | metrics_reg_door.mojo, metrics_exp_{cls,cluster,rank,curve}_door.mojo, mcls_classify_door.mojo, mcls_cluster_door.mojo |
| MSEL | 30 | core/msel_split_run.mojo, msel_split_spec_run.mojo, msel_split_plan_run.mojo, msel_parameter_grid_run.mojo, msel_scorer_run.mojo, msel_search_run.mojo; bindings/msel_cv_run.mojo (a RUN under bindings/) | helpers only: core/msel_helpers_host.mojo:294 (device core/msel_helpers_device.mojo:498) | R | model_selection_native_door.mojo, msel_split_door.mojo, msel_cv_door.mojo, msel_parameter_grid_door.mojo, msel_scorer_native_door.mojo |
| STATS | 10 | x_prep/stats_tests.mojo, x_prep/stats_tests_run.mojo, core/padjust64.mojo, x_prep/host/padjust_host.mojo | none | R | stats_tests_native_door.mojo |
| SURV | 10 | survival/ | device survival/native_entry.mojo:15; host survival/run.mojo:1049 `run_host` | Ed | survival_native_door.mojo, survival_cox_door.mojo, survival_metrics_door.mojo |
| SURVX | 8 | survx/ | device survx/native_entry.mojo:15; host survx/reads.mojo:226; RSF host survx/rsf_host_native.mojo:40, device survx/rsf_native.mojo:42 | Ed | survx_{aft,aj,cr,rsf,run}_door.mojo |
| CAUSAL | 17 | causal/ | device causal/native_entry.mojo:15 only; the host column's bodies are called from the doors (no host entry found) | Ed (host R) | causal_{ipw,dr,match,uplift}_door.mojo |
| CONF | 14 | conformal/ | device conformal/native_entry.mojo:15; host conformal/run.mojo:158 | Ed | conformal_{array,column,estimator}_door.mojo |
| BAYES | 13 | bayes/ | device bayes/native_entry.mojo:39; host bayes/run.mojo:235 | Ed | bayes_{mcmc,diag,usermodel}_door.mojo |
| SEQMC | 9 | seqmc/ | device seqmc/native_entry.mojo:16; host seqmc/run.mojo:11 | Ed | seqmc_{hmm,pf}_door.mojo |
| SS | 5 | statespace/ | host statespace/host_native_entry.mojo:19; device statespace/native_entry.mojo:19 | E | statespace_door.mojo |
| MIXED | 14 | mixedmodels/ | host mixedmodels/host/native.mojo:88; device mixedmodels/native.mojo:85 | E | mixedmodels_{gee,lmm,results,route}_door.mojo |
| GEO | 7 | geostat/ | device geostat/native_entry.mojo:15; host geostat/run.mojo:1006 | Ed | geostat_door.mojo |
| CHEM | 7 | chem/ | device chem/native_entry.mojo:15; host chem/run.mojo:95 | Ed | chem_door.mojo |
| MCRISK | 25 | mcrisk/ | host mcrisk/host.mojo:20; device mcrisk/device.mojo:19 | E | mcrisk_native_door.mojo |
| PORT | 5 | portfolio/ | host portfolio/host/native.mojo:31; device portfolio/native.mojo:31 | E | portfolio_door.mojo |
| OPT | 7 | optimize/ | host optimize/host/native.mojo:36; device optimize/native.mojo:36 | E | optimize_door.mojo, optimize_usermodel_door.mojo |
| PDE | 7 | pde/ | host pde/host/native_entry.mojo:18; device pde/native_entry.mojo:18 | E | pde_door.mojo |
| PHD | 4 | pharmadev/ | host pharmadev/pharmadev_host.mojo:14; device pharmadev/pharmadev_device.mojo:14 | E | pharmadev_native_door.mojo |
| PMX | 7 | pkpd/, pmx/, nlme/ | pkpd/pkpd_host.mojo:14 (simulate, expm, expm_multiply; device pkpd/pkpd_device.mojo:14), pmx/native_host.mojo:32 (vpc, npde; device pmx/native_device.mojo:32); NonlinearMixedEffects: unit entries nlme/unit_base_host.mojo:66, nlme/unit_kx_host.mojo:57 and the typed fit in nlme/fit.mojo, nlme/driver.mojo, sequenced by the door; read_nmtran: not established | E (NLME, read_nmtran R) | pkpd_native_door.mojo, pmx_family_door.mojo, nlme_native_door.mojo, nlme_nmtran_door.mojo |
| ASTRO | 32 | astro/ | host astro/host/native.mojo:28; device astro/native.mojo:26 | E | astro_door.mojo |
| IMG | 7 | image/ | host image/host/image_native.mojo:45; device image/image_native.mojo:47 | E | x_image_door.mojo |
| MEDIMG | 21 | medimg/ | host medimg/host/native.mojo:64; device medimg/native.mojo:65 | E | medimg_door.mojo |
| SIGNAL | 28 | signal/ | host signal/host/native_entry.mojo:17; device signal/native_entry.mojo:17 | E | signal_door.mojo |
| FFT | 22 | x_fft/ | host x_fft/host/native_entry.mojo:18; device x_fft/native_entry.mojo:18 | E | x_fft_door.mojo |
| NOPS | 16 | neuralops/ | host neuralops/host/native_entry.mojo:19; device neuralops/native_entry.mojo:19 | E | neuralops_door.mojo |
| RESAMPLE | 12 | resample/ | host resample/host/resample_native.mojo:300; device resample/resample_native.mojo:289 | E | resample_rows_pyapi_door.mojo, resample_resident_pyapi_door.mojo |
| RAND | 3 | randstreams/ | host randstreams/run.mojo:115 `rs_run_host`; device randstreams/device.mojo:25 `rs_run_device` (the typed tables host_native_entry / native_entry were deleted 2026-12-10, lane dead-mojo) | E | randstreams_door.mojo |
| LINALG | 44 | gemm/, core/linalg_ops_kit_run.mojo, core/linalg_decomp_run.mojo, pkpd/ (expm) | kernel ops gemm/host/linalg_dispatch.mojo:261, gemm/linalg_dispatch.mojo:206 (`linalg_native_v1`); qr / eigh / svdvals / svd are sequenced by the door over those cells (bindings/linalg_ops_decomp_door.mojo:1-12); expm pkpd/pkpd_host.mojo:14 | E (decompositions R) | linalg_native_door.mojo, linalg_ops_{decomp,lowbit,pmx,resample}_door.mojo |
| DECOMPFN | 7 | core/linalg_decomp_run.mojo, x_decomp/ | only the kernel-call table x_decomp/descriptor_host.mojo:25 (low-level operations, not the public functions) | R | decomp_native_door.mojo, linalg_ops_decomp_door.mojo |
| PREPFN | 8 | x_prep/stats.mojo, dmi.mojo, mutual_info.mojo, markers.mojo, select_*.mojo; bindings/prep_markers_run.mojo (a RUN under bindings/) | none | R | prep_select_native_door.mojo, prep_mutual_info_native_door.mojo, prep_rankdata_native_door.mojo, prep_markers_native_door.mojo |
| SCORECARD | 10 | x_prep/scorecard.mojo | host x_prep/host/scorecard_host.mojo:374; device x_prep/scorecard_device.mojo:802 | E | prep_scorecard_native_door.mojo |
| PREPX | 2 | x_prep/ | Scrublet host x_prep/host/scrublet_host.mojo:327, device x_prep/scrublet_device.mojo:477; MultiLabelBinarizer none (x_prep label kernels) | E (MLB R) | prep_scprep_native_door.mojo, prep_labels_native_door.mojo |
| GRAPH | 17 | x_neighbors/ (graph_host, spatial_host, fp_host), neighbors/ | host x_neighbors/native_descriptor_host.mojo:1120 `xn_native_v1`, device x_neighbors/native_descriptor_device.mojo:1121 (which public names its operations cover: not established by reading) | E | neighbors_graph_native_door.mojo, neighbors_spatial_native_door.mojo, fingerprint_native_door.mojo |
| ANN | 7 | x_ann/, ivf/ | host x_ann/ops_entry_host.mojo:312; device x_ann/ops_entry_device.mojo:415 | E | neighbors_ann_native_door.mojo, neighbors_ann_query_native_door.mojo |
| XCL | 3 | x_cluster/ | Harmony x_cluster/harmony_host.mojo:12, FlowSOM x_cluster/flowsom_host.mojo:12 (device :12 each); SelfOrganizingMap: not established | E | harmony_native_door.mojo, flowsom_native_door.mojo |
| SPEC | 3 | spectral/diffmap_words.mojo, spectral/spectral_native_execution.mojo | none | R | cfb_spectral_door.mojo |
| TSA | 11 | tsa/, arima/, holtwinters/, sequence/ | Holt-Winters tsa/tsa_ops_host.mojo:28 (device tsa/tsa_ops_device.mojo:43), ARIMA ops arima/arima_ops_host.mojo:23 (device arima/arima_ops_device.mojo:63); STL / VAR / Croston / GARCH / Prophet: the glue sequence/xseq_glue_host.mojo:20 (per class not established) | E (sequence forecasters R) | tsa_hw_native_door.mojo, tsa_autoarima_native_door.mojo, tsa_public_native_door.mojo, xseq_forecast_native_door.mojo, xseq_prophet_native_door.mojo |
| TREEX | 5 | xtrees/ | xtrees/glue_runs.mojo:2116 `x_trees_glue_v1`; explainers and the tree import: not established | E (R) | trees_explainer_native_door.mojo, trees_import_door.mojo, trees_public_auxiliary_door.mojo |
| HOST | 5 | core/host_archive_impl.mojo, core/native_archive_reader.mojo | forest ensemble/host_entry_table_forest.mojo:351, GBDT gbdt/gbdt_host_native_entry.mojo:265 | E | host_archive_native_door.mojo |
| GPK | 6 | gaussian_process/ reads them | values | N | member_gp_boundary_door.mojo |
| GBDTX | 22 | gbdt/ | constants; catboost_auto_learning_rate: not established | N | trees_public_gbdt_door.mojo |
| HDBX | 3 | hdbscan/ | host hdbscan/native_query_host.mojo:65; device hdbscan/native_query_device.mojo:138 | E | the HDBSCAN doors (which file holds the three functions: not established) |
| NN | 82 | autograd/, sequence/, training/, x_cnn/, mamba/, transformer/, embedding/ | sequence/model_host_dispatch.mojo:24 `model_native_v1` (Sequential, import); autograd/import_reader_dispatch.mojo:58; training/host/native_primitive_dispatch.mojo:74; training/host/optimizer_native.mojo:12; sequence/opt_entry_host.mojo:54; x_cnn/host/entry_runs_host.mojo:641; mamba/host/native_block_dispatch.mojo:58, :111; transformer/host/native_block_dispatch.mojo:63; ops.Session / Program: the autograd executor (an entry name not established) | E (partly R) | autograd_*_pyapi_door.mojo, sequential_*_door.mojo, xcnn_*_door.mojo, training_*_door.mojo, optimizer_*_door.mojo, mamba_public_native_door.mojo, transformer_public_native_door.mojo, embedding_layer_native_door.mojo, scvi_pyapi_door.mojo |
| LM | 38 | tokenizer/, training/byte_lm_*, transformer/, mamba/, core/lm_batch_run.mojo | training/byte_lm_host_dispatch.mojo:57, training/byte_lm_host_trainer_dispatch.mojo:247, transformer/causal_session_entry.mojo:235, mamba/causal_session_entry.mojo:21; tokenizer: none (Python-free bodies tokenizer/; GPU corpus tokenizer/gpu/corpus_gpu.mojo:353) | E (tokenizer R) | tokenizer_public_native_door.mojo, byte_lm_*_door.mojo, lm_corpus_public_native_door.mojo, causal_lm_public_door.mojo, model_catalog_native_door.mojo |
| PAR | 53 | core/parallel_entry_table.mojo, ivf/ | core/parallel_base_entry_host.mojo:25 (base folds and merges), ivf/parallel_ivf_entry_host.mojo:24; the drivers are the doors | R | parallel_public_native_door.mojo, parallel_shard_native_door.mojo, cross_vendor_native_door.mojo, parallel_byte_native_door.mojo, parallel_causal_native_door.mojo |
| RUN | 16 | core/fitted_digest.mojo (digest); the rest is the Python adapter's process state | C has `mojolearn_core_column` (capi/mojolearn_core.h:378) and `mojolearn_member_digest` (:412) | N / partial | backend_public_native_door.mojo, fitted_digest_door.mojo |
| MOD | 53 | namespaces | - | N | - |

By status, 48 keys: **E 29** (MET, SS, MIXED, MCRISK, PORT, OPT, PDE, PHD, PMX, ASTRO, IMG, MEDIMG, SIGNAL, FFT, NOPS,
RESAMPLE, RAND, LINALG, SCORECARD, PREPX, GRAPH, ANN, XCL, TSA, TREEX, HOST, HDBX, NN, LM; eight of them with an R
part named in the row), **Ed 8** (SURV, SURVX, CAUSAL, CONF, BAYES, SEQMC, GEO, CHEM; CAUSAL's host column is R),
**R 7** (META-E, MSEL, STATS, DECOMPFN, PREPFN, SPEC, PAR), **N 4** (GPK, GBDTX, RUN, MOD).

### 1.6 The non-member rows

Paths are under bindings/mojolearn/. A name without a dot is `mojolearn.<name>`; `sub.name` is `mojolearn.sub.name`.

**META-E** (core Ensemble family 39, `META_*` kinds core/ensemble_member.mojo:314-343)

| public name | kind | Python definition | note |
|---|---|---|---|
| VotingClassifier | META | _trees_voting.py:20 | META_VOTE_CLASSIFIER 0 |
| VotingRegressor | META | _trees_voting.py:163 | META_VOTE_REGRESSOR 1 |
| StackingClassifier | META | _trees_stacking.py:55 | META_STACK_CLASSIFIER 2 |
| StackingRegressor | META | _trees_stacking.py:188 | META_STACK_REGRESSOR 3 |
| OneVsRestClassifier | META | _trees_one_vs_rest.py:18 | META_OVR 4 |
| CalibratedClassifierCV | META | _trees_calibration.py:31 | META_CALIBRATED 5 |
| BaggingClassifier | META | _trees_bagging.py:63 | META_BAG_CLASSIFIER 6 |
| BaggingRegressor | META | _trees_bagging.py:200 | META_BAG_REGRESSOR 7 |
| AdaBoostClassifier | META | _trees_adaboost.py:37 | META_ADA_CLASSIFIER 8 |
| AdaBoostRegressor | META | _trees_adaboost.py:163 | META_ADA_REGRESSOR 9 |
| model_selection.GridSearchCV | META | model_selection.py:1769 | META_SEARCH_CLASSIFIER / _REGRESSOR 10 / 11 (by the base's role) |
| model_selection.RandomizedSearchCV | META | model_selection.py:1857 | as GridSearchCV, seed word META_SEARCH_SEED |
| MultiOutputClassifier | META | _trees_multioutput.py:104 | META_MULTI_CLASSIFIER 12 |
| MultiOutputRegressor | META | _trees_multioutput.py:21 | META_MULTI_REGRESSOR 13 |
| RFE | META | _prep_encode.py:1673 | META_RFE_CLASSIFIER / _REGRESSOR 14 / 15 |
| IterativeImputer | META | _prep_encode.py:1036 | META_ITERIMP 16 (core/meta_iterimp_run.mojo) |

**MET** (69; every one `metrics.<name>`; the entry operation in the last column)

| public name | kind | Python definition | entry operation |
|---|---|---|---|
| metrics.accuracy_score | FN | _metrics_impl.py:191 | cls 9 |
| metrics.confusion_matrix | FN | _metrics_impl.py:1212 | cluster table 14 |
| metrics.precision_score | FN | _metrics_impl.py:1262 | cluster table 15 (PRF) |
| metrics.recall_score | FN | _metrics_impl.py:1309 | cluster table 15 |
| metrics.f1_score | FN | _metrics_impl.py:1357 | cluster table 15 |
| metrics.log_loss | FN | _metrics_impl.py:1024 | none: RUN core/mcls_classify_run.mojo via mcls_classify_door.mojo |
| metrics.roc_auc_score | FN | _metrics_impl.py:1090 | cluster table 12 |
| metrics.precision_recall_curve | FN | _metrics_impl.py:1147 | cluster table 13 |
| metrics.adjusted_rand_score | FN | _metrics_impl.py:284 | cluster table 1 |
| metrics.completeness_score | FN | _metrics_impl.py:481 | cluster table 4 |
| metrics.entropy | FN | _metrics_impl.py:324 | cluster table 9 |
| metrics.fowlkes_mallows_score | FN | _metrics_impl.py:408 | cluster table 6 |
| metrics.homogeneity_completeness_v_measure | FN | _metrics_impl.py:544 | cluster table 7 |
| metrics.homogeneity_score | FN | _metrics_impl.py:445 | cluster table 3 |
| metrics.kl_divergence | FN | _metrics_impl.py:795 | cluster table 10 |
| metrics.mutual_info_score | FN | _metrics_impl.py:368 | cluster table 2 |
| metrics.mean_squared_error | FN | _metrics_impl.py:657 | reg 1 |
| metrics.mean_absolute_error | FN | _metrics_impl.py:702 | reg 2 |
| metrics.root_mean_squared_error | FN | _metrics_impl.py:746 | reg 3 |
| metrics.r2_score | FN | _metrics_impl.py:596 | reg 0 |
| metrics.rand_score | FN | _metrics_impl.py:248 | cluster table 0 |
| metrics.silhouette_samples | FN | _metrics_impl.py:902 | cluster table 8 |
| metrics.silhouette_score | FN | _metrics_impl.py:848 | cluster table 8 |
| metrics.trustworthiness | FN | _metrics_impl.py:962 | cluster table 11 |
| metrics.v_measure_score | FN | _metrics_impl.py:512 | cluster table 5 |
| metrics.balanced_accuracy_score | FN | _metrics_classification.py:108 | cls 2 |
| metrics.class_likelihood_ratios | FN | _metrics_classification.py:199 | cls 7 |
| metrics.classification_report | FN | _metrics_classification.py:233 | cls 8 |
| metrics.cohen_kappa_score | FN | _metrics_classification.py:139 | cls 6 |
| metrics.fbeta_score | FN | _metrics_classification.py:73 | cls 0 |
| metrics.hamming_loss | FN | _metrics_classification.py:157 | cls 5 |
| metrics.jaccard_score | FN | _metrics_classification.py:90 | cls 1 |
| metrics.matthews_corrcoef | FN | _metrics_classification.py:125 | cls 3 |
| metrics.multilabel_confusion_matrix | FN | _metrics_classification.py:25 | cls 4 |
| metrics.precision_recall_fscore_support | FN | _metrics_classification.py:52 | cls 0 |
| metrics.zero_one_loss | FN | _metrics_classification.py:171 | cls 5 |
| metrics.d2_absolute_error_score | FN | _metrics_regression.py:219 | reg 12 |
| metrics.d2_pinball_score | FN | _metrics_regression.py:203 | reg 16 |
| metrics.d2_tweedie_score | FN | _metrics_regression.py:187 | reg 15 |
| metrics.explained_variance_score | FN | _metrics_regression.py:121 | reg 8 |
| metrics.max_error | FN | _metrics_regression.py:108 | reg 9 |
| metrics.mean_absolute_percentage_error | FN | _metrics_regression.py:60 | reg 6 |
| metrics.mean_gamma_deviance | FN | _metrics_regression.py:174 | reg 11 |
| metrics.mean_pinball_loss | FN | _metrics_regression.py:76 | reg 13 |
| metrics.mean_poisson_deviance | FN | _metrics_regression.py:161 | reg 10 |
| metrics.mean_squared_log_error | FN | _metrics_regression.py:28 | reg 4 |
| metrics.mean_tweedie_deviance | FN | _metrics_regression.py:146 | reg 14 |
| metrics.median_absolute_error | FN | _metrics_regression.py:91 | reg 7 |
| metrics.root_mean_squared_log_error | FN | _metrics_regression.py:45 | reg 5 |
| metrics.auc | FN | _metrics_curves.py:72 | curve 0 |
| metrics.average_precision_score | FN | _metrics_curves.py:88 | curve 1-3 |
| metrics.det_curve | FN | _metrics_curves.py:46 | curve 6 |
| metrics.roc_curve | FN | _metrics_curves.py:23 | curve 5 |
| metrics.top_k_accuracy_score | FN | _metrics_curves.py:105 | curve 4 |
| metrics.brier_score_loss | FN | _metrics_ranking.py:13 | rank 0 |
| metrics.coverage_error | FN | _metrics_ranking.py:123 | rank 6 |
| metrics.d2_brier_score | FN | _metrics_ranking.py:47 | rank 2 |
| metrics.d2_log_loss_score | FN | _metrics_ranking.py:31 | rank 1 |
| metrics.dcg_score | FN | _metrics_ranking.py:79 | rank 4 |
| metrics.hinge_loss | FN | _metrics_ranking.py:63 | rank 3 |
| metrics.label_ranking_average_precision_score | FN | _metrics_ranking.py:136 | rank 7 |
| metrics.label_ranking_loss | FN | _metrics_ranking.py:149 | rank 8 |
| metrics.ndcg_score | FN | _metrics_ranking.py:104 | rank 5 |
| metrics.adjusted_mutual_info_score | FN | _metrics_cluster.py:73 | cluster 3 |
| metrics.calinski_harabasz_score | FN | _metrics_cluster.py:89 | cluster 4 |
| metrics.contingency_matrix | FN | _metrics_cluster.py:17 | cluster 0 |
| metrics.davies_bouldin_score | FN | _metrics_cluster.py:104 | cluster 5 |
| metrics.normalized_mutual_info_score | FN | _metrics_cluster.py:56 | cluster 2 |
| metrics.pair_confusion_matrix | FN | _metrics_cluster.py:35 | cluster 1 |

Operation codes: reg = core/metrics_reg_entry.mojo:87, cls = core/metrics_cls_entry.mojo:128, cluster =
core/metrics_cluster_entry.mojo:75, curve = core/metrics_curve_entry.mojo:98, rank = core/metrics_rank_entry.mojo:82,
cluster table = core/metrics_cluster_table.mojo:84-104 (served by metrics/host/cluster_entry_host.mojo:189).

**MSEL** (30)

| public name | kind | Python definition | note |
|---|---|---|---|
| cross_val_score | FN | model_selection.py:252 | takes an estimator (section 3.6) |
| model_selection.split_descriptor | FN | model_selection.py:144 | |
| model_selection.default_folds | FN | model_selection.py:212 | |
| model_selection.KFold | CU | model_selection.py:423 | a splitter (a cv value, section 3.4) |
| model_selection.StratifiedKFold | CU | model_selection.py:463 | splitter |
| model_selection.GroupKFold | CU | model_selection.py:507 | splitter |
| model_selection.StratifiedGroupKFold | CU | model_selection.py:548 | splitter |
| model_selection.TimeSeriesSplit | CU | model_selection.py:590 | splitter |
| model_selection.ShuffleSplit | CU | model_selection.py:888 | splitter |
| model_selection.StratifiedShuffleSplit | CU | model_selection.py:987 | splitter |
| model_selection.GroupShuffleSplit | CU | model_selection.py:942 | splitter |
| model_selection.LeaveOneOut | CU | model_selection.py:638 | splitter |
| model_selection.LeavePOut | CU | model_selection.py:674 | splitter |
| model_selection.LeaveOneGroupOut | CU | model_selection.py:714 | splitter |
| model_selection.LeavePGroupsOut | CU | model_selection.py:754 | splitter |
| model_selection.RepeatedKFold | CU | model_selection.py:819 | splitter |
| model_selection.RepeatedStratifiedKFold | CU | model_selection.py:852 | splitter |
| model_selection.PredefinedSplit | CU | model_selection.py:1038 | splitter |
| model_selection.train_test_split | FN | model_selection.py:1138 | |
| model_selection.check_cv | FN | model_selection.py:1086 | returns a splitter |
| model_selection.cross_validate | FN | model_selection.py:1378 | takes an estimator |
| model_selection.cross_val_predict | FN | model_selection.py:1450 | takes an estimator |
| model_selection.ParameterGrid | CU | model_selection.py:1508 | a candidate list (section 3.4 param_grid) |
| model_selection.ParameterSampler | CU | model_selection.py:1543 | as ParameterGrid, seeded |
| model_selection.validation_curve | FN | model_selection.py:1926 | takes an estimator |
| model_selection.learning_curve | FN | model_selection.py:1986 | takes an estimator |
| model_selection.permutation_test_score | FN | model_selection.py:2061 | takes an estimator |
| model_selection.get_scorer | FN | model_selection.py:1344 | a scorer by name |
| model_selection.make_scorer | CU | model_selection.py:1235 | audit: was AO. It takes only Mojolearn's own metric functions ("Custom metric functions and callable objects are not accepted", model_selection.py:1247-1248; one native call :1268): a scorer SPECIFICATION (metric name, response_method, greater_is_better, keywords), meaningful in every language: a scorer value (3.3 `"type": "scorer"`), owner F8 |
| model_selection.get_scorer_names | FN | model_selection.py:1328 | |

**STATS** (10)

| public name | kind | Python definition |
|---|---|---|
| mannwhitneyu | FN | _stats.py:287 |
| ranksums | FN | _stats.py:339 |
| wilcoxon | FN | _stats.py:377 |
| ttest_ind | FN | _stats.py:435 |
| ttest_rel | FN | _stats.py:484 |
| ttest_1samp | FN | _stats.py:521 |
| false_discovery_control | FN | _stats.py:561 |
| multipletests | FN | _stats.py:600 |
| PermutationMethod | CU | _stats.py:187 (a `method=` value of the tests) |
| MonteCarloMethod | CU | _stats.py:239 (a `method=` value) |

**SURV** (10)

| public name | kind | Python definition |
|---|---|---|
| KaplanMeierFitter | NM | _survival.py:23 |
| logrank_test | FN | _survival.py:244 |
| multivariate_logrank_test | FN | _survival.py:290 |
| CoxPHFitter | NM | _survival_cox.py:26 |
| concordance_index | FN | _survival_metrics.py:18 |
| concordance_index_censored | FN | _survival_metrics.py:51 |
| concordance_index_ipcw | FN | _survival_metrics.py:81 |
| cumulative_dynamic_auc | FN | _survival_metrics.py:117 |
| brier_score | FN | _survival_metrics.py:155 |
| integrated_brier_score | FN | _survival_metrics.py:186 |

**SURVX** (8)

| public name | kind | Python definition |
|---|---|---|
| AalenJohansenFitter | NM | survx.py:31 |
| FineGrayFitter | NM | survx.py:179 |
| CauseSpecificCoxFitter | NM | survx.py:339 |
| WeibullAFTFitter | NM | survx.py:666 |
| ExponentialAFTFitter | NM | survx.py:684 |
| LogNormalAFTFitter | NM | survx.py:700 |
| LogLogisticAFTFitter | NM | survx.py:717 |
| RandomSurvivalForest | NM | _survx_rsf.py:40 |

**CAUSAL** (17)

| public name | kind | Python definition | note |
|---|---|---|---|
| LogisticRegressionPropensityModel | NM | causal.py:58 | |
| compute_propensity_score | FN | causal.py:179 | takes `p_model` (an estimator) |
| trim_propensity | FN | causal.py:224 | |
| overlap_diagnostics | FN | causal.py:279 | |
| OverlapResult | CU | causal.py:258 | result object |
| IPWEstimator | META | causal.py:308 | `propensity_model` (causal.py:390) |
| DRLearner | META | causal.py:445 | `model_propensity`, `model_regression`, `model_final` (causal.py:525) |
| NearestNeighborMatch | NM | causal.py:611 | |
| SLearner | META | causal.py:796 | `overall_model` (causal.py:832) |
| TLearner | META | causal.py:839 | `models` (causal.py:872) |
| XLearner | META | causal.py:879 | `models`, `cate_models`, `propensity_model` (causal.py:919) |
| uplift_curve | FN | causal.py:929 | |
| qini_curve | FN | causal.py:963 | |
| perfect_uplift_curve | FN | causal.py:975 | |
| perfect_qini_curve | FN | causal.py:986 | |
| uplift_auc_score | FN | causal.py:997 | |
| qini_auc_score | FN | causal.py:1014 | |

**CONF** (14)

| public name | kind | Python definition | note |
|---|---|---|---|
| conformal.split_conformal_interval | FN | conformal.py:41 | |
| conformal.split_conformal_set | FN | conformal.py:91 | |
| conformal.regression_coverage_score | FN | conformal.py:146 | |
| conformal.regression_mean_width_score | FN | conformal.py:173 | |
| conformal.classification_coverage_score | FN | conformal.py:198 | |
| conformal.classification_mean_width_score | FN | conformal.py:227 | |
| conformal.conformal_folds | FN | conformal.py:253 | |
| conformal.cross_conformal_interval | FN | conformal.py:286 | |
| conformal.conformalized_quantile_interval | FN | conformal.py:335 | |
| conformal.adaptive_conformal_interval | FN | conformal.py:380 | |
| conformal.SplitConformalRegressor | META | _conformal_estimators.py:68 | `estimator`, `prefit` (:112) |
| conformal.SplitConformalClassifier | META | _conformal_estimators.py:188 | (:232) |
| conformal.CrossConformalRegressor | META | _conformal_estimators.py:308 | (:352) |
| conformal.ConformalizedQuantileRegressor | META | _conformal_estimators.py:421 | (:458) |

**BAYES** (13)

| public name | kind | Python definition | note |
|---|---|---|---|
| bayes.MultivariateNormalModel | CU | bayes.py:55 | a model specification (read by MCMC's door) |
| bayes.LinearRegressionModel | CU | bayes.py:79 | model specification |
| bayes.LogisticRegressionModel | CU | bayes.py:117 | model specification |
| bayes.HierarchicalNormalModel | CU | bayes.py:150 | model specification |
| bayes.UserModel | CU | _bayes_usermodel.py:13 | a captured ops program (section 5.3) |
| bayes.RandomWalkMetropolis | CU | bayes.py:182 | sampler specification |
| bayes.HMC | CU | bayes.py:200 | sampler specification |
| bayes.NUTS | CU | bayes.py:237 | sampler specification |
| bayes.MCMC | NM | bayes.py:274 | |
| bayes.rhat | FN | bayes.py:381 | |
| bayes.ess | FN | bayes.py:404 | |
| bayes.mcse | FN | bayes.py:436 | |
| bayes.summary | FN | bayes.py:458 | |

**SEQMC** (9)

| public name | kind | Python definition | note |
|---|---|---|---|
| CategoricalHMM | NM | _seqmc_hmm.py:174 | |
| GaussianHMM | NM | _seqmc_hmm.py:254 | |
| ParticleFilter | NM | _seqmc_pf.py:183 | |
| LinearGauss | CU | _seqmc_pf.py:30 | model specification |
| MVLinearGauss | CU | _seqmc_pf.py:55 | model specification |
| StochVol | CU | _seqmc_pf.py:86 | model specification |
| BearingsOnly | CU | _seqmc_pf.py:109 | model specification |
| seqmc.ConvergenceMonitor | CU | _seqmc_hmm.py:27 | fit record |
| seqmc.UserStateSpace | CU | _seqmc_pf.py:144 | a captured ops program (section 5.3) |

**SS** (5)

| public name | kind | Python definition |
|---|---|---|
| statespace.KalmanFilter | NM | statespace.py:77 |
| statespace.ExtendedKalmanFilter | NM | statespace.py:269 |
| statespace.UnscentedKalmanFilter | NM | statespace.py:368 |
| statespace.UnobservedComponents | NM | statespace.py:484 |
| statespace.UnobservedComponentsResults | CU | statespace.py:604 |

**MIXED** (14)

| public name | kind | Python definition | note |
|---|---|---|---|
| mixedmodels.GEE | NM | mixedmodels.py:178 | |
| mixedmodels.GEEResults | CU | mixedmodels.py:139 | result object |
| mixedmodels.MixedLM | NM | mixedmodels.py:326 | |
| mixedmodels.MixedLMResults | CU | mixedmodels.py:280 | result object |
| mixedmodels.MixedGLM | NM | mixedmodels.py:430 | |
| mixedmodels.MixedGLMResults | CU | mixedmodels.py:409 | result object |
| mixedmodels.families | CU | mixedmodels.py:81 | a namespace of family values (statsmodels' `families`) |
| mixedmodels.cov_struct | CU | mixedmodels.py:88 | a namespace of covariance structures |
| mixedmodels.Gaussian | CU | mixedmodels.py:18 | family value |
| mixedmodels.Binomial | CU | mixedmodels.py:31 | family value |
| mixedmodels.Poisson | CU | mixedmodels.py:44 | family value |
| mixedmodels.Independence | CU | mixedmodels.py:57 | covariance structure value |
| mixedmodels.Exchangeable | CU | mixedmodels.py:61 | covariance structure value |
| mixedmodels.Autoregressive | CU | mixedmodels.py:65 | covariance structure value |

**GEO** (7)

| public name | kind | Python definition |
|---|---|---|
| vario_estimate | FN | geostat.py:33 |
| standard_bins | FN | geostat.py:99 |
| VariogramModel | NM | geostat.py:136 |
| SimpleKriging | NM | geostat.py:375 |
| OrdinaryKriging | NM | geostat.py:296 |
| UniversalKriging | NM | geostat.py:424 |
| OrdinaryKriging3D | NM | geostat.py:504 |

**CHEM** (7)

| public name | kind | Python definition |
|---|---|---|
| chem.DESCRIPTOR_NAMES | CONST | chem.py:21 (audit: the public tuple; _chem_door.py:22 is the door's own copy) |
| chem.read_smiles | FN | chem.py:27 |
| chem.morgan_fingerprint | FN | chem.py:71 |
| chem.path_fingerprint | FN | chem.py:119 |
| chem.molecular_descriptors | FN | chem.py:159 |
| chem.butina_clustering | FN | chem.py:192 |
| chem.maxmin_pick | FN | chem.py:228 |

**MCRISK** (25; all in mcrisk.py)

| public name | kind | line | public name | kind | line |
|---|---|---|---|---|---|
| mcrisk.black_scholes | FN | 82 | mcrisk.mc_barrier | FN | 579 |
| mcrisk.black_scholes_merton | FN | 119 | mcrisk.mc_american | FN | 629 |
| mcrisk.delta | FN | 150 | mcrisk.var_es | FN | 676 |
| mcrisk.gamma | FN | 182 | mcrisk.value_at_risk | FN | 712 |
| mcrisk.vega | FN | 213 | mcrisk.expected_shortfall | FN | 730 |
| mcrisk.theta | FN | 245 | mcrisk.monte_carlo_var | FN | 748 |
| mcrisk.rho | FN | 277 | mcrisk.stress_test | FN | 805 |
| mcrisk.implied_volatility | FN | 309 | mcrisk.GaussianCopula | NM | 950 |
| mcrisk.simulate_gbm | FN | 354 | mcrisk.StudentTCopula | NM | 978 |
| mcrisk.simulate_ou | FN | 397 | mcrisk.ClaytonCopula | NM | 1009 |
| mcrisk.simulate_heston | FN | 441 | mcrisk.GumbelCopula | NM | 1034 |
| mcrisk.mc_european | FN | 494 | mcrisk.FrankCopula | NM | 1060 |
| mcrisk.mc_asian | FN | 535 | | | |

**PORT** (5)

| public name | kind | line |
|---|---|---|
| portfolio.min_variance | FN | portfolio.py:92 |
| portfolio.mean_variance | FN | portfolio.py:135 |
| portfolio.max_sharpe | FN | portfolio.py:188 |
| portfolio.risk_parity | FN | portfolio.py:233 |
| portfolio.PortfolioResult | CU | portfolio.py:63 |

**OPT** (7)

| public name | kind | Python definition | note |
|---|---|---|---|
| optimize.solve_qp | FN | optimize.py:163 | |
| optimize.linprog | FN | optimize.py:239 | |
| optimize.minimize | FN | optimize.py:302 | the objective is a captured ops program or a built-in (section 5.3) |
| optimize.OptimizeResult | CU | optimize.py:71 | result object |
| optimize.QPResult | CU | optimize.py:139 | result object |
| optimize.QPInfo | CU | optimize.py:113 | result record |
| optimize.UserObjective | CU | _optimize_usermodel.py:13 | a captured ops program |

**PDE** (7)

| public name | kind | line |
|---|---|---|
| pde.heat | FN | pde.py:67 |
| pde.advection | FN | pde.py:116 |
| pde.wave | FN | pde.py:159 |
| pde.shallow_water | FN | pde.py:202 |
| pde.spectral_poisson | FN | pde.py:248 |
| pde.spectral_heat | FN | pde.py:278 |
| pde.spectral_burgers | FN | pde.py:310 |

**PHD** (4, FN; pharmadev.py)

| public name | kind | line |
|---|---|---|
| pharmadev.nca | FN | pharmadev.py:43 |
| pharmadev.bioequivalence | FN | pharmadev.py:127 |
| pharmadev.drm | FN | pharmadev.py:190 |
| pharmadev.pbpk_simulate | FN | pharmadev.py:262 |

**PMX** (7)

| public name | kind | Python definition |
|---|---|---|
| NonlinearMixedEffects | NM | _pmx_estimator.py:83 |
| pharmacometrics.simulate | FN | _pmx_numerics.py:134 |
| pharmacometrics.vpc | FN | _pmx_diagnostics.py:21 |
| pharmacometrics.npde | FN | _pmx_diagnostics.py:98 |
| pharmacometrics.expm | FN | _pmx_numerics.py:38 (the same object as linalg.expm: two public paths, two rows) |
| pharmacometrics.expm_multiply | FN | _pmx_numerics.py:75 (same as linalg.expm_multiply) |
| pharmacometrics.read_nmtran | FN | _pmx_estimator.py:573 |

**ASTRO** (32; astro.py)

| public name | kind | line | public name | kind | line |
|---|---|---|---|---|---|
| astro.quaternion_multiply | FN | 82 | astro.ecef_to_eci | FN | 573 |
| astro.quaternion_rotate | FN | 111 | astro.earth_rotation_angle | FN | 600 |
| astro.quaternion_slerp | FN | 144 | astro.haversine_distance | FN | 633 |
| astro.quaternion_to_matrix | FN | 176 | astro.vincenty_inverse | FN | 662 |
| astro.matrix_to_quaternion | FN | 203 | astro.vincenty_direct | FN | 698 |
| astro.quaternion_to_euler | FN | 230 | astro.kepler_to_state | FN | 738 |
| astro.euler_to_quaternion | FN | 265 | astro.state_to_kepler | FN | 772 |
| astro.geodetic2ecef | FN | 298 | astro.kepler_propagate | FN | 804 |
| astro.ecef2geodetic | FN | 329 | astro.propagate_orbits | FN | 841 |
| astro.ecef2enu | FN | 358 | astro.ballistic_trajectory | FN | 912 |
| astro.ecef2ned | FN | 389 | astro.GM_EARTH | CONST | 51 |
| astro.geodetic2enu | FN | 407 | astro.J2_EARTH | CONST | 53 |
| astro.geodetic2ned | FN | 438 | astro.R_EARTH | CONST | 55 |
| astro.enu2ecef | FN | 456 | astro.OMEGA_EARTH | CONST | 57 |
| astro.ned2ecef | FN | 487 | | | |
| astro.enu2geodetic | FN | 505 | | | |
| astro.ned2geodetic | FN | 523 | | | |
| astro.eci_to_ecef | FN | 541 | | | |

**IMG** (7)

| public name | kind | line |
|---|---|---|
| image.resize | FN | image.py:67 |
| image.rescale | FN | image.py:136 |
| image.zoom | FN | image.py:174 |
| image.map_coordinates | FN | image.py:218 |
| image.spline_filter | FN | image.py:258 |
| image.spline_filter1d | FN | image.py:291 |
| image.resample_to_spacing | FN | image.py:324 |

**MEDIMG** (21, FN; medimg.py)

| public name | line | public name | line |
|---|---|---|---|
| medimg.compute_dice | 80 | medimg.binary_erosion | 476 |
| medimg.compute_iou | 118 | medimg.binary_dilation | 517 |
| medimg.get_confusion_matrix | 150 | medimg.binary_opening | 546 |
| medimg.compute_confusion_matrix_metric | 181 | medimg.binary_closing | 574 |
| medimg.compute_volume_similarity | 215 | medimg.register_rigid | 608 |
| medimg.compute_hausdorff_distance | 246 | medimg.register_affine | 662 |
| medimg.compute_average_surface_distance | 294 | medimg.demons_registration | 696 |
| medimg.label | 337 | medimg.affine_transform | 738 |
| medimg.region_sizes | 379 | medimg.warp | 785 |
| medimg.get_largest_connected_component_mask | 405 | medimg.compose_displacement_fields | 826 |
| medimg.binary_fill_holes | 438 | | |

**SIGNAL** (28; `mojolearn.signal` is _signal_api.py, bindings/mojolearn/__init__.py:375)

| public name | kind | line | public name | kind | line |
|---|---|---|---|---|---|
| signal.lfilter | FN | 74 | signal.stft | FN | 578 |
| signal.sosfilt | FN | 114 | signal.istft | FN | 630 |
| signal.filtfilt | FN | 148 | signal.spectrogram | FN | 668 |
| signal.sosfiltfilt | FN | 190 | signal.csd | FN | 702 |
| signal.upfirdn | FN | 223 | signal.dwt | FN | 735 |
| signal.resample_poly | FN | 257 | signal.idwt | FN | 766 |
| signal.get_window | FN | 294 | signal.wavedec | FN | 791 |
| signal.firwin | FN | 327 | signal.waverec | FN | 815 |
| signal.butter | FN | 364 | signal.WaveletPacket | NM | 851 |
| signal.cheby1 | FN | 398 | signal.cwt | FN | 915 |
| signal.cheby2 | FN | 422 | signal.cusum | FN | 953 |
| signal.lfilter_zi | FN | 446 | signal.Pelt | NM | 987 |
| signal.sosfilt_zi | FN | 470 | signal.online_changepoint_detection | FN | 1053 |
| signal.welch | FN | 493 | | | |
| signal.periodogram | FN | 545 | | | |

**FFT** (22; fft.py)

| public name | kind | line | public name | kind | line |
|---|---|---|---|---|---|
| fft.fft | FN | 69 (added in 1.1 d) | fft.irfftn | FN | 270 |
| fft.ifft | FN | 107 | fft.fftfreq | FN | 338 |
| fft.rfft | FN | 123 | fft.rfftfreq | FN | 363 |
| fft.irfft | FN | 148 | fft.fftshift | FN | 376 |
| fft.hfft | FN | 177 | fft.ifftshift | FN | 401 |
| fft.ihfft | FN | 194 | fft.RealSHT | NM | 412 |
| fft.fft2 | FN | 286 | fft.InverseRealSHT | NM | 470 |
| fft.ifft2 | FN | 299 | fft.RealVectorSHT | NM | 509 |
| fft.rfft2 | FN | 312 | fft.InverseRealVectorSHT | NM | 570 |
| fft.irfft2 | FN | 325 | | | |
| fft.fftn | FN | 210 | | | |
| fft.ifftn | FN | 241 | | | |
| fft.rfftn | FN | 254 | | | |

**NOPS** (16, FN; neuralops.py)

| public name | line | public name | line |
|---|---|---|---|
| neuralops.gcn_conv | 84 | neuralops.mpnn | 341 |
| neuralops.gcn_conv_backward | 129 | neuralops.mpnn_backward | 395 |
| neuralops.sage_conv | 160 | neuralops.spectral_conv1d | 418 |
| neuralops.sage_conv_backward | 193 | neuralops.spectral_conv1d_backward | 448 |
| neuralops.gat_conv | 214 | neuralops.spectral_conv2d | 467 |
| neuralops.gat_conv_backward | 257 | neuralops.spectral_conv2d_backward | 499 |
| neuralops.gin_conv | 281 | neuralops.deeponet | 518 |
| neuralops.gin_conv_backward | 318 | neuralops.deeponet_backward | 558 |

**RESAMPLE** (12; resample.py)

| public name | kind | line |
|---|---|---|
| resample.bootstrap | FN | 151 |
| resample.permutation_test | FN | 230 |
| resample.monte_carlo_integrate | FN | 301 |
| resample.resample | FN | 435 (added in 1.1 d) |
| resample.resample_indices | FN | 349 |
| resample.BootstrapResult | CU | 68 |
| resample.PermutationTestResult | CU | 93 |
| resample.MonteCarloResult | CU | 113 |
| resample.STATISTICS | CONST | 50 |
| resample.METHODS | CONST | 53 |
| resample.ALTERNATIVES | CONST | 56 |
| resample.INTEGRANDS | CONST | 59 |

**RAND** (3)

| public name | kind | line |
|---|---|---|
| RandomStream | NM | randstreams.py:15 |
| Sobol | NM | randstreams.py:189 |
| Halton | NM | randstreams.py:238 |

**LINALG** (44)

| public name | kind | Python definition | public name | kind | Python definition |
|---|---|---|---|---|---|
| matmul | FN | _linalg_impl.py:226 | linalg.PROFILE_INT15 | CONST | _linalg_impl.py:113 |
| linalg.numeric_mode | FN | _linalg_impl.py:151 (added in 1.1 d) | linalg.INT15_MAX_K | CONST | _linalg_impl.py:115 |
| linalg.profile | FN | _linalg_impl.py:171 | linalg.expm | FN | _pmx_numerics.py:38 |
| linalg.require_identical | FN | _linalg_impl.py:190 | linalg.expm_multiply | FN | _pmx_numerics.py:75 |
| linalg.qr | FN | _linalg_impl.py:644 | linalg_fast.matmul_fused | FN | linalg_fast.py:24 |
| linalg.eigh | FN | _linalg_impl.py:680 | linalg_fast.has_fused | FN | linalg_fast.py:19 |
| linalg.svdvals | FN | _linalg_impl.py:716 | linalg_fast.EPILOGUES | CONST | linalg_fast.py:16 |
| linalg.svd | FN | _linalg_impl.py:762 | linalg_fast.has_bf16 | FN | linalg_fast.py:61 (`_ENTRIES`: the native `fast_bf16_available`) |
| linalg.PROFILE | CONST | _linalg_impl.py:93 (the snapshot named _byte_lm_impl.py:96: wrong) | linalg_fast.to_bf16 | FN | linalg_fast.py:61 (`fast_to_bf16`; the snapshot resolved it to _linalg_impl.py:308. Audit: `linalg.to_bf16` / `from_bf16` are the binding's `public_fast_to_bf16` / `public_fast_from_bf16` (linalg.py:98-99), a different export: two objects) |
| linalg.PROFILE_FAMILY | CONST | _linalg_impl.py:91 | linalg_fast.from_bf16 | FN | linalg_fast.py:61-62 (`_ENTRIES`) |
| linalg.PROFILE_VERSION | CONST | _linalg_impl.py:92 | linalg_fast.matmul_bf16 | FN | linalg_fast.py:61-62 (`_ENTRIES`) |
| linalg.matmul_bf16 | FN | _linalg_impl.py:388 | lowbit.FORMATS | CONST | lowbit.py:30 |
| linalg.matmul_int8 | FN | _linalg_impl.py:406 | lowbit.BF16Weight | CU | lowbit.py:38 |
| linalg.to_bf16 | FN | _linalg_impl.py:308 | lowbit.Int8Weight | CU | lowbit.py:64 |
| linalg.from_bf16 | FN | _linalg_impl.py:324 | lowbit.pack | FN | lowbit.py:163 |
| linalg.quantize_int8 | FN | _linalg_impl.py:355 | lowbit.unpack | FN | lowbit.py:184 |
| linalg.dequantize_int8 | FN | _linalg_impl.py:375 | lowbit.materialize | FN | lowbit.py:184 (`materialize = unpack`, lowbit.py:205: the def of unpack) |
| linalg.PROFILE_BF16 | CONST | _linalg_impl.py:106 | lowbit.format_of | FN | lowbit.py:96 |
| linalg.PROFILE_INT8 | CONST | _linalg_impl.py:107 | lowbit.is_packed | FN | lowbit.py:91 |
| linalg.matmul_int15 | FN | _linalg_impl.py:471 | lowbit.pack_one | FN | lowbit.py:124 |
| linalg.quantize_int15 | FN | _linalg_impl.py:433 | lowbit.materialize_one | FN | lowbit.py:146 |
| linalg.dequantize_int15 | FN | _linalg_impl.py:458 | lowbit.widen_bf16 | FN | lowbit.py:111 |

**DECOMPFN** (7, FN)

| public name | Python definition | public name | Python definition |
|---|---|---|---|
| johnson_lindenstrauss_min_dim | _decomp_jl.py:13 | lstsq | _decomp_linalg.py:268 |
| lu_factor | _decomp_linalg.py:41 | randomized_svd | _decomp_linalg.py:199 |
| lu_solve | _decomp_linalg.py:106 | sparse_encode | _decomp_dl.py:19 |
| solve | _decomp_linalg.py:148 | | |

**PREPFN** (8, FN; _prep_encode.py)

| public name | line | public name | line |
|---|---|---|---|
| f_classif | 1196 | mutual_info_classif | 1574 |
| f_regression | 1409 | rankdata | 1365 |
| r_regression | 1449 | mutual_info_regression | 1625 |
| chi2 | 1231 | rank_genes_groups | 1266 |

**SCORECARD** (10, FN; _prep_scorecard.py)

| public name | line | public name | line |
|---|---|---|---|
| woe_binning | 17 | population_stability_index | 290 |
| woe_transform | 119 | characteristic_stability_index | 330 |
| select_features_by_iv | 162 | ks_2samp | 358 |
| scorecard_points | 198 | scorecard_ks | 403 |
| scorecard_score | 258 | logistic_inference | 436 |

**PREPX** (2)

| public name | kind | Python definition | note |
|---|---|---|---|
| MultiLabelBinarizer | NM | _prep_encode.py:951 | Prep kind 18 with a ragged label-sets input (SCHEMA_READER_SPEC.md:1167) |
| Scrublet | NM | _prep_stateless.py:1007 | a Prep kind 19 (SCHEMA_READER_SPEC.md:1167) |

**GRAPH** (17)

| public name | kind | Python definition | public name | kind | Python definition |
|---|---|---|---|---|---|
| PageRank | NM | _neighbors_pagerank.py:17 | fingerprint_kneighbors | FN | _neighbors_fingerprint.py:154 |
| connected_components | FN | _neighbors_components.py:13 | fingerprint_radius_neighbors_graph | FN | _neighbors_fingerprint.py:205 |
| Louvain | NM | _neighbors_community.py:21 | spatial_neighbors | FN | _neighbors_spatial.py:17 |
| Leiden | NM | _neighbors_community.py:145 | PhenoGraph | NM | _neighbors_phenograph.py:21 |
| shared_neighbors_graph | FN | _neighbors_snn.py:17 | spatial_autocorr | FN | _neighbors_spatial_stats.py:15 |
| PAGA | NM | _neighbors_paga.py:16 | ripley | FN | _neighbors_spatial_stats.py:132 |
| tanimoto_similarity | FN | _neighbors_fingerprint.py:21 | nhood_enrichment | FN | _neighbors_spatial_stats.py:239 |
| minmax_similarity | FN | _neighbors_fingerprint.py:72 | co_occurrence | FN | _neighbors_spatial_stats.py:320 |
| fingerprint_distances | FN | _neighbors_fingerprint.py:115 | | | |

**ANN** (7)

| public name | kind | Python definition |
|---|---|---|
| IVFPQIndex | NM | _ann_ivf_pq.py:13 |
| CagraIndex | NM | _ann_cagra.py:13 |
| IVFSQIndex | NM | _ann_ivf_sq.py:12 |
| IVFRaBitQIndex | NM | _ann_ivf_rabitq.py:12 |
| refine | FN | _ann_refine.py:13 |
| knn_graph | FN | _ann_knn_graph.py:20 |
| neighbors_graph | FN | _ann_knn_graph.py:99 |

**XCL** (3)

| public name | kind | Python definition |
|---|---|---|
| Harmony | NM | _cluster_harmony.py:11 |
| SelfOrganizingMap | NM | _cluster_flowsom.py:11 |
| FlowSOM | NM | _cluster_flowsom.py:173 |

**SPEC** (3)

| public name | kind | Python definition |
|---|---|---|
| DiffusionMap | NM | _spectral_impl.py:786 |
| manifold.diffusion_pseudotime | FN | _spectral_impl.py:956 |
| manifold.spectral_embedding | FN | _spectral_impl.py:727 |

**TSA** (11)

| public name | kind | Python definition | public name | kind | Python definition |
|---|---|---|---|---|---|
| ExponentialSmoothing | NM | _tsa_impl.py:429 | CrostonClassic | NM | _x_sequence_croston.py:123 |
| kpss_test | FN | _tsa_impl.py:170 | CrostonOptimized | NM | _x_sequence_croston.py:162 |
| select_d | FN | _tsa_impl.py:259 | CrostonSBA | NM | _x_sequence_croston.py:201 |
| AutoARIMA | NM | _x_sequence_autoarima.py:37 | GARCH | NM | _x_sequence_garch.py:22 |
| STL | NM | _x_sequence_stl.py:32 | ProphetForecaster | NM | _x_sequence_prophet.py:16 |
| VAR | NM | _x_sequence_var.py:69 | | | |

**TREEX** (5)

| public name | kind | Python definition | note |
|---|---|---|---|
| RandomTreesEmbedding | NM | _trees_embedding.py:22 | |
| ImportedTreeModel | NM | _trees_import.py:20 | an imported XGBoost / LightGBM model (predict-only) |
| TreeExplainer | META | _trees_explainers.py:61 | takes a FITTED model (`model`, :160) |
| KernelExplainer | META | _trees_explainers.py:247 | takes a fitted model and background data (:314) |
| PermutationExplainer | META | _trees_explainers.py:342 | as KernelExplainer (:402) |

**HOST** (5)

| public name | kind | Python definition | note |
|---|---|---|---|
| HostForest | NM | _forest_host.py:99 | a predict-only forest loaded from a file |
| HostGBDT | NM | _gbdt_host.py:44 | a predict-only GBDT loaded from a file |
| host_model | FN | _host_common.py:447 | loads a saved file into a host model |
| host_predict | FN | _host_common.py:478 | `host_predict(path, X)` |
| host_predict_proba | FN | _host_common.py:496 | |

**GPK** (6, CU: kernel values the GP estimators take as `kernel=`; c_refuse_unless_default today, gp.json:34, :152)

| public name | kind | Python definition | public name | kind | Python definition |
|---|---|---|---|---|---|
| ConstantKernel | CU | _gp_impl.py:170 | WhiteKernel | CU | _gp_impl.py:206 |
| Matern | CU | _gp_impl.py:284 | TanimotoKernel | CU | _gp_impl.py:329 |
| RBF | CU | _gp_impl.py:244 | MinMaxKernel | CU | _gp_impl.py:388 |

**GBDTX** (22; ensemble.py)

| public name | kind | line | public name | kind | line |
|---|---|---|---|---|---|
| ensemble.catboost_auto_learning_rate | FN | 289 | ensemble.SCORE_FUNCTION_NEWTON_L2 | CONST | 346 |
| ensemble.LOSSES | CONST | 144 | ensemble.SCORE_FUNCTION_NEWTON_COSINE | CONST | 347 |
| ensemble.MULTI_OUTPUT_LOSSES | CONST | 170 | ensemble.SCORE_FUNCTION_LOO_L2 | CONST | 348 |
| ensemble.MULTI_REGRESSION_LOSSES | CONST | 183 | ensemble.SCORE_FUNCTION_SAT_L2 | CONST | 349 |
| ensemble.BORDER_TYPES | CONST | 218 | ensemble.SCORE_FUNCTION_L2 | CONST | 350 |
| ensemble.BOOTSTRAP_TYPES | CONST | 224 | ensemble.SCORE_FUNCTIONS | CONST | 365 |
| ensemble.BOOSTING_TYPES | CONST | 250 | ensemble.GROW_POLICIES | CONST | 422 |
| ensemble.LEAF_ESTIMATION_GRADIENT | CONST | 330 | ensemble.NAN_MODES | CONST | 444 |
| ensemble.LEAF_ESTIMATION_NEWTON | CONST | 331 | ensemble.OD_TYPES | CONST | 453 |
| ensemble.LEAF_ESTIMATION_EXACT | CONST | 332 | | | |
| ensemble.LEAF_ESTIMATION_SIMPLE | CONST | 333 | | | |
| ensemble.SCORE_FUNCTION_SOLAR_L2 | CONST | 344 | | | |
| ensemble.SCORE_FUNCTION_COSINE | CONST | 345 | | | |

**HDBX** (3, FN; hdbscan.py): served in C as HDBSCAN member queries (section 2, M-HDB)

| public name | line |
|---|---|
| hdbscan.approximate_predict | hdbscan.py:314 |
| hdbscan.membership_vector | hdbscan.py:366 |
| hdbscan.all_points_membership_vectors | hdbscan.py:421 |

**NN** (82: autograd, layers, blocks, optimizers, schedulers, training primitives, the ONNX reader)

| public name | kind | Python definition | public name | kind | Python definition |
|---|---|---|---|---|---|
| SGD | NM | _training_impl.py:430 | Sequential | NM | _x_sequence_model.py:145 |
| Adam | NM | _training_impl.py:514 | UNet | NM | _x_sequence_unet.py:13 (a function that builds a Sequential: a model) |
| AdamW | NM | _training_impl.py:602 | LanguageModel | NM | _x_sequence_language_model.py:17 (as UNet) |
| RMSprop | NM | _x_sequence_optim.py:95 | SCVI | NM | _scvi.py:44 |
| Adagrad | NM | _x_sequence_optim.py:165 | Mamba1Block | NM | _mamba_impl.py:383 |
| Lion | NM | _x_sequence_optim.py:231 | Mamba2Block | NM | _mamba_impl.py:686 |
| Adafactor | NM | _x_sequence_optim.py:410 | Mamba3Block | NM | _mamba_impl.py:1055 |
| LAMB | NM | _x_sequence_optim.py:449 | TransformerBlock | NM | _transformer_impl.py:289 |
| Adamax | NM | _x_sequence_optim.py:292 | mamba.Mamba1DecodeSession | NM | _mamba_impl.py:560 |
| NAdam | NM | _x_sequence_optim.py:348 | mamba.Mamba2DecodeSession | NM | _mamba_impl.py:869 |
| StepLR | NM | _x_sequence_sched.py:60 | mamba.Mamba3DecodeSession | NM | _mamba_impl.py:1241 |
| ExponentialLR | NM | _x_sequence_sched.py:111 | transformer.TransformerDecodeSession | NM | _transformer_impl.py:774 |
| OneCycleLR | NM | _x_sequence_sched.py:157 | ops.Session | NM | ops.py:147 |
| training.ConstantLR | NM | _training_impl.py:913 | ops.Program | NM | ops.py:3850 |
| training.WarmupLinearLR | NM | _training_impl.py:956 | ops.BatchSource | NM | ops.py:4217 |
| training.WarmupCosineLR | NM | _training_impl.py:1004 | Mamba1State | CU | _mamba_impl.py:135 |
| training.Generator | NM | _training_impl.py:1122 | Mamba2State | CU | _mamba_impl.py:160 |
| Embedding | NM | embedding.py:39 | Mamba3State | CU | _mamba_impl.py:989 |
| LayerNorm | NM | _x_sequence_norm.py:141 | TransformerState | CU | _transformer_impl.py:195 |
| MoEBlock | NM | _x_sequence_moe.py:50 | import_model | FN | importers/_program.py:84 |
| Conv3d | NM | _x_sequence_layers.py:14 | clip_grad_norm_ | FN | _training_impl.py:650 |
| ConvTranspose2d | NM | _x_sequence_layers.py:59 | cross_entropy | FN | _training_impl.py:717 |
| ConvTranspose3d | NM | _x_sequence_layers.py:105 | layer_norm_forward | FN | _x_sequence_norm.py:51 |
| Upsample | NM | _x_sequence_layers.py:151 | layer_norm_backward | FN | _x_sequence_norm.py:95 |
| AFNO2D | NM | _x_sequence_layers.py:188 | training.numeric_mode_used | FN | _training_impl.py:778 |
| Conv2d | NM | _cnn_layers.py:31 | training.vendor_used | FN | _training_impl.py:795 |
| Conv1d | NM | _cnn_layers.py:173 | training.accumulate_grads | FN | _training_impl.py:1073 |
| MaxPool2d | NM | _cnn_layers.py:230 | training.accumulation_is_aligned | FN | _training_impl.py:1050 |
| AvgPool2d | NM | _cnn_layers.py:276 | training.embedding_forward | FN | _training_impl.py:1282 |
| MaxPool1d | NM | _cnn_layers.py:319 | training.embedding_backward | FN | _training_impl.py:1305 |
| AvgPool1d | NM | _cnn_layers.py:336 | training.rms_norm_forward | FN | _training_impl.py:1332 |
| BatchNorm2d | NM | _cnn_layers.py:377 | training.rms_norm_backward | FN | _training_impl.py:1357 |
| BatchNorm1d | NM | _cnn_layers.py:509 | training.linear_forward | FN | _training_impl.py:1427 |
| Dropout2d | NM | _cnn_layers.py:521 | training.linear_backward | FN | _training_impl.py:1454 |
| AdaptiveAvgPool2d | NM | _cnn_layers.py:630 | training.chunked_lm_head_loss | FN | _training_impl.py:1495 |
| AdaptiveMaxPool2d | NM | _cnn_layers.py:650 | training.mlp_inference_sessions | FN | _training_impl.py:1543 |
| BasicBlock | NM | _cnn_layers.py:672 | training.residual_dropout | FN | _residual_dropout_impl.py:6 |
| GCNConv | NM | _cnn_graph.py:19 | training.residual_dropout_backward | FN | _residual_dropout_impl.py:25 |
| SAGEConv | NM | _cnn_graph.py:116 | ops.gradcheck | FN | _gradcheck.py:30 |
| ops.GradcheckError | AO | _gradcheck.py:11 (an exception class: each language reports a refusal its own way; the core gives the text) | importers.supported_ops | FN | importers/__init__.py:21 |
| importers.UnsupportedModel | AO | importers/_graph.py:42 (an exception class, as GradcheckError) | importers.onnx.read | FN | importers/onnx.py:30 (audit: in no `__all__`; the user guide's public reader, docs-site/user_guide/autograd.md:513; entry autograd/import_reader_dispatch.mojo:58) |

**LM** (38: tokenizers, the byte language model, corpora, the Hugging Face model loaders)

| public name | kind | Python definition | note |
|---|---|---|---|
| BpeTokenizer | NM | tokenizer.py:127 | |
| GPT2Tokenizer | NM | __init__.py:632-635 | the deprecated name of BpeTokenizer (returned with a warning by tokenizer.__getattr__): open question Q15 |
| tokenizer.BpeVocabularyTrainer | NM | tokenizer.py:492 | |
| tokenizer.TrainedBpeVocabulary | NM | tokenizer.py:392 | |
| SmallByteLanguageModelTrainer | NM | _byte_lm_impl.py:211 | |
| LanguageModelTrainer | NM | language_model.py:39 | an alias of a trainer class |
| LanguageModelInference | NM | _byte_lm_host.py:82 | |
| ByteLanguageModelConfig | CU | _byte_lm_config.py:16 | |
| LanguageModelConfig | CU | language_model.py:38 | an alias of the config class |
| lm_corpus.prepare | FN | lm_corpus.py:151 | |
| lm_corpus.TokenizedCorpus | NM | lm_corpus.py:103 | |
| lm_corpus.TokenBatches | NM | lm_corpus.py:221 | |
| lm_corpus.require_vocabulary | FN | lm_corpus.py:320 | |
| lm_corpus.tokenizer_for | FN | lm_corpus.py:344 | |
| models.ParallelCausalLM | NM | models/parallel_causal_lm.py:90 | layers over several devices (worker processes today: pyout-w5-inventory.tsv row "models.ParallelCausalLM"); owner LM3 (audit: no lane named it) |
| models.CausalLM | NM | models/causal_lm.py:121 | |
| models.CausalLMState | CU | models/causal_lm.py:108 | |
| models.GenerationStream | NM | models/causal_lm.py:388 | |
| models.Checkpoint | NM | models/safetensors.py:128 | |
| models.FAMILIES | CONST | models/config.py:227 | audit: models/__init__.py:33 imports it from .config; _numeric_profile.py:144 is a different tuple of the same name |
| models.HFConfig | CU | models/config.py:76 | |
| models.ModelPlan | CU | models/config.py:111 | |
| models.PATTERNS | CONST | models/tokenizer.py:25 | |
| models.SafetensorsFile | NM | models/safetensors.py:86 | |
| models.Tokenizer | NM | models/tokenizer.py:71 | |
| models.UnsupportedModel | AO | models/config.py:72 | an exception class (audit: NOT importers.UnsupportedModel: models/__init__.py:33 imports its own from .config; two classes of one name) |
| models.catalog | FN | models/_catalog.py:23 | |
| models.plan_for | FN | models/config.py:247 | |
| models.verify_catalog_entry | FN | models/_catalog.py:28 | |
| models.config.POSITION_CEILING | CONST | models/config.py:48 | audit (step g) |
| models.config.INTERFACE_DEFAULTS | CONST | models/config.py:52 | audit (step g) |
| models.config.FIXED_TODAY | CONST | models/config.py:64 | audit (step g) |
| models.safetensors.DTYPES | CONST | models/safetensors.py:20 | audit (step g) |
| models.safetensors.INDEX_NAME | CONST | models/safetensors.py:28 | audit (step g) |
| models.safetensors.SINGLE_NAME | CONST | models/safetensors.py:29 | audit (step g) |
| models.safetensors.TensorInfo | CU | models/safetensors.py:32 | audit (step g): a tensor's record in a checkpoint |
| models.tokenizer.pattern_name | FN | models/tokenizer.py:33 | audit (step g) |
| models.tokenizer.pretokenize | FN | models/tokenizer.py:44 | audit (step g); Python-free bodies under tokenizer/, no typed entry (R) |

**PAR** (53: multi-GPU and mixed-vendor execution)

| public name | kind | line | public name | kind | line |
|---|---|---|---|---|---|
| DistributedIVFIndex | NM | parallel_ivf.py:40 | parallel_ensemble.fit_isolation_forest | FN | parallel_ensemble.py:113 |
| ParallelByteLanguageModelTrainer | NM | parallel_training.py:10 | parallel_ensemble.score_isolation_forest | FN | parallel_ensemble.py:135 |
| parallel_classical.fit_logistic | FN | parallel_classical.py:83 | parallel_ensemble.fit_ordered_rmse | FN | parallel_ensemble.py:156 |
| parallel_classical.fit_exponential_smoothing | FN | :105 | parallel_ensemble.fit_feature_freq | FN | parallel_ensemble.py:183 |
| parallel_classical.fit_gram_estimator | FN | :130 | parallel_ensemble.ParallelForestPredictor | NM | parallel_ensemble.py:209 |
| parallel_classical.fit_arima | FN | :154 | parallel_forecasting.predict_arima | FN | parallel_forecasting.py:27 |
| parallel_classical.fit_kmeans | FN | :185 | parallel_forecasting.forecast_arima | FN | parallel_forecasting.py:36 |
| parallel_classical.fit_coordinate_descent | FN | :207 | parallel_forecasting.predict_exponential_smoothing | FN | parallel_forecasting.py:41 |
| parallel_classical.fit_svm | FN | :229 | parallel_forecasting.forecast_exponential_smoothing | FN | parallel_forecasting.py:53 |
| parallel_classical.predict_svm | FN | :253 | parallel_gaussian_process.fit_gaussian_process_classifier | FN | parallel_gaussian_process.py:26 |
| parallel_classical.fit_gaussian_process | FN | :274 | parallel_gaussian_process.predict_gaussian_process_classifier | FN | parallel_gaussian_process.py:42 |
| parallel_classical.predict_gaussian_process | FN | :296 | parallel_graph.fit_graph | FN | parallel_graph.py:35 |
| parallel_classical.fit_dbscan | FN | :318 | parallel_graph.transform_umap | FN | parallel_graph.py:60 |
| parallel_classical.fit_gaussian_mixture | FN | :340 | parallel_neighbors.ParallelQueries | NM | parallel_neighbors.py:55 |
| parallel_classical.predict_gaussian_mixture | FN | :360 | parallel_neighbors_reference.ReferenceShardedNeighbors | NM | parallel_neighbors_reference.py:35 |
| parallel_classical.bootstrap | FN | :381 | parallel_preprocessing.fit_scaler | FN | parallel_preprocessing.py:39 |
| parallel_classical.permutation_test | FN | :403 | parallel_preprocessing.transform_scaler | FN | parallel_preprocessing.py:68 |
| parallel_classical.monte_carlo_integrate | FN | :424 | parallel_model_selection.cross_val_score | FN | parallel_model_selection.py:8 (added in 1.1 d) |
| parallel_classical.fit_hdbscan | FN | :445 | cross_vendor.ordered_fold | FN | cross_vendor.py:43 |
| parallel_classical.fit_cholesky | FN | :465 | cross_vendor.fold_pair | FN | cross_vendor.py:31 |
| parallel_classical.solve_cholesky | FN | :485 | cross_vendor.state_hash | FN | cross_vendor.py:55 |
| parallel_classical.fit_kernel_method | FN | :505 | cross_vendor.Coordinator | NM | cross_vendor.py:89 |
| parallel_classical.apply_kernel_method | FN | :529 | cross_vendor.Worker | NM | cross_vendor.py:139 |
| parallel_classical.transform_rbf_sampler | FN | :549 | cross_vendor.CrossVendorMismatch | AO | cross_vendor.py:14 (an exception class) |
| parallel_ensemble.fit_boosting | FN | parallel_ensemble.py:52 | cross_vendor.PROTOCOL | CONST | cross_vendor.py:9 |
| parallel_ensemble.fit_forest | FN | parallel_ensemble.py:78 | cross_vendor.BatchFeed | CU | cross_vendor.py:116 |
| | | | cross_vendor.LearningRateTable | CU | cross_vendor.py:129 |

**RUN** (16: runtime configuration and verification)

| public name | kind | Python definition | note |
|---|---|---|---|
| numeric_mode | FN | __init__.py:662 (bound from _native_backend_public) | C: `mojolearn_core_column` answers the loaded library's mode (capi/mojolearn_core.h:378) |
| set_numeric_mode | AO | __init__.py:67, rebound :662-663 | sets the Python process default; a C caller chooses the library of a mode (capi/mojolearn_core.h:65-79) and an adapter of a language keeps its own default: Q8 |
| numeric_profile | FN | __init__.py:89 | the process inference profile of the transformer models (_numeric_profile.py:1-40); C: none |
| set_numeric_profile | FN | __init__.py:90 | as numeric_profile |
| numeric_profiles | FN | __init__.py:91 | the registered rows |
| numeric_profile_measured | FN | __init__.py:92 | |
| vendor | FN | __init__.py:662 | C: `mojolearn_core_column`'s vendor |
| gpu_arch | FN | __init__.py:662 | C: none (the library's column is fixed at its build) |
| gpu_arch_how | FN | __init__.py:662 | C: none |
| runtime_report | FN | __init__.py:662 (_native_backend_public.py:34) | C: none |
| digest | FN | _mode.py:676 | C: `mojolearn_member_digest` (capi/mojolearn_core.h:412) for member states only, and not yet the same fields as `digest_` (audit-wire-RESULT.md 4a, owed O2) |
| check | AO | _verify_check.py:24 | verification tooling (AGENTS.md:275-293): Python by rule |
| recipe | AO | _verify_recipe.py:393 | verification tooling |
| Array | AO | _array.py:175 | the Python array type every method returns; each language has its own arrays |
| exceptions.NotFittedError | AO | exceptions.py:10 | an exception class; C gives the refusal text with its class word |
| __version__ | CONST | __init__.py:30 (from _version) | C: needs a version query (W1) |

**MOD** (53: the namespaces; each adapter lays out its own, so none needs a C form)

| module | file | module | file | module | file |
|---|---|---|---|---|---|
| parallel_classical | parallel_classical.py:1 | linalg | linalg.py:1 | statespace | statespace.py:1 |
| parallel_ensemble | parallel_ensemble.py:1 | lowbit | lowbit.py:1 | seqmc | seqmc.py:1 |
| parallel_forecasting | parallel_forecasting.py:1 | models | models/__init__.py:1 | signal | _signal_api.py (mapped at __init__.py:375) |
| parallel_gaussian_process | parallel_gaussian_process.py:1 | mamba | mamba.py:1 | astro | astro.py:1 |
| parallel_graph | parallel_graph.py:1 | manifold | manifold.py:1 | mcrisk | mcrisk.py:1 |
| parallel_ivf | parallel_ivf.py:1 | metrics | metrics.py:1 | optimize | optimize.py:1 |
| parallel_model_selection | parallel_model_selection.py:1 | neural_network | neural_network.py:1 | portfolio | portfolio.py:1 |
| parallel_neighbors | parallel_neighbors.py:1 | language_model | language_model.py:1 | survx | survx.py:1 |
| parallel_neighbors_reference | parallel_neighbors_reference.py:1 | ops | ops.py:1 | mixedmodels | mixedmodels.py:1 |
| parallel_preprocessing | parallel_preprocessing.py:1 | importers | importers/__init__.py:1 | causal | causal.py:1 |
| model_selection | model_selection.py:1 | tokenizer | tokenizer.py:1 | conformal | conformal.py:1 |
| preprocessing | preprocessing.py:1 | transformer | transformer.py:1 | bayes | bayes.py:1 |
| embedding | embedding.py:1 | training | training.py:1 | pharmadev | pharmadev.py:1 |
| kernel_methods | kernel_methods.py:1 | umap | umap.py:1 | chem | chem.py:1 |
| mixture | mixture.py:1 | fft | fft.py:1 | pde | pde.py:1 |
| hdbscan | hdbscan.py:1 | image | image.py:1 | medimg | medimg.py:1 |
| resample | resample.py:1 | pharmacometrics | pharmacometrics.py:1 | neuralops | neuralops.py:1 |
| lm_corpus | lm_corpus.py:1 | svm | svm.py:1 | | |

### 1.7 Check of the counts

Rows per section: 1.4 158; 1.6 META-E 16, MET 69, MSEL 30, STATS 10, SURV 10, SURVX 8, CAUSAL 17, CONF 14, BAYES 13,
SEQMC 9, SS 5, MIXED 14, GEO 7, CHEM 7, MCRISK 25, PORT 5, OPT 7, PDE 7, PHD 4, PMX 7, ASTRO 32, IMG 7, MEDIMG 21,
SIGNAL 28, FFT 22, NOPS 16, RESAMPLE 12, RAND 3, LINALG 44, DECOMPFN 7, PREPFN 8, SCORECARD 10, PREPX 2, GRAPH 17,
ANN 7, XCL 3, SPEC 3, TSA 11, TREEX 5, HOST 5, GPK 6, GBDTX 22, HDBX 3, NN 82, LM 38, PAR 53, RUN 16, MOD 53 = 820;
158 + 820 = 978 (audit: the kind cells of the table recounted: MS 143, MP 15, META 28, FN 459, NM 147, CU 75,
CONST 49, AO 9, MOD 53). Functions by module (section 4 uses it): metrics 69, astro 28, signal 26, parallel_* 39 +
cross_vendor 3, medimg 21, mcrisk 20, linalg 18 + linalg_fast 6 + lowbit 8 + matmul 1, fft 18, neuralops 16,
training 14, model_selection 11 + cross_val_score 1, conformal 10, scorecard 10, causal 9, prep functions 8, stats 8,
survival 8, graph 12, decomposition functions 7, image 7, pde 7, runtime 10, chem 6, pharmacometrics 6, resample 5,
neural top-level 5 (import_model, clip_grad_norm_, cross_entropy, layer_norm_forward / _backward), bayes 4,
pharmadev 4, portfolio 4, ann 3, hdbscan 3, host 3, lm_corpus 3, models 3 + models.tokenizer 2, optimize 3,
geostat 2, manifold 2, tsa 2, ensemble 1, ops 1, importers 1 + importers.onnx 1 = 459.

---------------------------------------------------------------------------------------------------------------------

## 2. THE MEMBER ESTIMATORS: WHAT C STILL REFUSES

From the schema files at 77389f4a07 (rg `"c_pending"`, `"c_refused"`, `"c_refuse_unless_default"`, `"aux"` over
core/schema/*.json): **77 c_pending marks** (15 estimators, 36 methods, 26 attributes), **38 refused values**, **9
array parameters lent as an auxiliary buffer** (2 of them also among the 38). The same numbers as
audit-wire-RESULT.md section 5 after AUDIT-CFIX. Sizes: **S** schema / reader only; **M** member work in its own
files; **L** its own lane. The lane column names the lane of section 7 (audit: it named M1 ... M10, R1, codes
section 7 does not define; every row now names its section 7 lane).

### 2.1 Estimators (15)

| estimator (schema:line) | why C refuses it | owed work | size | lane |
|---|---|---|---|---|
| GradientBoosting gbdt.json:14, GradientBoostingClassifier :97, GradientBoostingRegressor :172, OrderedRMSE :242, ExperimentalTwoLevelFeatureFreq :270 | the cross-parameter validator `gbdt_store`, the packer `gbdt_config_words` and the parameter aliases (bindings/mojolearn/_boosting_param_names.py) live in the Python door; OrderedRMSE's fit needs its row permutation; GBDT is routed on the CPU column only (capi/mojolearn_core.h:258-261) | the GBDT validator pass of SCHEMA_READER_SPEC.md:1170-1174 (afam1-c-gbdt-rules.md: 36 rule groups, 23 tables) as a core hook (C16) and finish (C18); `permutation` as a fit input; the GPU route row (gbdt/gbdt_gpu_native_entry.mojo:391) | L | M-GBDT |
| HDBSCAN hdbscan.json:9 | the member fit writes labels_, core_distances_, probabilities_ into three caller buffers named by fit words; approximate_predict needs a query on the state | the member keeps the three as blocks (EXPORT by name) and serves `approximate_predict`, `membership_vector`, `all_points_membership_vectors` as queries (hdbscan/native_query_host.mojo:65) | M | M-HDB |
| RadiusNeighbors neighbors.json:479, RadiusNeighborsClassifier :602, RadiusNeighborsRegressor :778 | NEW word 2 is the metric input check (-1 for this class); radius / metric / p are not member words; the vote runs on the Python door's route; `radius_neighbors` outputs are ragged | the staged radius fit and the member's vote kinds (core/neighbors_member.mojo:885, :1441, :2119 per SCHEMA_READER_SPEC.md:1161); a ragged output form (section 2.6) | L | M-NBR |
| IVFIndex neighbors.json:942 | fit option words (n_lists, metric, iterations, seed), a two-output search, a GPU-only fit | the fit options (C21), the search as a two-output method (section 2.6), devices ["gpu"] (C35) | L | M-NBR |
| TargetEncoder prep.json:847 | its fit is two member calls (the categories, then the target program with folds) | a staged two-call fit inside the member | M | M-PREP |
| LabelEncoder prep.json:1241, LabelBinarizer :1271 | Prep kind 18 takes its per-call mode in `call.value`, its WORDS outputs live in an EncProgram arena no C entry carries, and the fit is y-only (audit-wire-RESULT.md 4b, owed O4) | the mode as an option word; the arena as a member-owned block; the y-only fit (MOJOLEARN_INPUT_NO_X, C32) | M | M-PREP |
| LabelPropagation xneighbors.json:574, LabelSpreading :639 | the unlabeled -1 in y: the core's label encoding passes no -1 code; NEW word 13; 14 words against 8 | member_labels keeps -1 (C43 `unlabeled`), the marker as a fit option, words 5 / 12 | M | M-XNB |

### 2.2 Methods (36)

| method (schema:line) | why | owed work | size | lane |
|---|---|---|---|---|
| LocalOutlierFactor.fit_predict, .predict xneighbors.json:177, :178 | refused unconditionally: the grammar has no "available when" by parameter (novelty) | grammar C45 `available_when` (a cond on a method) and the reader's refusal in the method's words | S | R1 (reader), M-XNB (the marks in xneighbors.json) |
| NearestNeighbors / KNeighborsClassifier / KNeighborsRegressor .kneighbors neighbors.json:158, :314, :470 | two outputs (distances, indices) | the multi-output call (section 2.6) and the member's two outputs | M | M-NBR |
| IVFIndex.search neighbors.json:1076 | two outputs | as kneighbors | M | M-NBR |
| SVC.predict_log_proba kernel_svm.json:197 | the per-call words combine log mode, ovo and ties | the member reads its query 4 (svm/kernel_svm_member.mojo:226) | S | M-SVM |
| GaussianProcessRegressor.predict_cov, .sample_y, .log_marginal_likelihood gp.json:108-110; GaussianProcessClassifier.latent_mean_and_variance, .log_marginal_likelihood gp.json:229-230 | a second output, method keywords (n_samples, random_state, theta), no X | method keywords on the call (section 2.6), multi-output, X-less calls | M | M-GP |
| GaussianMixture.bic, .aic, .sample mixture.json:222-224 | score words 1 / 2 under one query; sample's n_samples and its second output | separate queries for bic / aic; sample's keywords and two outputs | M | M-MIX |
| KernelDensity.sample density.json:172 | n_samples and random_state, no X | method keywords, X-less call | S | M-MIX |
| ARIMA.forecast, .predict forecast.json:31, :32 | scalar arguments (steps; start, end) and an optional exog (SCHEMA_READER_SPEC.md Q4) | method keywords carry the scalars (section 2.6); the member's MEMBER_PREDICT_SPAN form | M | M-FCST |
| predict(h) of AutoTheta, Theta, OptimizedTheta, DynamicTheta, DynamicOptimizedTheta, ETS, DampedETS forecast_seq.json:30, :61, :92, :123, :154, :185, :214 | the scalar h, no X | method keywords, X-less call | M | M-FCST |
| partial_fit of GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB naive_bayes.json:53, :122, :201, :275, :358 | `classes=` has no C form | MOJOLEARN_INPUT_CLASSES (ABI 8) carried by the call: the member keeps the class table from the first call | M | M-NB |
| MLPClassifier.partial_fit mlp.json:864; LSTMClassifier, GRUClassifier, RNNClassifier .partial_fit sequence.json:118, :246, :374 | `classes=` (and positional arrays P25) | as NB | M | M-MLPSEQ |
| MiniBatchKMeans.partial_fit xcluster.json:177 | the stream state and nine step words | the core keeps the stream state in the member | M | M-XCL |
| LatentDirichletAllocation.partial_fit xdecomp.json:997 | 19 per-call words from the fitted state | the member reads them itself | M | M-XDEC |

### 2.3 Attributes (26)

| attribute (schema:line) | why | owed work | size | lane |
|---|---|---|---|---|
| UMAP input_copied_ manifold.json:148 | a Python door record (whether the door copied X) | answered by the core as a constant False on the C path (C26 constant) | S | M-MANI |
| UMAP graph_ manifold.json:149 | a CSR tuple of three arrays | the list / tuple attribute form (section 2.6) | M | M-MANI |
| HDBSCAN labels_, core_distances_, probabilities_ hdbscan.json:178-180 | fit output buffers | with HDBSCAN (2.1) | M | M-HDB |
| LogisticRegressionCV Cs_ xlinear.json:487 | derived from the schema words 7.. | core/xlinear_schema.mojo `xlinear_cs_grid` as an attribute hook | S | M-XNB |
| MLPRegressor / MLPClassifier coefs_, intercepts_, n_layers_, out_activation_ mlp.json:436-439, :876-879 | lists of per-layer arrays; a name | list attribute form; text attribute form | M | M-MLPSEQ |
| CategoricalNB category_count_, feature_log_prob_ naive_bayes.json:369-370 | lists of per-feature arrays | list attribute form | M | M-NB |
| GaussianProcessClassifier log_marginal_likelihood_value_ gp.json:237 | a mean over a block column | an attribute hook | S | M-GP |
| model_ of AutoTheta, Theta, OptimizedTheta, DynamicTheta, DynamicOptimizedTheta forecast_seq.json:34, :65, :96, :127, :158 | names (STM, OTM, DSTM, DOTM) per series | text attribute form | S | M-FCST |
| fit_loop_ of NMF, FastICA, FactorAnalysis, AlternatingLeastSquares xdecomp.json:148, :338, :402, :1343 | a tuple (iterations, milliseconds) measured by the Python door | the member measures and exports it, as cfix-g did for MLP / CNN / sequence (sequence/fit_loop_words.mojo) | S | M-XDEC |

Not marked in the schema but owed (audit-wire-RESULT.md section 5, 4a, F11): every shape attribute of an IMPORTED
state of the kept-shape families (O3, S1; where the shape is kept, and whether a member file must change, is not
established: S1 names any member edit in its RESULT and W1 makes it); UMAP fit with a categorical target
(core/manifold_member.mojo `_target`: the C door does not code y, M-MANI); FastICA `fun_args={'alpha': a}` (a dict,
xdecomp.json word 5 fixed, M-XDEC); Gaussian / Sparse random projection `inverse_transform` without
`compute_inverse_components` (refused on Python and C; scikit-learn computes the pseudo-inverse: a gap against the
reference on both adapters, M-XDEC); the C digest is not `digest_` (O2, M-DIGEST).

### 2.4 Refused values (38)

| parameter (schema:line) | value refused on C | owed work | size | lane |
|---|---|---|---|---|
| DecisionTreeClassifier / DecisionTreeRegressor splitter tree.json:139, :618 | 'random' | the random-splitter kind on the C route | M | M-TREES |
| class_weight of DecisionTreeClassifier tree.json:255, RandomForestClassifier forest.json:256, ExtraTreesClassifier extra_trees.json:205 | 'balanced' | the weights in core (core/class_weight_plan.mojo `class_weight_rows_plan`, already used by the META member: core/ensemble_member.mojo:260) | S | M-TREES |
| SVC / SVR kernel kernel_svm.json:31, :238 | 'tanimoto', 'minmax' | the fingerprint kernels on the member route | M | M-SVM |
| NMF init xdecomp.json:99 | 'custom' (W, H given to fit) | W and H as fit keyword arrays (ABI 6 keywords, ARRAY kind) | M | M-XDEC |
| UMAP metric manifold.json:76 | 'precomputed' (a sparse graph as X) | a sparse X input form (section 2.6) | M | M-MANI |
| GaussianMixture n_init mixture.json:27, warm_start :37, covariance_type :48, init_params :67 | n_init != 1, True, not 'full', 'k-means++' / 'random_from_data' | the option route as a member kind | M | M-MIX |
| GaussianProcessRegressor / Classifier kernel gp.json:34, :152 | any kernel object | a kernel value (the six GPK classes as SPEC estimators passed as ESTIMATOR values: 3.3, 5.1 "SPEC values") | L | M-GP |
| output of LSTM / GRU / RNN Regressor and Classifier sequence.json:19, :82, :147, :210, :275, :338 | 'sequence' | a rank-3 output | M | M-MLPSEQ |
| optimizer_options sequence.json:48, :111, :176, :239, :304, :367 | anything but None | a dict value (C5 DICT exists) read by the member | M | M-MLPSEQ |
| lr_schedule sequence.json:49, :112, :177, :240, :305, :368 | a schedule object | a schedule value (StepLR, ExponentialLR, OneCycleLR, ConstantLR, WarmupLinearLR, WarmupCosineLR as specification values: section 5) | M | NN2 (wave 2: the schedule SPEC values are NN2's; it owns sequence/sequence_member.mojo and sequence.json for this item in wave 2) |
| class_weight of LSTMClassifier, GRUClassifier, RNNClassifier sequence.json:96, :224, :352 | anything but None | as the trees | S | M-MLPSEQ |
| SVGP inducing_points xneighbors.json:801 | an array | the aux slot (2.5) | S | M-XNB |
| MeanShift seeds xcluster.json:374 | an array | the aux slot (2.5) | S | M-XCL |

### 2.5 Array parameters lent as an auxiliary buffer (9)

MiniBatchKMeans init=<array> xcluster.json:34, MeanShift seeds :374, AffinityPropagation preference=<array> :728,
BayesianGaussianMixture mean_prior :902, covariance_prior :913, GaussianMixture weights_init mixture.json:167,
means_init :178, precisions_init :188, SVGP inducing_points xneighbors.json:801. Refused at construction by
core/member_host_door.mojo:1054-1056 ("reads as an auxiliary buffer, which the C path does not lend yet"). Owed: the
named state keeps the array (a copy owned by the state, made once at construction) and lends it in the MemberCall aux
slot at FIT (the slot the Python door fills). One function in core/member_host_door.mojo (`_fit_steps` :368) plus each
member's check that the aux slot is filled. Size M: the lending in R1; the members' checks in M-XCL (MiniBatchKMeans,
MeanShift, AffinityPropagation, BayesianGaussianMixture), M-MIX (GaussianMixture) and M-XNB (SVGP).

### 2.6 The call forms these need (they belong to ABI 9, section 7 W1; specified here so member lanes write against them)

| form | today | ABI 9 |
|---|---|---|
| method keywords on a call (return_std, h, steps, start, end, n_samples, random_state, theta, query params) | fit has keywords (capi/mojolearn_core.h:436-438); call has none (:456-461) | `mojolearn_member_call_named` = mojolearn_member_call plus `n_keywords, keywords, kinds, numbers, integers, texts, tuples, handles` (as member_fit), checked by the schema's method `params` (C24); scalars travel as INT / FLOAT values, never as fake X |
| several outputs (kneighbors, search, predict(return_std=True), sample) | one dst (:460) | `n_dst, dsts, dst_rows, dst_cols, dst_dtypes` arrays on mojolearn_member_call_named; `mojolearn_estimator_method` gains `*n_outputs`, and `mojolearn_estimator_method_output(estimator, method, k, name_buf, cap, *dtype, *rank)` describes output k |
| X-less calls (sample, log_marginal_likelihood, predict(h)) | MOJOLEARN_INPUT_NO_X is fit-only (:345) | NO_X allowed on any method; x NULL, rows from the keywords |
| ragged outputs (radius_neighbors, graph_ CSR) | none | a RESULT handle: the core owns the arrays; `mojolearn_result_get(result, name, ...)` copies one out (the shape is known only after the call); `mojolearn_result_free` |
| list / tuple / text attributes (coefs_, category_count_, graph_, model_) | rank 0-2 numeric only (:574-587) | `mojolearn_estimator_attribute_info` answers `*items` (-1: not a list); `mojolearn_estimator_attribute_item(estimator, state, attribute, item, dst, ...)`; MOJOLEARN_DTYPE_TEXT 5: UTF-8 values separated by NUL |
| sparse X (UMAP precomputed, a CSR input anywhere scikit-learn takes one) | dense only | a CSR triple (indptr, indices, data) as X with MOJOLEARN_INPUT_SPARSE; members that take it say so in the manifest |
| rank-3 output (sequence output='sequence') | rank 3 input only (MOJOLEARN_X_STEPS) | an output's rank 3 as (rows, steps * cols) with the steps in `mojolearn_member_outputs` |

---------------------------------------------------------------------------------------------------------------------

## 3. META-ESTIMATORS

### 3.1 What exists (28 META names; 44 functions that take estimators)

| what | file:line |
|---|---|
| ONE member family, ENSEMBLE (39), with 17 kinds: vote 0 / 1, stack 2 / 3, OVR 4, calibrated 5, bagging 6 / 7, AdaBoost 8 / 9, search 10 / 11, multi-output 12 / 13, RFE 14 / 15, IterativeImputer 16 | core/ensemble_member.mojo:314-343; entry `ensemble_member_v2` :6877 |
| a META state OWNS its nested states; each nested member is an ordinary member of any family (a nested META included), with its own `MemberPlan`; NEW copies the nested plans into the state | core/ensemble_member.mojo:11-21 |
| the nested plans cannot travel as Float64 words, so the Python UNPACK MINTS them into the process-wide META PLAN STORE and passes the store handle as NEW word 1 | core/ensemble_member.mojo:14-28; `meta_plan_mint` :662, `meta_plan_mint_with` :671 |
| what else the store holds, each filled by the Python door from the images it loaded: split specs, the metric routes, the metric kernels, the search's label table and its cluster-metric entry, the RFE rounds' program plan and its hops | `meta_plan_split` :718, `meta_plan_metric` :733, `meta_plan_metric_other` :746, `meta_plan_metric_kernels` :761, `meta_plan_search_labels` :780, `meta_plan_search_x_refusal` :797, `meta_plan_rfe` :815, `meta_plan_leaf_importances` :839 |
| glue read from a Python-published table: the trees glue entry is resolved by name from the x_trees image the Python package published (`xt_ref`), the note of lane CFIX-C | core/ensemble_member.mojo:1746, :1828 (`slot[].glue = xt_ref(TreesEntryKey(...))`); xtrees/glue_calls.mojo:58 |
| the bodies, Python-free: the search run, the RFE rounds, the IterativeImputer run, the member sets | core/msel_search_run.mojo:1-30, core/prep_select_run.mojo (`rfe_fit_run`), core/meta_iterimp_run.mojo, core/member_set_run.mojo |
| the admission, in Python only: per kind, the words read from the Python objects | bindings/member_ensemble_boundary_door.mojo (7,077 lines): `ensemble_member_admit` :615, `_admit_one` :811, `_admit_nested` :410, `_admit_unit` :2044, `_admit_ada` :2700, `_search_prepare` :3066, `_search_candidates` :3048, `_scoring_many` :3104; RFE bindings/member_rfe_boundary_door.mojo; IterativeImputer bindings/prep_iterimp_native_door.mojo |
| a nested estimator the native member cannot serve makes the admission answer False and the Python meta-estimator runs its own door path ("the caller takes its own path") | bindings/member_ensemble_boundary_door.mojo:410-492 (`_admit_nested` returns False), core/ensemble_member.mojo:52-55 |
| SEARCH (40) and PIPELINE (41): placeholders, no member entry | bindings/member_search_boundary_door.mojo:16-32, bindings/member_pipeline_boundary_door.mojo:1-32; core/member_families.mojo:73-74 |
| no public Pipeline, ColumnTransformer, FeatureUnion, TransformedTargetRegressor, OneVsOneClassifier, ClassifierChain or SelfTrainingClassifier class | rg `class (Pipeline|ColumnTransformer|...)` over bindings/mojolearn: no match |
| the C library routes no ENSEMBLE / SEARCH / PIPELINE family | capi/mojolearn_core.h:258-261; cfix-shared-RESULT.md row 7b |

### 3.2 What C lacks, item by item

1. A way to NAME a nested estimator in the C ABI (3.3).
2. A Python-free ADMISSION: the kind words, the nested plans and the plan-store fields built from the schema's finals
   instead of Python objects (new core/meta_admit.mojo; 3.5).
3. The ENSEMBLE ROUTE ROW naming every glue entry from the library's compiled-in tables (3.4), and the two `xt_ref`
   reads replaced by the plan's glue (as lane CFIX-C did for DART: gbdt/dart_member.mojo `_fit` passes
   `route.second`, cfix-c-RESULT.md:14).
4. No second path in C: every configuration the Python surface accepts is SERVED by the member or REFUSED in the
   Python class's words. Which configurations fall back to the Python door today is NOT established by reading (it
   needs a run that logs each `_admit_nested` False); the META lanes' first item is that list.
5. Schemas: core/schema/ensemble.json (the 16 Ensemble META classes) with the grammar of 3.3.

### 3.3 How a C caller names a nested estimator: a STATE HANDLE (chosen)

| | a state handle (chosen) | a nested (name, params) tree |
|---|---|---|
| scikit-learn's meaning | the meta-estimator holds estimator OBJECTS and clones them at fit; every language adapter already holds each estimator as a handle | the adapter must serialize each object into a tree |
| prefit models (CalibratedClassifierCV's base fitted beforehand, the conformal estimators' `prefit=True` (_conformal_estimators.py:112), TreeExplainer / KernelExplainer of a FITTED model) | a fitted handle carries its fitted state | a tree cannot carry fitted state |
| validation | the handle was made by `mojolearn_estimator_new_named`: its construct-stage checks already ran, and its given (key, value) pairs are kept (the named record, capi/capi_named.mojo:46 `capi_named_put`; the schema record core/member_schema_state.mojo:111) | every nested value is re-read and re-checked, recursively |
| nested META (a Stacking inside a search, RFE over a search: the Python work-list, :431-453) | a META handle is one more handle: no recursion in the ABI | a recursive encoding in flat C arrays (parent indices) |
| the ABI | one value kind, one int64 vector argument | a recursive value grammar in every adapter |
| `estimator__C` in a search grid, set_params | the core clones the record with overrides | the same, in the tree |

Rules of the handle form:
- The META CLONES the nested handle's unfitted specification (family, kind, finals) when it is constructed; the
  caller may free its handle at once. A parameter whose schema says `"fitted": "prefit"` (or a cond such as
  `cv == 'prefit'`) COPIES the fitted blocks instead (EXPORT by index into a new state of the same library, IMPORT
  DONE), once per construction: never per call (Care).
- A handle of another library (another column or mode) is not in this library's state table: refused by the
  generation check (core/member_state_table.mojo:117 `member_state_at`) in its words, never read.
- The META's route is the library's column and mode; each nested clone is minted by the same library's route
  (core/member_route_resolve.mojo), so a nested estimator runs where its META runs; the nested handle's own `device`
  / `numeric_mode` were already admitted at its construction against this library (capi/mojolearn_core.h:72-79).
  The kind of each nested member is its schema estimator's kind; its capability mask is asked once at construction
  (as the door does, bindings/member_ensemble_boundary_door.mojo:484).

The ABI change (ABI 9, one bump with section 2.6 and section 4):

```
#define MOJOLEARN_VALUE_ESTIMATOR 8        /* integers[i]: a state handle of this library (0 is refused; None is NONE) */
#define MOJOLEARN_VALUE_ESTIMATOR_LIST 9   /* integers[i]: n; handles[i]: n handles (int64; -1 'drop', -2 'passthrough');
                                              texts[i]: the n names joined by "\x1f", NULL for an unnamed list */
/* handles: a new argument after `tuples` of mojolearn_estimator_new_named, mojolearn_member_fit (keywords),
   mojolearn_member_call_named and mojolearn_function_call: const int64_t *const *handles (NULL when no value
   needs it). A handle is 64 bits ((generation << 32) | (slot + 1), core/member_state_table.mojo:11), so it
   cannot travel in `numbers` or `tuples` (doubles). */
int64_t mojolearn_estimator_set_params(int64_t state, int64_t n, const char *const *keys, const int64_t *kinds,
        const double *numbers, const int64_t *integers, const char *const *texts, const double *const *tuples,
        const int64_t *const *handles);    /* scikit-learn's set_params, `a__b` keys reach a nested estimator */
int64_t mojolearn_estimator_get_param(int64_t state, const char *key, int64_t *kind, double *number,
        int64_t *integer, char *text_buf, int64_t text_cap, int64_t *handle);   /* get_params, one key */
int64_t mojolearn_estimator_grid(int64_t state, int64_t grid, const char *key, int64_t n, const int64_t *kinds,
        const double *numbers, const int64_t *integers, const char *const *texts, const double *const *tuples,
        const int64_t *handles);           /* one entry of param_grid / param_distributions: `grid` is the
                                              dict's index in a list of dicts; n candidate values of `key` */
```

`param_grid` is flat by construction: the adapter calls `mojolearn_estimator_grid` once per (dict, key) before the
fit; the core expands the candidates in scikit-learn's ParameterGrid order (core/msel_parameter_grid_run.mojo) and
checks each candidate through the nested schema (the search's construct-stage refusal is then raised by the grid
call). `param_distributions` values that are scipy.stats distributions have no C form: whether Mojolearn accepts them
today was not established by reading (Q6).

The schema grammar addition (READER and GEN, C46-C51 of section 7 R1 / R2, one number per row below in order;
SCHEMA_READER_SPEC.md defines C1-C44 and C45 is `available_when` of 2.2: audit, this line said C45-C50):

| key | value | meaning |
|---|---|---|
| `"type": "estimator"` | with `roles` (list of role words), `needs` (capability names: predict_proba, decision_function, sample_weight, ...), `default_estimator` ({"name", "params"} used for None), `fitted` ("clone" default / "prefit") and `prefit_when` (a cond) | an ESTIMATOR value; refusals by role / need in the Python class's words |
| `"type": "estimator_list"` | `named` (bool), `allow` (["drop", "passthrough"]), `roles`, `needs` | an ESTIMATOR_LIST value |
| `"type": "param_grid"` | `distributions` (bool) | filled by `mojolearn_estimator_grid`; given in new_named it is refused with the text "pass param_grid through mojolearn_estimator_grid" |
| `"type": "scorer"` | `multi` (bool) | TEXT (a name of get_scorer_names), a NUMBERS-free list of names (multi-metric), a DICT of name -> name, or ESTIMATOR (a `make_scorer` specification handle: metric name, response_method, greater_is_better, keywords; audit: make_scorer takes only Mojolearn's metrics, model_selection.py:1247-1248); a callable is refused (the core makes no call into a language: AGENTS.md:214-216) |
| `"type": "cv"` | | INT, NONE, ESTIMATOR (a splitter handle: the 15 splitter classes become schema estimators of a new SPLIT family with the method `split`), or explicit folds through `mojolearn_estimator_folds(state, k, train, n_train, test, n_test)` |
| `"type": "program"` | | a captured ops program (section 5.3): TEXT path or a PROGRAM handle |

Generator and adapter consequences: the manifest gains the value kinds and per-param `roles` / `needs`; each
template maps the language's estimator object to its handle (R: the external pointer's handle; Rust / C++: the
owning wrapper's handle; Julia / Go: the struct's handle field) and a list of (name, estimator) pairs to an
ESTIMATOR_LIST; `clone` / `get_params` / `set_params` of every language are the two new calls; a grid is a loop of
`mojolearn_estimator_grid` calls in the adapter's `__init__`-equivalent.

### 3.4 The ENSEMBLE route row (no Python-published table)

New file core/member_route_rows_meta.mojo, `meta_route_serves(family)` / `meta_route(family, device, mode, vendor)`
with the pass 2 signature (fam2-common.md:58-63), naming per column the entries the store fields need:

| store field (core/ensemble_member.mojo) | CPU column | GPU column |
|---|---|---|
| trees glue (:1746, :1828 `xt_ref`) | xtrees/glue_runs.mojo:2116 `x_trees_glue_v1` (as `route.second`) | the same entry of the GPU image (its device name: not established) |
| metric route `meta_plan_metric` :733 | x_metrics/descriptor_host.mojo:15 `metrics_program_host_v1` | x_metrics/descriptor_device.mojo:19 `metrics_program_device_v1` |
| search labels' cluster entry :780 | metrics/host/cluster_entry_host.mojo:189 | metrics/cluster_entry_device.mojo:248 |
| RFE program plan :815 | the Prep member's x_prep transport x_prep/transport_host.mojo:18 | x_prep/transport_device.mojo:67 |
| splits :718 | core/msel_helpers_host.mojo:294 | core/msel_helpers_device.mojo:498 |
| nested plans | `member_route(nested family, device, mode, vendor)` for each nested clone (core/member_route_resolve.mojo) | the same |

### 3.5 The admission without Python (new core/meta_admit.mojo), per kind

Each row reproduces, from the schema finals and the nested handles, what the Python function in the last column reads
from Python objects; the words and their order are that function's (the member decodes them unchanged).

| kind | words (core/ensemble_member.mojo) | Python admission it replaces (bindings/member_ensemble_boundary_door.mojo) |
|---|---|---|
| vote 0 / 1, stack 2 / 3 | NEW words :23-28; vote weights, stack kinds, nested masks in the store | `_admit_one` :811, `_stack_method` :297, `_meta_children` :565, `_admit_outputs` :751 |
| OVR 4 | `META_OVR_*` :367-368 | `_admit_unit` :2044 |
| calibrated 5 | `META_CAL_*` :376-380 | `_admit_unit`, `_cal_base` :2032, `_admit_cal_base` :373 |
| bagging 6 / 7 | `META_BAG_*` :388-402 (with the batched route: a second plan, a measured winner kept as it is, :139-149) | `_admit_unit`, `_may_be_batched` :1846, `_bag_template` :1887, `_batched_forest` :1905 |
| AdaBoost 8 / 9 | `META_ADA_*` :411-424 | `_admit_ada` :2700, `_ada_base` :2681, `_ada_template` :2693, `_ada_switches` :2659 |
| search 10 / 11 | `META_SEARCH_*` :431-459, `META_BLOCK_FOLDS` :463 | `_search_prepare` :3066, `_search_candidates` :3048, `_search_seed_word` :2997, `_scoring_many` :3104, `_split_cv` :1039, `_user_folds` :1128 |
| multi-output 12 / 13 | `META_MULTI_WORDS` :465 | the `_multi` admission (:240 and its callers) |
| RFE 14 / 15 | `META_RFE_*` :473-487 | bindings/member_rfe_boundary_door.mojo `rfe_base_admit` |
| IterativeImputer 16 | core/meta_iterimp_run.mojo | bindings/prep_iterimp_native_door.mojo |
| class_weight tables of nested leaves | `META_CW_*` :502-508 | `member_cw_fill` (called at :480) |

### 3.6 Functions that take estimators (44: section 4 serves them with the ESTIMATOR value)

cross_val_score, model_selection.cross_validate, .cross_val_predict, .validation_curve, .learning_curve,
.permutation_test_score (6; core/msel_search_run.mojo's units over a candidate of one); compute_propensity_score
(`p_model`, causal.py:179); digest (any fitted object, _mode.py:676: for a handle, `mojolearn_member_digest`); the 36
multi-GPU functions that take an estimator: parallel_classical (19 of 22: all but bootstrap, permutation_test,
monte_carlo_integrate, parallel_classical.py:381-424), parallel_ensemble (6), parallel_forecasting (4),
parallel_gaussian_process (2), parallel_graph (2), parallel_preprocessing (2), parallel_model_selection.cross_val_score
(1).

### 3.7 META names outside the Ensemble family (12)

| names | nested estimators | core today | C design |
|---|---|---|---|
| conformal.SplitConformalRegressor, SplitConformalClassifier, CrossConformalRegressor, ConformalizedQuantileRegressor | `estimator` (any regressor / classifier; `prefit`) | the conformity scores on conformal/ (conformal/native_entry.mojo:15, conformal/run.mojo:158); the wrapped estimator's fit and predict through its own door (bindings/conformal_estimator_door.mojo) | a CONFORMAL member family (section 5) whose NEW takes an ESTIMATOR value, admitted by the meta_admit helpers; prefit copies the fitted blocks |
| IPWEstimator, DRLearner, SLearner, TLearner, XLearner | Mojolearn's own LogisticRegression, LinearRegression, Ridge (causal.py:5-8, :321, :458, :805, :893) | the nuisance fits called natively inside one causal call (causal.py:5-8) | a CAUSAL member family; ESTIMATOR values restricted by `roles` to those classes (as the docstrings state) |
| TreeExplainer, KernelExplainer, PermutationExplainer | a FITTED model (_trees_explainers.py:160, :314, :402) | KernelExplainer / PermutationExplainer call the model's member; TreeExplainer reads the tree model (bindings/trees_explainer_native_door.mojo) | an EXPLAIN member family; `fitted: prefit` (the explainer borrows a COPY of the fitted state) |

---------------------------------------------------------------------------------------------------------------------

## 4. FUNCTIONS (459)

### 4.1 The count

By module: section 1.7 (metrics 69 is the largest; 459 in all; audit: + importers.onnx.read (E,
autograd/import_reader_dispatch.mojo:58) and models.tokenizer.pattern_name / pretokenize (R, tokenizer/ bodies)). By the state of their core entry (table 1.5):
- an entry exists on both columns (E): metrics 68 (all but log_loss), astro 28, signal 26, medimg 21, mcrisk 20,
  fft 18, neuralops 16, scorecard 10, pde 7, image 7, resample 5, pharmacometrics 5 (read_nmtran not), pharmadev 4,
  portfolio 4, optimize 3, hdbscan 3, ann 3, host 3, graph 12 (the per-name coverage of `xn_native_v1` was not
  established), linalg kernel functions 26 of 33 (qr, eigh, svdvals, svd, profile, require_identical, linalg.numeric_mode
  are sequenced or answered by the door), the neural training primitives and functions 21 (training/host/
  native_primitive_dispatch.mojo:74 and the sequence ops), importers.onnx.read 1, lm_corpus 3, models 3;
- a device entry and a host word RUN (Ed): survival 8, conformal 10, causal 9 (host R), bayes 4, chem 6, geostat 2;
- RUN only, the door sequences it (R): log_loss, pharmacometrics.read_nmtran, stats 8, prep functions 8,
  decomposition functions 7, linalg decompositions 7, manifold 2, model_selection 12, tsa 2, multi-GPU 42, runtime 10
  (process state; digest has a core body), ensemble.catboost_auto_learning_rate, models.tokenizer 2.
Sum: 317 (E) + 39 (Ed) + 103 (R) = 459.
The function families of capi-family-brief-v2.md:205-220 (their "380" was the 0.9.1 snapshot's 382 functions less
two) are this set.

### 4.2 The generic C call (ABI 9)

The proposal of capi-family-brief-v2.md:211-214 named the function on every call; resolving a name per call is a
string hash per call (AGENTS.md "No refactor adds cost on a hot path"). The name is resolved once:

```
int64_t mojolearn_function_count(void);
int64_t mojolearn_function_name(int64_t index, char *buf, int64_t cap, int64_t *length);  /* "metrics.r2_score" */
int64_t mojolearn_function_find(const char *name, int64_t *function);                      /* once per name */
int64_t mojolearn_function_describe(int64_t function, int64_t *n_params, int64_t *n_arrays, int64_t *n_outputs,
                                    int64_t *devices, int64_t *modes);
int64_t mojolearn_function_param(int64_t function, int64_t index, ...);   /* as mojolearn_estimator_param */
int64_t mojolearn_function_array(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *dtypes,
                                 int64_t *rank, int64_t *optional);       /* dtypes: a mask of accepted dtypes */
int64_t mojolearn_function_output(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *kind,
                                  int64_t *dtype, int64_t *rank);         /* kind: scalar, array, data-sized */
int64_t mojolearn_function_outputs(int64_t function, <the named values and arrays of the call>,
                                   int64_t *dst_rows, int64_t *dst_cols, int64_t *dst_dtypes);  /* sizes first */
int64_t mojolearn_function_call(int64_t function,
        int64_t n, const char *const *keys, const int64_t *kinds, const double *numbers, const int64_t *integers,
        const char *const *texts, const double *const *tuples, const int64_t *const *handles,
        int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
        const int64_t *rows, const int64_t *cols, const int64_t *dtypes,
        int64_t n_dst, void *const *dsts, const int64_t *dst_rows, const int64_t *dst_cols, const int64_t *dst_dtypes,
        double *values, int64_t n_values, int64_t *result);
int64_t mojolearn_result_get(int64_t result, const char *name, void *dst, int64_t dst_bytes, int64_t dst_dtype,
                             int64_t *rows, int64_t *cols, int64_t *dtype);   /* NULL dst: the size */
int64_t mojolearn_result_count(int64_t result, int64_t *count);
int64_t mojolearn_result_free(int64_t result);
```

Rules (the member rules of capi/mojolearn_core.h:27-79, the same words):
- Named values are the estimator values (kinds 0-9, section 3.3) checked by the function's schema at its stages
  (construct = before any array is read, then after the arrays' shapes, then after their contents), with the Python
  function's refusal texts. An unknown keyword is refused with Python's TypeError words.
- Arrays are borrowed for the call; a float64, integer or column-major array is cast once by the core
  (`admitted_cast_f32`, core/admitted_input.mojo) when the function's array takes float32, as for X.
- Scalar outputs go to `values` in the order of `mojolearn_function_output`. An array output whose shape follows from
  the inputs (the schema's shape rule) is written into the caller's dst (sized by `mojolearn_function_outputs`), in
  the dtype and layout the caller names; an output whose size depends on the data (roc_curve, unique labels,
  connected components) is kept by the core in a RESULT handle (`*result`, else 0) and read by name. Result objects
  of Python (BootstrapResult, OptimizeResult, PortfolioResult, OverlapResult, QPResult, QPInfo, PermutationTestResult,
  MonteCarloResult) are RESULT handles whose fields are its outputs.
- `device` and `numeric_mode` follow the library rule (capi/mojolearn_core.h:65-79); a function with no kernel on the
  library's column is refused naming the library that serves it.
- The call's cost over the entry it routes to: one table read by `function` (an index), the schema reader's pass over
  the given values (once per call, as the Python door's UNPACK), one `entry_ref_call` (core/entry_table.mojo:203);
  nothing per element.

### 4.3 The schema file: core/schema/functions/<module>.json

The estimator grammar (SCHEMA_READER_SPEC.md section 0) at the function level, with these keys (rule zero applies):

| level | key | value |
|---|---|---|
| file | `module`, `functions` | the public module (`metrics`, `astro`, `` for top level). Audit: the file is named by its GROUP, not its module (core/schema/functions/<group>.json): several files may carry one `module` (the top level's 89 functions are split over F2a, F2b, F3b, F6a, F9, E2, NN2's files, so no two lanes write one file); GEN merges by `module` and refuses a public path given twice |
| function | `name`, `python` (the public path), `doc`, `signature` (the Python signature text), `devices`, `modes` | as the estimator level |
| function | `entry` | {"table": the entry's ABI name (e.g. `mojolearn.metrics.regression.v1`), "operation": the code, "host": "<file>.mojo <function>", "device": "<file>.mojo <function>", "layout": "descriptor" or "words"} |
| function | `arrays` | list of {"name", "role" (x, y_true, y_pred, labels, weights, data, ...), "dtypes" (["F32", "F64", "I32", "I64", "labels"]), "shape" ("[n]", "[n,d]", "[n] or [n,k]"), "optional", "cast" (the core's cast target)} |
| function | `params` | the param objects of the estimator grammar; `pack` targets the entry's request: {"int": k}, {"float": k}, {"address": k} (an array's address), {"word": k} for a words-layout entry |
| function | `outputs` | list of {"name", "kind" ("scalar", "array", "data"), "dtype", "shape" (a rule over the input names: "[n]", "[k,k]" with k = the class count, ...)} |
| function | `takes_estimator` | true for the 44 of section 3.6 (their ESTIMATOR params carry `roles` / `needs`) |
| function | `fixture`, `conformance` | the oracle fixture (checks/oracle_fixtures/<family>/<name>.oracle, whose `reference` line names the outside library, its version and the call; 368 public names of 0.9.1 had one) |

The generator (GEN, section 7 R2) checks `entry` against the entry file's machine-read lines (`<FAMILY>_OPERATIONS`,
`_ADDRESSES`, `_INTS`, `_FLOATS`: docs/plans/PYTHON_OUT_OF_CORE.md:78-92; e.g. core/metrics_reg_entry.mojo:76-87) and
refuses a pack index outside them.

### 4.4 How the existing tables map onto it

| entry form today | example | the function call routes to it by |
|---|---|---|
| a family descriptor entry, operation codes, fixed address / int / float counts | core/metrics_reg_entry.mojo:90 (18 codes :87), metrics_cls / cluster / curve / rank entries, the cluster table metrics/host/cluster_entry_host.mojo:189 | `entry.operation` and the pack indices; the C library compiles the host entry (CPU column) or the device entry (GPU column) in, as core/member_route_resolve.mojo does for members, in a new core/function_route.mojo (F0 writes it; each F lane writes its rows in a new core/function_rows_<lane>.mojo and W1 adds their dispatch lines, as for members) |
| a family descriptor entry over a WORDS request (operation 0 = RUN, a: the words' address, p: their count) | astro/host/native.mojo:28, medimg, optimize, portfolio, mixedmodels, image, pde, signal, fft, neuralops, statespace, randstreams, mcrisk, pharmadev, pkpd, pmx; device-only ones: survival, survx, causal, conformal, bayes, seqmc, geostat, chem | `layout: "words"`: the schema packs the family's request words (its words.mojo / request.mojo layout); for the Ed families a host typed entry over the existing `run_host(address, count)` is written first (one small file each) |
| a RUN the door sequences (R) | x_prep/stats_tests_run.mojo, core/linalg_decomp_run.mojo, core/linalg_ops_kit_run.mojo, core/msel_split_run.mojo, spectral/diffmap_words.mojo, core/mcls_classify_run.mojo (log_loss) | a new typed entry per family in the convention of docs/plans/PYTHON_OUT_OF_CORE.md:34-106, holding the sequence the door holds today (the door keeps its own until the Python pass) |
| a RUN module still under bindings/ | bindings/msel_cv_run.mojo, bindings/prep_markers_run.mojo | moved to core first (no file outside bindings/ may import bindings/: commit 9bcc888f24's fifth rule of tools/python_free_dirs.sh) |

### 4.5 What the generator emits, and the conformance cases

GEN reads core/schema/functions/*.json and writes: core/function_schema_table.mojo (the reader tables, as
core/member_schema_table.mojo), the "functions" array of capi/mojolearn_api.json (name, params, arrays, outputs,
devices, modes, `takes_estimator`), capi/mojolearn_functions.h (documentation of each function's keys, arrays and
outputs; no symbol per function), each adapter's function wrappers (R: one R function per public function in its
module's environment; Mojo: one function; later C++, Rust, Go, Julia), and capi/tests/function_conformance.json.

A conformance case per function, replayed by a C runner (capi/tests/function_smoke.c) and by every adapter's runner:
the oracle fixture's inputs, the call, the outputs compared to the fixture's stored expectations (the fixture's own
tolerance or bits: values come from the fixture, never from our output); one refusal with its exact text (from the
Python function's source, file:line in the schema); a data-sized output read through the RESULT handle; the same call
twice, equal outputs. A function whose fixture does not exist gets property checks only (shapes, finiteness,
determinism) and is listed as owing a fixture.

---------------------------------------------------------------------------------------------------------------------

## 5. NON-MEMBER FAMILIES AND MODELS

### 5.1 Estimator-shaped families: into the member system (a state handle through the same C calls)

Every class with state (NM, 147) becomes a member: a member entry (NEW / FIT / CALL / EXPORT / IMPORT / FREE,
core/member_abi.mojo), a schema, a route row. Reasons: the handle, its lifetime, its refusals, digest, export /
import and save / load then come for free and are the same in every language; a second handle surface would be a
second mechanism (AGENTS.md "remove what a change made unnecessary"). Where a family already has a word entry, the
member entry wraps it (the fit and predict operations are its RUN operations); nothing in its kernels changes, so its
GPU and fast story is its entry's: both columns, both modes, as each SharedSlot name says.

| member (new family, or kind of an existing one) | names | core entry it wraps | size |
|---|---|---|---|
| SURVIVAL (new) | KaplanMeierFitter, CoxPHFitter | survival/run.mojo:1049, survival/native_entry.mojo:15, survival/cox.mojo | M |
| SURVX (new) | AalenJohansenFitter, FineGrayFitter, CauseSpecificCoxFitter, Weibull / Exponential / LogNormal / LogLogistic AFTFitter, RandomSurvivalForest | survx/native_entry.mojo:15, survx/reads.mojo:226, survx/rsf_host_native.mojo:40 | L |
| SEQMC (new) | CategoricalHMM, GaussianHMM, ParticleFilter (model specifications as SPEC values, UserStateSpace a program) | seqmc/run.mojo:11, seqmc/native_entry.mojo:16 | M |
| STATESPACE (new) | KalmanFilter, ExtendedKalmanFilter, UnscentedKalmanFilter, UnobservedComponents (Results = the state's attributes) | statespace/host_native_entry.mojo:19 | M |
| MIXEDMODELS (new) | GEE, MixedLM, MixedGLM (families / covariance structures as enum or SPEC values; Results = attributes) | mixedmodels/host/native.mojo:88 | M |
| BAYES (new) | MCMC (models and samplers as SPEC values; UserModel a program) | bayes/run.mojo:235 | M |
| NLME (new) | NonlinearMixedEffects | nlme/fit.mojo, nlme/driver.mojo, nlme/unit_base_host.mojo:66 (a typed fit entry to write) | L |
| GEOSTAT (new) | VariogramModel, SimpleKriging, OrdinaryKriging, UniversalKriging, OrdinaryKriging3D | geostat/run.mojo:1006 | M |
| COPULA (new) | the five mcrisk copulas | mcrisk/host.mojo:20 (mcrisk/copula.mojo) | S |
| RANDSTREAM (new) | RandomStream, Sobol, Halton (methods are draws: CALL operations with keywords) | randstreams/run.mojo:115 `rs_run_host` (the member: randstreams/stream_member.mojo) | S |
| CAUSAL (new) | LogisticRegressionPropensityModel, NearestNeighborMatch; META: IPWEstimator, DRLearner, SLearner, TLearner, XLearner | causal/ (a host typed entry to write; device causal/native_entry.mojo:15) | L |
| CONFORMAL (new) | the four conformal META estimators | conformal/run.mojo:158 + the nested member | M |
| EXPLAIN (new) | TreeExplainer, KernelExplainer, PermutationExplainer | xtrees glue; the nested model's member | M |
| SPLIT (new; for `cv`) | the 15 splitters; ParameterGrid, ParameterSampler as a search's grid (3.3) | core/msel_split_run.mojo, core/msel_split_spec_run.mojo | M |
| FORECAST_X (new; not kinds of 37 / 43, so no lane shares a member file with M-FCST) | ExponentialSmoothing, AutoARIMA, STL, VAR, CrostonClassic / Optimized / SBA, GARCH, ProphetForecaster | tsa/tsa_ops_host.mojo:28, arima/arima_ops_host.mojo:23, sequence/xseq_glue_host.mojo:20 | L |
| XCLUSTER (25) new kinds | Harmony, SelfOrganizingMap, FlowSOM | x_cluster/harmony_host.mojo:12, x_cluster/flowsom_host.mojo:12 | M |
| GRAPH (new; core/xneighbors_member.mojo stays M-XNB's) | PageRank, Louvain, Leiden, PAGA, PhenoGraph | x_neighbors/native_descriptor_host.mojo:1120 | M |
| NEIGHBORS (11) new kinds | IVFPQIndex, CagraIndex, IVFSQIndex, IVFRaBitQIndex (with IVFIndex, 2.1) | x_ann/ops_entry_host.mojo:312 | L |
| SPECTRAL (30) new kind | DiffusionMap | spectral/diffmap_words.mojo (an entry to write) | M |
| PREP (35) kinds 18 / 19 | MultiLabelBinarizer (ragged label sets), Scrublet | x_prep label kernels; x_prep/host/scrublet_host.mojo:327 | M |
| FOREST (14) / EXTRA_TREES (15) kind | RandomTreesEmbedding | xtrees/glue_runs.mojo:2116 | M |
| FOREST / GBDT import constructors | HostForest, HostGBDT, ImportedTreeModel (predict-only states from a file: SCHEMA_READER_SPEC.md:1169) | ensemble/host_entry_table_forest.mojo:351, gbdt/gbdt_host_native_entry.mojo:265 | M |
| SIGNAL (new), FFT (new) | signal.Pelt, signal.WaveletPacket; fft.RealSHT, InverseRealSHT, RealVectorSHT, InverseRealVectorSHT (plans kept per state) | signal/host/native_entry.mojo:17, x_fft/host/native_entry.mojo:18 | M |

GPU and fast, per family: the GPU column is the family's device entry of table 1.5 (every E and Ed family has one;
STATS, PREPFN, SPEC and the decompositions of LINALG / DECOMPFN have none today and get one in their F / N lane, or
their GPU library refuses them naming the CPU library, never a CPU substitute: capi/mojolearn_core.h:72-79); `fast`
is the same entry compiled in the fast library: every family directory of table 1.5 reads GLOBAL_NUMERIC_MODE or
names a ...FastV1 slot (rg over astro, bayes, causal, chem, conformal, geostat, image, medimg, mixedmodels, neuralops,
optimize, pde, pharmadev, pkpd, pmx, portfolio, randstreams, resample, seqmc, signal, statespace, survival, survx,
x_fft, mcrisk, x_ann, x_cluster, x_neighbors, x_prep: each matches); whether each family's fast library has a
relaxation of its own or runs the identical kernels was not established per family (the rule for the answer is
capi/mojolearn_core.h:75-79).

SPEC values: the CU specification classes (the six GP kernels, the eight mixedmodels families and covariance
structures, the four bayes models and three samplers, the four seqmc models, PermutationMethod, MonteCarloMethod,
the schedulers when given as `lr_schedule`) become schema estimators with no fit (role "spec"), made by
`mojolearn_estimator_new_named` and passed as ESTIMATOR values: one mechanism, no second value grammar. Kernel algebra
(scikit-learn's `k1 + k2`, `k1 * k2`): whether Mojolearn's kernels support it was not established by reading (Q7).

### 5.2 The neural and language-model surface (NN 82 + LM 38): a design lane first

Each of these already has Python-free entries (table 1.5 NN, LM), but the objects are not estimator-shaped:
layers compose into models, optimizers and schedulers hold state that a trainer advances, sessions decode token by
token, a captured `ops.Program` is the graph format the core runs (bindings/mojolearn/_bayes_usermodel.py:14-35: int
words, float words, parameters). The member ABI fits the trainers (fit / predict) but not the graph building. The
design (lane NN0) chooses between (a) a PROGRAM handle surface (mojolearn_program_new / _op / _capture / _run /
_grad / _save / _load) over the autograd executor, with Sequential, the layers, UNet and LanguageModel as builders of
programs, and optimizers / schedulers as SPEC values of a TRAINER member; and (b) members per block. Recommendation:
(a), because ops.Program is already the language-neutral form the core runs and the user-callable form (5.3), and the
fused blocks stay ops of that runtime (AGENTS.md:314-318). Sizes: NN0 design M; then NN1 program surface L, NN2
layers / Sequential / optimizers / schedulers L, NN3 blocks and decode sessions (Mamba, Transformer) L, LM1 tokenizer
and corpus M, LM2 byte LM trainers and inference M, LM3 Hugging Face models (CausalLM, checkpoints, safetensors, plans,
catalog, generation) L. ParallelByteLanguageModelTrainer goes with the multi-GPU pass (P1c, with the cross-vendor
Worker that drives it); ParallelCausalLM with LM3 (audit: this line gave it to the multi-GPU pass, whose scope did
not list it, and its count sat in LM: no lane owned it). NN0 also names the files NN1-NN3 and LM1-LM3 own, one owner
per file in wave 2, and the family numbers it needs after 61 (7.0).

### 5.3 User-supplied callables

Today every user function the product accepts is a CAPTURED OPS PROGRAM, not a Python function: bayes.UserModel
(_bayes_usermodel.py:14-35), optimize.UserObjective (_optimize_usermodel.py:13), seqmc.UserStateSpace
(_seqmc_pf.py:144); their doors lower the program inside the family's one call (bindings/bayes_usermodel_door.mojo,
optimize_usermodel_door.mojo). That form is already language-neutral: a C caller passes the program (a saved file's
path as TEXT, or a PROGRAM handle once 5.2 (a) exists) as a `"type": "program"` value. A C function pointer plus
context is NOT proposed: the core makes no call into a foreign language (AGENTS.md:214-216), a host callback cannot run
inside a device kernel (AGENTS.md:203-210), and a callback would not give the same bits in every language. Other
callables the Python surface meets are refused or ignored there today: MiniBatchSparsePCA's `callback` accepted and
never called (afam1-e2-RESULT.md F3: to be refused in words). Audit (rg of every parameter documented as a callable
or function over bindings/mojolearn, and of the doors that read them): NO public operation calls a live Python
callable. The rest are refused before use: cross_vendor.Coordinator `on_step` and Worker `on_commit`
(bindings/cross_vendor_native_door.mojo:360-361, :537), a callable `init` / `metric` / `kernel` / `fun` / dict
default factory (cluster.py:129, neighbors.py:1319, _gp_impl.py:595, _decomp_owner.py:468, _training_impl.py:1165,
...), or accepted by IDENTITY as one of Mojolearn's own functions and so named in C: SelectKBest `score_func`
(core/schema/select.json:64-69, an enum of six names), `make_scorer(score_func)` (model_selection.py:1247-1248: a
scorer value, 3.3), `resample.bootstrap` `statistic` and `monte_carlo_integrate` `integrand` (names or codes:
resample.py:158-171, :311). Q2 asks Andrew to confirm.

### 5.4 Multi-GPU and mixed-vendor (PAR 53)

The 42 functions take an estimator handle and a device list; the drivers are the doors (bindings/
parallel_public_native_door.mojo, parallel_shard_native_door.mojo) over Python-free folds and merges
(core/parallel_base_entry_host.mojo:25, ivf/parallel_ivf_entry_host.mojo:24). In C, one library is one column: several
devices of that column are one library's (its process-lifetime contexts, capi/mojolearn_core.h:80-85), so these become
function calls (section 4) whose driver moves into core (a new typed entry per group). Mixed-vendor execution
(cross_vendor.Coordinator / Worker, `PROTOCOL`) needs two column libraries in one process coordinating: that
coordination is product logic and cannot live in an adapter (AGENTS.md:222-225); its home is Q5. ParallelCausalLM
uses worker processes today (pyout-w5-inventory.tsv row models.ParallelCausalLM: bindings/parallel_causal_native_run.mojo).
Size L.

### 5.5 What stays out of C

The 9 AO names (each row of 1.6 says why), the 53 modules, and the 49 constants as symbols: a constant is data in the
manifest (capi/mojolearn_api.json "constants": name, module, value) that each adapter's generator turns into its
language's constant; `__version__` becomes `mojolearn_core_version(buf, cap, *length)` (W1).

### 5.6 FORMATS: what Mojolearn imports, as data in core (lane FORMATS, 2026-12-06)

The lists of what outside models Mojolearn imports (the ONNX operations, the Hugging Face architectures with their
option matrix and layer tables, the safetensors storage types, the tokenizer patterns, the byte-LM checkpoint format)
live ONCE, in core/schema/imports/*.json (grammar: SCHEMA_READER_SPEC.md section 6). tools/ops/gen_import_formats.py
(`--check` in tools/ops/merge_checks.sh as `formats`) generates from them core/import_formats_table.mojo (the typed
table), capi/mojolearn_import_formats.json (the manifest every adapter and its documentation read),
bindings/mojolearn/_import_formats.py (the Python tables: `importers.supported_ops()`, `models.FAMILIES`, `DTYPES`,
`PATTERNS`, ...), docs-site/user_guide/import_formats.md and r/mojolearn/man/import_formats.Rd. Where support is a
table lookup the core reads the table (the safetensors reader's dtypes); where it is code (the ONNX lowering's gate,
the HF planner's per-family branches, the tokenizer's pattern codes) the generator's DRIFT check and
checks/native_tests/import_formats_drift.mojo hold code and table together. Through C: the function
`supported_formats` (no arguments; one DATA output `manifest`, UTF-8 bytes, read through the RESULT handle) over the
typed entry core/import_formats_entry.mojo (`mojolearn.import.formats.v1`), route row core/function_rows_formats.mojo;
its schema and wiring lines, restated against section 9's contract by the audit, are in
~/mojolearn-evidence/briefs-20261205/audit-formats-RESULT.md (SHARED NEEDS; they supersede p3-formats-RESULT.md's).

---------------------------------------------------------------------------------------------------------------------

## 6. SAVE / LOAD AND MODEL FILES ACROSS LANGUAGES

| fact | file:line |
|---|---|
| Python: 45 `save` methods in 34 product modules, 48 `load` in 38 (rg `def save\(` / `def load\(` over bindings/mojolearn less tests/ and the _verify_* tooling files; audit: this row said 54 `load`) | e.g. cluster.py:424 / :452, linear_model.py:359 / :380, preprocessing.py:282 / :302 |
| the format: a ZIP of .npy members per format tag ("mojolearn-kmeans-1", ...), each format a schema of member names, dtypes and word orders | core/native_archive_zip.mojo, core/native_archive_npy.mojo, core/native_archive_writer.mojo:1-25 |
| the core READS and WRITES them Python-free: the reader checks a file against its format and hands out typed blocks; the writer builds the members from typed values; the adapter opens the file, unpacks the fitted Python attributes, and builds the estimator from the reader's plan | core/native_archive_reader.mojo:1-25, core/native_archive_writer.mojo:1-25; bindings/host_archive_native_door.mojo |
| 33 format tags are in the core's reader and writer; 7 more appear only in bindings/mojolearn: mojolearn-cagra-2, -ivf-pq-1, -ivf-rabitq-1, -ivf-sq-1 (the ANN indices), -randomforest-1-parallel-groves-1, -extratrees-1-parallel-groves-1, -iforest-1 (the core has -iforest-2) | rg of the format strings in core/*.mojo and bindings/mojolearn/*.py, compared |
| C today: EXPORT / IMPORT of a member's fitted blocks, by index or name, and the numeric labels' restore; no file form | capi/mojolearn_core.h:470-494 |
| the exported blocks are NOT the archive's members: e.g. KMeans' file holds `labels` shaped (n,), a `meta` int64 vector of 7 words built from NEW words and block shapes, a `reals` float64 vector, the init and metric as texts | audit-wire-RESULT.md 4a (the KMeans field table) |
| so: a model saved by Python cannot be loaded by a C caller, a state fitted through C cannot be saved in the Python format, and an imported C state forgets its fitted shape for ~25 families (O3) | audit-wire-RESULT.md F11 |
| the digest: `mojolearn_member_digest` hashes the export blocks; Python's `digest_` hashes the save schema's answer members: different fields, so different strings (O2) | capi/mojolearn_core.h:403-412; audit-wire-RESULT.md 4a |
| other model files: ops programs (`ops.Program.save`, ops.py:4193), Sequential checkpoints (bindings/sequential_checkpoint_door.mojo), byte-LM JSON checkpoints (bindings/byte_lm_json_checkpoint_pyapi_door.mojo), safetensors (models.Checkpoint, models.SafetensorsFile: read), tokenizer vocabularies, XGBoost / LightGBM text (ImportedTreeModel), NM-TRAN control streams (pharmacometrics.read_nmtran) | the files named |

The C form (ABI 9; one implementation that the Python pass then uses too, so every language reads every other's file):

```
int64_t mojolearn_model_save(int64_t family, int64_t state, void *buf, int64_t cap, int64_t *length);
        /* the archive BYTES of a fitted state in its format (the file Python's save writes); buf NULL: the length */
int64_t mojolearn_model_load(const void *bytes, int64_t length, int64_t device, int64_t *family, int64_t *state);
        /* a fitted state from archive bytes of any format this library serves; device as mojolearn_member_new */
int64_t mojolearn_model_format(const void *bytes, int64_t length, char *buf, int64_t cap, int64_t *len);
        /* the format tag, without loading */
```

Bytes, not paths: the file is the language's (paths, encodings and permissions are its idiom); the content and every
check are the core's. Per format the core needs two functions: state -> typed values (the export blocks, the NEW words,
the schema finals, the kept labels) -> `native_archive_<format>_members`, and reader plan -> NEW words + IMPORT blocks
+ labels restore + the fitted shape (which also answers O3). The 7 Python-only format tags get core formats first.
The other model files go with their families (section 5.2 lanes NN1 / NN2 / LM2 / LM3, M-TREES for ImportedTreeModel,
N-NLME for read_nmtran). One digest: `mojolearn_member_digest` computes `digest_`'s fields (lane M-DIGEST); the C
digest and Python's are then the same string.

---------------------------------------------------------------------------------------------------------------------

## 7. THE PASSES

### 7.0 Rules every pass-3 lane follows (the pass 2 form, fam2-common.md:57-69)

- A lane writes NEW files and the files of its own families (the member file, the family's schema JSON, its rows
  file, its smoke file). Every shared file has ONE owner at a time (one per wave; W1 and W2 hold the same files one
  after the other, never together):

| owner | shared files |
|---|---|
| R1 READER-3 | core/member_schema.mojo, core/member_schema_types.mojo, core/member_schema_run.mojo, core/member_schema_state.mojo, core/member_host_door.mojo (with the aux lending of 2.5), core/member_host_surface.mojo, core/member_labels.mojo, new core/function_schema.mojo |
| R2 GEN-3 | tools/ops/gen_member_schema.py, tools/ops/gen_adapters.py, new tools/ops/gen_function_schema.py, tools/ops/adapter_templates/*.py, grammar fixes in the core/schema/*.json files NO wave-1 lane owns (audit: it said every schema file, which collided with the member lanes' own schema files; a grammar fix needed in an owned file is listed in R2's RESULT and made by that file's owner) |
| W1 ABI9-WIRE | capi/mojolearn_core.h, capi/capi_abi.mojo, capi/mojolearn_core_capi.mojo, capi/capi_named.mojo, capi/tests/capi_smoke.c (the includes), tools/ops/check_capi_header.py, core/member_route_resolve.mojo (the dispatch lines and MEMBER_ROUTE_FAMILIES), core/member_families.mojo (new family numbers), core/member_abi.mojo (notes), core/member_state_table.mojo (O1), mojo_api/member.mojo, the R runtime (r/mojolearn, not generated files) |
| E0 META-CORE | core/ensemble_member.mojo, new core/meta_admit.mojo, new core/member_route_rows_meta.mojo |
| F0 FUNCTION-CORE | new core/function_route.mojo, core/function_call.mojo, core/result_store.mojo, capi/tests/function_smoke.c (wave 1; in wave 2 W1 then W2 own core/function_route.mojo for the dispatch lines of the F lanes' core/function_rows_<lane>.mojo) |
| W2 WIRE-2 (audit) | the W1 files again, after every other wave-2 lane: wave 2's own family numbers, dispatch lines, function rows and smoke includes (W1 wires wave 1 only; nobody wired wave 2) |

- FAMILY NUMBERS (audit: wave-1 lanes write rows files and schemas for new families at the same time, so their
  numbers are fixed here, per Q9's recommendation; W1 writes them into core/member_families.mojo and the header):
  44 SURVIVAL, 45 SURVX, 46 SEQMC, 47 STATESPACE, 48 MIXEDMODELS, 49 BAYES, 50 NLME, 51 GEOSTAT, 52 COPULA,
  53 RANDSTREAM, 54 CAUSAL, 55 CONFORMAL, 56 EXPLAIN, 57 SPLIT, 58 FORECAST_X, 59 GRAPH, 60 SIGNAL, 61 FFT;
  MOJOLEARN_FAMILY_COUNT 62. NN0 assigns 62 onwards for the neural surface. If Andrew answers Q9 otherwise, W1
  renumbers this one list.
- A wave-1 lane's deciding test is RUN at the W1 gate (7.5): the smoke includes, ABI 9 and the C library build are
  W1's; at its own merge a wave-1 lane is held to the generators' `--check`, the -O0 compile check and the merge
  checks.

- A function lane (F*, E2, P1*, NN2, LM1, LM3, M-GBDT, N-NLME for their functions) writes its route rows in a new
  core/function_rows_<lane>.mojo; W1 (wave 1's) and W2 (wave 2's) add the dispatch lines to core/function_route.mojo.
- No generated file (core/member_schema_table.mojo, capi/mojolearn_api.json, capi/mojolearn_estimators.h, the
  adapters' generated files); no bindings/ edit (Q11 asks about the import line of a moved RUN module).
- A member lane's C cases go in capi/tests/smoke_<lane>.h (`static void smoke_<lane>(void)`), a function lane's in
  capi/tests/function_conformance_<lane>.json: construct by name with non-default values, fit, every method, every
  attribute, one refusal with its exact text (from the Python source, file:line in the case), the digest of two fits
  equal; expectations from oracle fixtures or the Python behaviour's source, never invented.
- RESULT file, Care rows, RUN OWED, doubts with file:line (_common.md "THE REPORT"); an AUDIT-AND-FIX lane follows each.
- Bits: unchanged by C wiring (the member and entry bodies run as they run under Python); a lane that changes a body
  says "bits change" and changes every column together.

### 7.1 Wave 1: everything that can be written now against this contract (48 lanes, run together)

Audit: lanes that held several families' typed entries AND schemas AND cases were split (F2, F3, F6, M-MIX, N-GEO);
"depends on" a lane of this wave means its CONTRACT in this spec (they run together), never its merged code.

| lane | scope | owns (besides its RESULT) | depends on | deciding test | size |
|---|---|---|---|---|---|
| R1 READER-3 | the reader side of: ESTIMATOR / ESTIMATOR_LIST values (3.3), `available_when` (LOF, 2.2), method keywords and several outputs and X-less calls (2.6), list / text attributes, RESULT handles' store use, the aux lending (2.5), the function schema reader | the R1 files of 7.0 | this spec | core/tests/core_member_smoke.mojo gains one case per new reading; the existing capi smoke cases unchanged | L |
| R2 GEN-3 | the generator side of the same; function schema files; several schema files per family (ensemble_*.json); constants in the manifest; templates (R, Mojo) for META values, functions, results | the R2 files of 7.0 | this spec | `pytest tools/tests/test_gen_member_schema.py` and both generators `--check` rc 0 (orchestrator) | L |
| M-GBDT | GradientBoosting, GBC, GBR, OrderedRMSE, ExperimentalTwoLevelFeatureFreq (2.1), HostGBDT, ensemble.catboost_auto_learning_rate, the GBDT GPU route | gbdt/*, core/schema/gbdt.json, new core/gbdt_schema.mojo, core/member_route_rows_p3gbdt.mojo, smoke_p3gbdt.h, core/schema/functions/ensemble.json and function_conformance_p3gbdt.json (catboost_auto_learning_rate) | R1 (hooks exist: C16, C18) | smoke_p3gbdt: the five by name, every rule group's refusal of afam1-c-gbdt-rules.md, digests; L40S digests equal the host's | L |
| M-NBR | RadiusNeighbors x3, IVFIndex, kneighbors x3, IVFIndex.search; the four ANN index kinds | core/neighbors_member.mojo, x_ann/*, ivf/*, core/schema/neighbors.json, new core/schema/ann.json, rows file, smoke | R1 (several outputs, RESULT) | smoke_p3nbr | L |
| M-HDB | HDBSCAN, its three attributes, hdbscan.approximate_predict / membership_vector / all_points_membership_vectors as queries | hdbscan/*, hdbscan.json, smoke | R1 | smoke_p3hdb | M |
| M-PREP | LabelEncoder, LabelBinarizer (O4), TargetEncoder, MultiLabelBinarizer (kind 18, ragged input), Scrublet (kind 19) | core/prep_member.mojo, x_prep label / scrublet files, prep.json, smoke | R1 (y-only fit, ragged input) | smoke_p3prep | L |
| M-XNB | LabelPropagation, LabelSpreading (-1), LOF availability marks, SVGP's aux, LogisticRegressionCV `Cs_` | core/xneighbors_member.mojo, core/xlinear_schema.mojo, xneighbors.json, xlinear.json (marks), smoke | R1 | smoke_p3xnb | M |
| M-GP | GPR / GPC methods (predict_cov, sample_y, log_marginal_likelihood, latent_mean_and_variance), `log_marginal_likelihood_value_`, kernel objects: the six kernels as SPEC estimators | gaussian_process/*, gp.json, new core/schema/gp_kernels.json, smoke | R1 | smoke_p3gp (a kernel given by handle fits as Python's same kernel: stored fixture) | L |
| M-MIX | GaussianMixture bic / aic / sample, its option route (n_init, warm_start, covariance_type, init_params) and three aux arrays; KernelDensity.sample | mixture/*, dbscan/density_member.mojo, mixture.json, density.json, smoke | R1 | smoke_p3mix | M |
| M-SVM (audit: split from M-MIX, a third family) | SVC.predict_log_proba; SVC / SVR tanimoto / minmax kernels | svm/kernel_svm_member.mojo, kernel_svm.json, smoke | R1 | smoke_p3svm | M |
| M-FCST | ARIMA.forecast / .predict, predict(h) of the seven FORECAST_SEQ classes, their `model_` | tsa/forecast_member.mojo, sequence/forecast_seq_member.mojo, forecast.json, forecast_seq.json, smoke | R1 (method keywords, X-less) | smoke_p3fcst | M |
| M-NB | partial_fit of the five naive Bayes, CategoricalNB's two list attributes | core/naive_bayes_member.mojo, naive_bayes.json, smoke | R1 | smoke_p3nb | M |
| M-MLPSEQ | MLPClassifier.partial_fit, the MLP list / text attributes, the RNN classifiers' partial_fit, the sequence refused values (output, optimizer_options, class_weight; lr_schedule is NN2's in wave 2: audit, a wave-1 lane cannot wait on a wave-2 lane) | training/mlp_member.mojo, sequence/sequence_member.mojo, mlp.json, sequence.json, smoke | R1 | smoke_p3mlpseq | L |
| M-XCL | MiniBatchKMeans.partial_fit; the aux arrays of MiniBatchKMeans, MeanShift, AffinityPropagation, BayesianGaussianMixture; Harmony, SelfOrganizingMap, FlowSOM as XCLUSTER kinds | x_cluster/*, xcluster.json, smoke | R1 | smoke_p3xcl | L |
| M-XDEC | LatentDirichletAllocation.partial_fit, `fit_loop_` x4, NMF init='custom', FastICA `fun_args` dict, the random projections' pseudo-inverse (a gap on both adapters: bits change) | core/xdecomp_member.mojo, x_decomp/*, xdecomp.json, smoke | R1 | smoke_p3xdec | M |
| M-TREES | splitter='random', class_weight='balanced' x3, RandomTreesEmbedding, HostForest and ImportedTreeModel as import constructors (with their file formats) | xtrees/*, ensemble/forest_member.mojo, extratrees/*, tree.json, forest.json, extra_trees.json, new core/schema/trees_extra.json, smoke | R1, S1 (import constructors read archives) | smoke_p3trees | L |
| M-MANI | UMAP `graph_`, `input_copied_`, metric='precomputed' (sparse X), the categorical target | core/manifold_member.mojo, umap/*, manifold.json, smoke | R1 (sparse X) | smoke_p3mani | M |
| M-DIGEST | O2: `mojolearn_member_digest` = `digest_`, per class: the answer-field tables (audit-wire-RESULT.md 4a) for the 145 served estimators | new core/member_digest_answers_*.mojo (one per family group), smoke | none | for each class a stored `digest_` string of the conformance fixture (written once from Python by the orchestrator, committed) equals the C digest | L |
| N-SURV | SURVIVAL and SURVX families (10 NM) | new survival/survival_member.mojo, survx/survx_member.mojo, core/schema/survival.json, survx.json, rows, smoke | R1 | smoke_p3surv against checks/oracle_fixtures/survival | L |
| N-SEQSS | SEQMC and STATESPACE families (7 NM, 7 CU as SPEC / attributes) | new seqmc/seqmc_member.mojo, statespace/statespace_member.mojo, schemas, rows, smoke | R1 (program values) | smoke_p3seqss against checks/oracle_fixtures/statespace | L (audit: two new families; was M) |
| N-MIXBAYES | MIXEDMODELS and BAYES families (4 NM; 19 CU as SPEC values and attributes) | new mixedmodels/mixedmodels_member.mojo, bayes/bayes_member.mojo, schemas, rows, smoke | R1 | smoke_p3mixbayes against checks/oracle_fixtures/mixedmodels, /bayes | L |
| N-NLME | NonlinearMixedEffects (a typed fit entry, then the member); pharmacometrics.read_nmtran whole: its parser to core and its function entry (audit: F5 counted it too) | new nlme/nlme_member.mojo, nlme/fit_entry.mojo, nlme/nmtran_entry.mojo, schema, core/schema/functions/pharmacometrics_nmtran.json, rows, smoke | R1 | smoke_p3nlme against checks/oracle_fixtures/pharmacometrics | L |
| N-GEO | GEOSTAT family (5 NM) | new geostat/geostat_member.mojo, core/schema/geostat.json, rows, smoke | R1 | smoke_p3geo against checks/oracle_fixtures/geostat | M |
| N-RAND (audit: split from N-GEO, which held three new families as M) | COPULA and RANDSTREAM families (8 NM) | new mcrisk/copula_member.mojo, randstreams/stream_member.mojo, schemas, rows, smoke | R1 | smoke_p3rand against checks/oracle_fixtures/mcrisk, /randstreams | M |
| N-FCST | FORECAST_X family (9 NM) | new sequence/forecast_x_member.mojo, tsa/forecast_x_rows.mojo, schema, smoke | R1 | smoke_p3fcstx | L |
| N-GRAPH | GRAPH family (5 NM) | new x_neighbors/graph_member.mojo, schema, rows, smoke | R1 | smoke_p3graph | M |
| N-SIGSPEC | DiffusionMap (a SPECTRAL kind in a new file), signal.Pelt, signal.WaveletPacket, the four SHT plans | new spectral/diffmap_member.mojo, signal/signal_member.mojo, x_fft/sht_member.mojo, schemas, rows, smoke; and spectral/spectral_member.mojo, core/schema/spectral.json (audit: a new kind of family 30 is dispatched by its member entry, :1622, which no lane owned) | R1 | smoke_p3sigspec against checks/oracle_fixtures/signal, /sht | L (audit: a kind and two new families; was M) |
| N-SPLIT | SPLIT family: the 15 splitters, ParameterGrid / ParameterSampler, PermutationMethod / MonteCarloMethod as SPEC values | new core/split_member.mojo, core/schema/split.json, smoke | R1 | smoke_p3split (folds equal Python's on the fixture: checks/oracle_fixtures/model_selection) | M |
| E0 META-CORE | the common admission, the ENSEMBLE route row (3.4), the two `xt_ref` reads (core/ensemble_member.mojo:1746, :1828) on the plan's glue | the E0 files of 7.0 | R1 | a native check: a META state built by meta_admit with no Python image loaded fits (checks/native_tests, new file) | M |
| E1a META-VOTE | VotingClassifier / Regressor, StackingClassifier / Regressor, MultiOutputClassifier / Regressor, OneVsRestClassifier, CalibratedClassifierCV | new core/meta_admit_vote.mojo, core/schema/ensemble_vote.json, smoke | E0's contract (this spec) | smoke_p3vote (each with nested handles; the Python fallback list of 3.2 item 4: served or refused in words) | L |
| E1b META-BOOST | BaggingClassifier / Regressor (with the batched route), AdaBoostClassifier / Regressor | new core/meta_admit_boost.mojo, ensemble_boost.json, smoke | E0 | smoke_p3boost | L |
| E1c META-SEARCH | GridSearchCV, RandomizedSearchCV: grids, scorers, cv (SPLIT handles, explicit folds), refit, multi-metric | new core/meta_admit_search.mojo, ensemble_search.json, smoke | E0, N-SPLIT | smoke_p3search (cv_results_ against a stored fixture) | L |
| E1d META-SELECT | RFE, IterativeImputer | new core/meta_admit_select.mojo, ensemble_select.json, smoke | E0 | smoke_p3select | M |
| F0 FUNCTION-CORE | the function route table, the call body, the RESULT store, the C runner | the F0 files of 7.0 | R1 (function schema reader) | function_smoke.c replays a two-function fixture (r2_score, roc_curve) | L |
| F1 FN-METRICS | the 69 metrics (log_loss's typed entry) | core/schema/functions/metrics.json, new core/metrics_log_loss_entry.mojo, function_conformance_metrics.json | F0's contract | function_smoke.c: the 69 cases against checks/oracle_fixtures | M |
| F2a FN-STATS | stats 8 (a typed entry), prep functions 8 (a typed entry); move bindings/prep_markers_run.mojo to x_prep/ (Q11) | functions/{stats,prep}.json, new x_prep/stats_entry.mojo, x_prep/prep_fn_entry.mojo, core/function_rows_f2a.mojo | F0 | function_smoke.c, 16 cases | L |
| F2b FN-SURVSC (audit: split from F2) | survival functions 8 (the survival host typed entry), scorecard 10 | functions/{survival,scorecard}.json, new survival/host_entry.mojo, core/function_rows_f2b.mojo | F0 | 18 cases | M |
| F3a FN-LINALG | linalg 18, linalg_fast 6, lowbit 8 (+2 CU), matmul (typed entries for qr / eigh / svdvals / svd, sequenced by the door today) | functions/{linalg,linalg_fast,lowbit}.json, new gemm/linalg_fn_entry.mojo, core/function_rows_f3a.mojo | F0 | 33 cases | L |
| F3b FN-FFTDEC (audit: split from F3) | fft 18, decomposition functions 7 (a typed entry for the door-sequenced decompositions) | functions/{fft,decomposition}.json, new x_decomp/fn_entry.mojo, core/function_rows_f3b.mojo | F0 | 25 cases | M |
| F4 FN-SIGNAL | signal 26, image 7, medimg 21, neuralops 16 | functions/{signal,image,medimg,neuralops}.json | F0 | 70 cases | L |
| F5 FN-SCI | astro 28 (+4 CONST), mcrisk 20, portfolio 4 (+result), optimize 3 (+4 CU, programs), pde 7, pharmadev 4, pharmacometrics 5 (read_nmtran is N-NLME's) | functions/{astro,mcrisk,portfolio,optimize,pde,pharmadev,pharmacometrics}.json, core/function_rows_f5.mojo | F0 | 71 cases | L |
| F6a FN-CONFCAUSAL | conformal 10, causal 9, resample 5 (+3 CU, 4 CONST); host typed entries for conformal and causal | functions/{conformal,causal,resample}.json, new conformal/host_entry.mojo, causal/host_entry.mojo, core/function_rows_f6a.mojo | F0 | 24 cases | L |
| F6b FN-BAYESCHEM (audit: split from F6, which wrote five families' host entries) | bayes 4, chem 6 (+1 CONST), geostat 2; host typed entries for bayes, chem, geostat | functions/{bayes,chem,geostat}.json, new bayes/host_entry.mojo, chem/host_entry.mojo, geostat/host_entry.mojo, core/function_rows_f6b.mojo | F0 | 12 cases | M |
| F7 FN-GRAPH | graph 12, ann 3, manifold 2 | functions/{graph,ann,manifold}.json, new spectral/fn_entry.mojo | F0 | 17 cases | M |
| F8 FN-MSEL | split_descriptor, default_folds, train_test_split, check_cv, get_scorer, get_scorer_names; make_scorer as a scorer SPEC (CU, audit: was AO); move bindings/msel_cv_run.mojo to core (Q11) | functions/model_selection.json, new core/msel_fn_entry.mojo, new core/schema/scorer.json (the make_scorer SPEC estimator) | F0, N-SPLIT | 7 cases | M |
| F9 FN-RUN | runtime 10 (numeric_mode, vendor, gpu_arch, gpu_arch_how, runtime_report, digest, and the four numeric profile functions: numeric_profile, set_numeric_profile, numeric_profiles, numeric_profile_measured; audit: LM3 listed the profiles too), host_model / host_predict / host_predict_proba, kpss_test, select_d | functions/{runtime,host,tsa}.json, new core/runtime_fn_entry.mojo, tsa/fn_entry.mojo | F0, S1 (host_model reads archives) | 15 cases | M |
| S1 SAVE-LOAD | `mojolearn_model_save` / `_load` / `_format` bodies for the 33 core formats + the 7 Python-only tags; O3 (the fitted shape after an import) | new core/archive_member_*.mojo (one per format group) | M-DIGEST's fixtures; R1 | smoke_p3save: every Python-saved fixture file (committed under capi/tests/fixtures/archives/, written once by the orchestrator) loads and predicts its stored predictions; save -> load keeps the digest | L |
| NN0 NN-DESIGN | the neural / LM surface design of 5.2, with the per-call cost rows | docs/plans/C_LIBRARY_NN_SURFACE.md (new) | this spec | Andrew's decision (Q4) | M |

### 7.2 Wave 2: after wave 1 is merged (one merge, one gate: AGENTS.md "Nothing piecemeal")

| lane | scope | owns | depends on | deciding test | size |
|---|---|---|---|---|---|
| W1 ABI9-WIRE | ABI 9: the value kinds 8 / 9 and `handles`; `mojolearn_estimator_set_params` / `_get_param` / `_grid` / `_folds`; `mojolearn_member_call_named` (keywords, several outputs, X-less); RESULT handles; list / text attributes; sparse X; `mojolearn_function_*`; `mojolearn_model_*`; `mojolearn_core_version`; the new family numbers of 7.0; every wave-1 lane's rows dispatch line (member and function rows) and smoke include; O1 (the schema record in the state entry: no lock and no scan per call) | the W1 files of 7.0 | every wave 1 lane | `check_capi_header.py` rc 0; `pixi run capi-build && pixi run capi-smoke` PASS with every smoke file; function_smoke.c PASS; L40S identical and fast builds and smokes; digests of the host and the L40S equal | L |
| E2 META-FN | cross_val_score, cross_validate, cross_val_predict, validation_curve, learning_curve, permutation_test_score over estimator handles | functions/model_selection_cv.json, new core/msel_cv_entry.mojo | E1c, F0, W1 | 6 cases against checks/oracle_fixtures/model_selection | M |
| E3a META-CAUSAL | CAUSAL family (2 NM + 5 META + OverlapResult as a result) | new causal/causal_member.mojo, core/schema/causal.json, rows, smoke | E0, F6a (causal host entry), W1 | smoke_p3causal against checks/oracle_fixtures/causal | L |
| E3b META-CONFEXPL (audit: split from E3, three new families) | CONFORMAL (4 META), EXPLAIN (3 META) families | new conformal/conformal_member.mojo, xtrees/explain_member.mojo, schemas, rows, smoke | E0, F6a (conformal host entry), W1 | smoke_p3confexpl against checks/oracle_fixtures/conformal | L |
| P1a MULTI-GPU-CLASSICAL | parallel_classical's 22 functions (drivers into core; devices as a value) | new core/parallel_classical_fn_entry.mojo, functions/parallel_classical.json, core/function_rows_p1a.mojo | F0, W1 | function cases on a two-GPU box (RUN OWED: a two-L40S pod) | L |
| P1b MULTI-GPU-REST (audit: P1 split in three) | parallel_ensemble 6, parallel_forecasting 4, parallel_gaussian_process 2, parallel_graph 2, parallel_preprocessing 2, parallel_model_selection 1 (17 FN); DistributedIVFIndex, ParallelForestPredictor, ParallelQueries, ReferenceShardedNeighbors (4 NM) | new core/parallel_fn_entry.mojo, core/parallel_member.mojo, functions/parallel.json, core/function_rows_p1b.mojo | F0, W1, E2 (cross_val_score's units) | as P1a | L |
| P1c CROSS-VENDOR | cross_vendor (Coordinator, Worker, ordered_fold, fold_pair, state_hash, BatchFeed, LearningRateTable; PROTOCOL is manifest data, R2's), ParallelByteLanguageModelTrainer (3 NM, 3 FN, 2 CU), per Q5 | new core/cross_vendor_*.mojo, functions/cross_vendor.json, schema, rows, smoke | F0, W1, Q5 | an NVIDIA and an AMD library in one process agree step by step (RUN OWED: the boxes Q5's answer names) | L |
| NN1 PROGRAM | ops.Session / Program / BatchSource / gradcheck as PROGRAM handles; program values for 5.3 | per NN0 | NN0, W1 | program conformance: a captured fixture program runs and its gradient equals checks/oracle_fixtures/blocks | L |
| NN2 LAYERS | Sequential, UNet, LanguageModel, the 22 layers, SCVI, the 10 optimizers and 6 schedulers (SPEC), training.Generator, the 20 functions of the NN rows other than ops.gradcheck (NN1's) plus importers.onnx.read (audit: "the 21 functions" counted gradcheck twice); the sequence estimators' lr_schedule (2.4: sequence/sequence_member.mojo and sequence.json are NN2's for that item in wave 2). NN2b: `importers.supported_ops` answers, and import_model refuses by, the ONNX rows of core/import_formats_table.mojo (5.6), never a list of its own | per NN0 | NN1 | blocks fixtures (runner and box named by NN0) | L |
| NN3 BLOCKS | Mamba1/2/3 blocks and states and decode sessions, TransformerBlock / State / DecodeSession | per NN0 | NN1 | blocks fixtures | L |
| LM1 TOKENIZE | BpeTokenizer (GPT2Tokenizer: Q15), BpeVocabularyTrainer, TrainedBpeVocabulary, lm_corpus (2 NM + 3 FN) | per NN0 | NN0 | tokenizer fixtures | M |
| LM2 BYTE-LM | SmallByteLanguageModelTrainer, LanguageModelTrainer, LanguageModelInference, the two configs, checkpoints | per NN0 | NN1, LM1 | byte-LM fixtures | M |
| LM3 HF-MODELS | models.* (CausalLM, CausalLMState, GenerationStream, Checkpoint, SafetensorsFile, Tokenizer, HFConfig, ModelPlan, catalog, plan_for, verify_catalog_entry), models.safetensors.TensorInfo, models.tokenizer.pattern_name / pretokenize, models.ParallelCausalLM (audit: unowned before; its worker processes become core's per Q5's answer). LM3 reads the model types, option matrix, layer tables, safetensors dtypes, tokenizer patterns and byte-LM row from core/import_formats_table.mojo (5.6) and adds no copy of them (the 8 constants and FAMILIES are already generated rows) | per NN0 | NN3, LM1 | a catalog model's generation equals its stored tokens | L |
| W2 WIRE-2 (audit: new) | the wiring of wave 2's own lanes: their family numbers (NN0's), member and function rows dispatch lines, smoke includes and runners, the manifest entries; nothing else | the W1 files of 7.0, after every other wave-2 lane is merged | every other wave-2 lane | as W1: `check_capi_header.py` rc 0; capi-build and capi-smoke PASS with every smoke file; function_smoke.c PASS; L40S builds and smokes; host and L40S digests equal | M |

### 7.3 Wave 3: the language adapters (after W1; each one lane: one generator template + a small runtime + the conformance runner)

| lane | template | runtime (hand-written, small) | runner | deciding test |
|---|---|---|---|---|
| A-R (update) | tools/ops/adapter_templates/r_template.py: META values, functions, results, list attributes, set / get params, save / load bytes; O5 (partial_fit, rank-3 X: r_template.py:201) | r/mojolearn/src glue | r/mojolearn tests replaying capi/tests/conformance.json and function_conformance.json | PASS on the CPU library |
| A-MOJO (update) | mojo_template.py, the same | mojo_api/member.mojo | mojo_api/tests | PASS |
| A-CPP | new cpp_template.py: a header-only C++17 wrapper, RAII handles (destructor = mojolearn_member_free / _result_free), exceptions from the refusal text | capi/cpp/mojolearn.hpp runtime | capi/cpp/tests/conformance.cpp | PASS |
| A-RS | new rust_template.py: a `-sys` crate (bindgen of the header) and a safe crate (Drop frees, Result<T, Error> carries the text) | rust/mojolearn-sys, rust/mojolearn | `cargo test` replaying the conformance JSON | PASS |
| A-GO | new go_template.go.py: cgo package; finalizers free; `error` from the text | go/mojolearn | `go test` replaying the JSON | PASS |
| A-JL | new julia_template.py: `ccall` wrappers, finalizers, column-major arrays passed as they are (MOJOLEARN_LAYOUT_COLUMN_MAJOR) | julia/Mojolearn.jl | `Pkg.test` replaying the JSON | PASS |

### 7.4 Wave 4: the Python pass (last; AGENTS.md:226-232)

| lane | scope | deciding test |
|---|---|---|
| PY0 RUNTIME | tools/ops/adapter_templates/python_template.py and the ctypes runtime: one library per column and mode loaded at import, handles freed by finalizers, `mojolearn.Array` over core-written buffers (no copy), the scikit-learn surface generic over the manifest (get_params / set_params through the C calls, clone, `__sklearn_tags__`, pickling through `mojolearn_model_save` bytes), refusal text -> exception class by its prefix | the generated classes of one family pass that family's existing pytest |
| PY1..PY8 FAMILY SWITCH | per group (1 linear + SGD + SVM, 2 trees + boosting + META, 3 neighbors + cluster, 4 decomposition + manifold, 5 preprocessing + selection, 6 sequence + MLP + CNN + forecasting, 7 the function modules, 8 the new families and the neural surface): the family is served by the generated adapter; its hand-written doors (bindings/member_<family>_boundary_door.mojo, the *_door / *_unpack / *_pack files) are DELETED in the same change | the family's pytest; `tools/ops/wheel_verify_smoke.sh` (verify works and can fail: AGENTS.md:275-293) |
| PY-DEF | the Python surface defects below that are not removed by the switch itself | each defect's test |

The Python surface defects collected so far (one table; P1-P27 are SCHEMA_READER_SPEC.md:1182-1210, cited not
copied; the rows after them are new):

| # | finding | file:line | standing answer |
|---|---|---|---|
| P1-P27 | `device` missing from 18 signatures; parameters accepted and never read; ExtraTreesClassifier any str is 'balanced'; forest checks at construct; GBDT / IsolationForest host entries copied into bindings; numeric_mode wordings; GMM default route; samplers' random_state None; spectral shape texts; KMeans init=None / float / bool; RobustScaler texts name MaxAbsScaler; encoder params checked twice; MLP hidden_layer_sizes str; Theta `model`; season_length; ARIMA maxiter 0; Agglomerative linkage default (ANDREW'S CALL); HDBSCAN / TargetEncoder marks; the Cs grid in the door; DA dead words; CNN docstring; GPR alpha default; PolynomialFeatures / Binarizer NaN; LabelBinarizer / KBins bools; partial_fit positional classes; deviance target order; LogisticRegression weight text | SCHEMA_READER_SPEC.md:1184-1210 | as written there |
| P28 | the x_prep image-word constants live in bindings/_mojolearn_x_prep.mojo; core restates them (two copies) | bindings/_mojolearn_x_prep.mojo:201, :214, :397; core/member_route_rows_fam2f.mojo `_FAST_UNIQUE` (fam2-f-RESULT.md:104-106; afam2-f-RESULT.md:46-53) | the bindings import them from x_prep/image_words.mojo; the door's copies deleted |
| P29 | `prep_route_flags` lacks PREP_ROUTE_MAXABS_DIRECT; a duplicated check in the prep door | bindings/member_prep_route_unpack.mojo:137; bindings/member_prep_boundary_door.mojo:168-169 (afam2-f-RESULT.md:52-53) | add the flag; delete the duplicate |
| P30 | the GPR door still writes word 7; the DA door writes dead words 7-9 and 11 | bindings/gpr_member_public_door.mojo:228, :374; bindings/member_discriminant_boundary_door.mojo:145-148 (afam2-b-RESULT.md:39; P20) | delete with P20 |
| P31 | a Python identical UMAP in a process whose default is 'fast' starts on the fast image (the second image labelled with the package default) | core/member_route_rows (afam2-e-RESULT.md D3, `_umap_init_images` :181) | the image of the estimator's own mode |
| P32 | IncrementalPCA on the GPU: the door clears RESIDENT under a NumPy output context; C keeps the resident copies | bindings/member_xdecomp_boundary_door.mojo:4058 (afam2-e-RESULT.md D4) | one rule in core; the door's branch deleted |
| P33 | locals named `read` remain in bindings/ (removed from the language) | `rg -n '\bvar read\b' bindings` (audit-wire-RESULT.md F5) | rename |
| P34 | `digest_` and the C digest hash different fields | audit-wire-RESULT.md 4a, O2 | one digest (M-DIGEST) |
| P35 | SelectKBest: C encodes y before refusing score_func; Python refuses score_func first | afam2-f-RESULT.md:67-69 (capi/tests/smoke_fam2f.h:780; core/member_host_door.mojo:386, :402 at that time) | the Python order, in core (R1) |
| P36 | random projections' inverse_transform without compute_inverse_components refused (scikit-learn returns the pseudo-inverse) | cfix-e-RESULT.md:133; audit-wire-RESULT.md section 5 | compute it in core (M-XDEC), both adapters |
| P37 | DictionaryLearning family: positive_code read by int() for lasso coding and by truth elsewhere | bindings/member_xdecomp_boundary_door.mojo:4484, :4487, :4601 (afam1-e2-RESULT.md F1) | the schema's truth reading |
| P38 | IncrementalPCA whiten, the DL coding options, SparsePCA ridge_alpha, LDA total_samples are refused at transform / partial_fit, not at fit | afam1-e2-RESULT.md F2 | the schema's stages, as written |
| P39 | MiniBatchSparsePCA accepts a callback and never calls it | afam1-e2-RESULT.md F3 | refuse in words (AGENTS.md:148-152) |
| P40 | FastICA fun_args alpha outside [1, 2] refused only for a dict | afam1-e2-RESULT.md F4 (:435) | with the dict reading (M-XDEC) |
| P41 | MinCovDet / EllipticEnvelope support_fraction as a str repeats the string | afam1-e2-RESULT.md F5 | refuse by kind |
| P42 | FactorAnalysis noise_variance_init as a str becomes one value per character | afam1-e2-RESULT.md F6 | refuse by kind |
| P43 | EllipticEnvelope score_samples / decision_function documented float64, return float32 | afam1-e2-RESULT.md F7 (`_mcd_unfilled` :3492) | fix the docstring or the dtype (the reference returns float64) |
| P44 | LatentDirichletAllocation n_components=0 ZeroDivisionError | bindings/lda_native_door.mojo:147 (afam1-e2-RESULT.md F8) | refuse in words |

### 7.5 What the orchestrator runs at each merge (lanes run nothing)

| after | step | command | must give |
|---|---|---|---|
| wave 1 | generators | `python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_function_schema.py && python3 tools/ops/gen_adapters.py`, each `--check` | rc 0 |
| wave 1 | -O0 compile check | `bash tools/compile_slot.sh bash tools/ops/core_only_build.sh --stage-only capi/mojolearn_core_capi.mojo` | compiles; no adapter in the closure |
| wave 1 | merge checks | `bash tools/ops/merge_checks.sh <logdir>` | all pass |
| wave 2 (W1) | the C library and every smoke | GitHub build, then `pixi run capi-build && pixi run capi-smoke` and the function runner on the CPU column; `bash tools/ops/capi_build.sh --target sm_89 --mode identical` (and fast) + `capi_smoke.sh` on the L40S | PASS; host and L40S identical digests equal |
| wave 2 (W2) | the C library and every smoke again, with wave 2's lanes | as W1 | as W1 |
| each adapter | its runner | as 7.3 | PASS |
| each Python lane | pytest of the family; `tools/ops/wheel_verify_smoke.sh` | PASS; verify works and can fail |

The deciding test of the whole pass 3: after W2, every row of section 1.6 that is not MOD, AO or CONST is reached by a
C conformance case (a member smoke case or a function case), and the counts of section 2 are 0 c_pending, 0 refused
values and 0 unlent aux arrays.

### 7.6 Count

Wave 1: 48 lanes (R1, R2, 16 M (M-SVM split from M-MIX), 10 N (N-RAND split from N-GEO), E0, E1a-d, 13 F (F0, F1,
F2a/b, F3a/b, F4, F5, F6a/b, F7, F8, F9), S1, NN0). Wave 2: 14 (W1, E2, E3a/b, P1a/b/c, NN1-3, LM1-3, W2). Wave 3: 6
adapters. Wave 4: 10 (PY0, PY1-PY8, PY-DEF). **78 lanes**, each followed by its audit lane. (Audit: this line said
"43 + 11 + 6 + 10 = 70"; its own lists held 43 + 10 + 6 + 10 = 69.)
Every name of section 1 has an owner: MP 15 (M-GBDT 5, M-HDB 1, M-NBR 4, M-PREP 3, M-XNB 2); META 28 (E1a 8, E1b 4,
E1c 2, E1d 2, E3a 5, E3b 7); FN 459 (F1 69, F2a 16, F2b 18, F3a 33, F3b 25, F4 70, F5 71, F6a 24, F6b 12, F7 17, F8 6,
F9 15, N-NLME 1, M-HDB 3, M-GBDT 1, E2 6, P1a 22, P1b 17, P1c 3, NN1 1, NN2 21, LM1 3, LM3 5); NM 147 (N-SURV 10,
N-SEQSS 7, N-MIXBAYES 4, N-NLME 1, N-GEO 5, N-RAND 8, N-FCST 9, N-GRAPH 5, N-SIGSPEC 7, M-XCL 3, M-NBR 4, M-PREP 2,
M-TREES 3, M-GBDT 1, E3a 2, NN1 3, NN2 43, NN3 8, LM1 6, LM2 3, LM3 6, P1b 4, P1c 3); CU 75 (M-GP 6, NN3 4, LM2 2,
LM3 4, N-SPLIT 19, N-SEQSS 7, E3a 1, N-MIXBAYES 19, P1c 2, F3a 2, F5 5, F6a 3, F8 1); CONST 49 (R2: manifest
constants; W1: `__version__`); AO 9 (the Python pass keeps them; each adapter has its idiom); MOD 53 (each adapter's
layout); MS 143 (their remaining gaps: section 2's lanes; their Python doors: PY1-PY8).

---------------------------------------------------------------------------------------------------------------------

## 8. OPEN QUESTIONS FOR ANDREW (each with a recommendation)

| Q | question | recommendation |
|---|---|---|
| Q1 | How does a C caller name a nested estimator: a state handle, or a nested (name, params) tree? | A state handle (3.3): prefit models need fitted state, the handle already carries validated finals, nested META needs no recursive encoding, every adapter already holds handles. |
| Q2 | User-supplied functions in C: captured ops programs only, or also C function pointers with a context? | Programs only (5.3): every user function the product takes today is already a captured program, and every other callable parameter is refused or names one of Mojolearn's own functions (audit, 5.3); a callback breaks "the core makes no call into a language" (AGENTS.md:214-216), cannot run inside a device kernel, and would not give the same bits in every language. |
| Q3 | No public Pipeline, ColumnTransformer, FeatureUnion, TransformedTargetRegressor (3.1); the PIPELINE family (41) is a placeholder. Add them? | Yes, as PIPELINE kinds with the handle form, one lane (E1e) in wave 2: a scikit-learn user expects them ("Parameters are what people expect"); it is a new capability, so it is your decision. |
| Q4 | The neural and language-model surface (120 names): a PROGRAM handle surface with layers as program builders, or members per block? And are the Hugging Face models and the byte-LM trainers in scope for every language? | Program handles (5.2 (a)); in scope (AGENTS.md:226-228: "every algorithm and public operation"). The NN0 design lane writes it for your decision. |
| Q5 | Mixed-vendor execution (cross_vendor Coordinator / Worker): one library is one column, so where does the coordination live? | In core: the CPU library loads the column libraries it coordinates (by their C ABI) and runs the protocol; no adapter holds it (AGENTS.md:222-225). |
| Q6 | RandomizedSearchCV `param_distributions` with distribution objects: accepted today? and their C form | Not established by reading. If accepted: named distribution SPEC values (uniform, loguniform, randint, ...) made by new_named and passed in `mojolearn_estimator_grid`. |
| Q7 | GP kernel algebra (`k1 + k2`, `k1 * k2`): supported today? | Not established by reading. If supported: Sum / Product SPEC kernels taking two kernel handles. |
| Q8 | `set_numeric_mode` in another language: an adapter-side default choosing which library a construction uses, or a core default? | Adapter-side (AO): the numeric mode is the library's (capi/mojolearn_core.h:65-79), there is no process default in the core to set. Audit: `set_numeric_profile` (__init__.py:90) also sets a Python process default (the transformer models' inference profile) yet is kept FN under F9; the same answer should decide it: adapter-side (then AO) or a core default (then F9). |
| Q9 | New member family numbers: take the two spares (44, 45) first, then 46 onwards, MOJOLEARN_FAMILY_COUNT growing? | Yes; numbers are never reused (capi/mojolearn_core.h:257), the spares have never been used. |
| Q10 | audit-wire-RESULT.md A1: the per-call named-slot fetch in `member_state_at` | (a) as recommended there: keep it until Mojo has a library-local static (ask M1); W1 removes the far larger cost O1 (the locked scan per call). |
| Q11 | Python-free RUN modules still under bindings/ (bindings/msel_cv_run.mojo, bindings/prep_markers_run.mojo, and any other found) must move to core for the C library; the move changes one import line in a Python door, which AGENTS.md:229-231 says pass work does not edit. | Allow import-path-only edits of doors for a move (as SPLIT step 2, 9bcc888f24, did); no door logic changes. |
| Q12 | `make_scorer` in other languages | Audit: make_scorer takes only Mojolearn's own metrics (model_selection.py:1247-1248), so it is a scorer SPECIFICATION (metric name, response_method, greater_is_better, keywords) with the same meaning in every language: a SPEC estimator made by new_named and passed as a `scorer` value (3.3), owner F8 (kind CU, no longer AO). |
| Q13 | statsmodels-style Results objects (GEEResults, MixedLMResults, UnobservedComponentsResults) and Python's result classes of functions | Results are the fitted state's attributes; function results are RESULT handles read by name (4.2). |
| Q14 | Constants (49) in other languages | Manifest data each generator turns into its language's constants; no C symbols. |
| Q15 | GPT2Tokenizer (deprecated since 2026-09-18, __init__.py:632-635) in other languages | Not offered outside Python. |
| Q16 | `parallel_training.ordered_sum_gradients` (parallel_training.py:209) is reachable but in no `__all__` | Not established whether it is meant public; recommend adding it to the module's `__all__` (and so to C through P1) or renaming it private. |
| Q17 | Is `linalg_fast.to_bf16` (the native `fast_to_bf16`, linalg_fast.py:61) the same function as `linalg.to_bf16`? | Audit, by reading: no for to_bf16 / from_bf16 (linalg.py:98-99 binds the `public_fast_*` exports, linalg_fast.py:61-62 the `fast_*` ones); matmul_bf16 is `fast_matmul_bf16` on both, read from two loaders (linalg.py:93 `_load_selected_linalg`, linalg_fast.py:69 `_load`): a run decides that one. Either way both public paths get a C name. |
| Q18 | Which META configurations fall back to the Python door today (3.2 item 4)? | A run that logs every `_admit_nested` False across the META tests (bindings/member_ensemble_boundary_door.mojo:410-492) before E1 starts; each fallback is then served or refused in words by E1. |
| Q19 | `check` and `recipe` (verify tooling a user calls) in other languages | Python only (AO): verification tooling is not the core (AGENTS.md:275-283). |

---------------------------------------------------------------------------------------------------------------------

## 9. THE CONTRACT AS IMPLEMENTED (R1, E0, F0, R2; made one by lane RECONCILE)

Written by lane P3-R1-AUDIT (2026-12-06) from the code of lane/p3-r1-audit (lane R1 READER-3's 8d2d120d92 plus the
audit's fixes); made ONE contract by lane RECONCILE (lane/p3-reconcile, after the merge of R1, E0, F0, R2, NN0,
DECISIONS and their audits on lane/pass3 3ea2819e7a): 9.2-9.5 below are the reconciled contract (no mismatch rows
left), 9.6 the items still open with their owner lane. Sections 2.2-2.6, 3.3 and 4.3 name the grammar KEYS; the
struct fields, constants and core functions below are the names the core DECLARES, and every other lane (R2's
generator, W1's C decoding, E0 / E1*, F0 / F*, the member lanes) uses them exactly. The code is the source when this
text and the code differ. Line numbers in 9.1 are those of lane/p3-r1-audit (search the names: later lanes moved
them).

### 9.1 The fourteen declarations (R1's D1-D14)

| D | what | declared as (file:line) |
|---|---|---|
| D1 | numbering | `available_when` is called C45 in 3.3 above; SCHEMA_READER_SPEC.md's C45 is the digest's members. Code comments say "C45 of the pass-3 spec". A label only. |
| D2 | value kinds | core/member_schema_types.mojo:33 `SCHEMA_VALUE_ESTIMATOR = 8`, :36 `SCHEMA_VALUE_ESTIMATOR_LIST = 9`, :37 `SCHEMA_VALUE_KINDS = 10` (was 8), :39 `SCHEMA_HANDLE_DROP = -1`, :40 `SCHEMA_HANDLE_PASSTHROUGH = -2`. `SchemaValue` (:296) gains `handles: List[Int64]` (:311) and `nested: List[SchemaNested]` (:312) and the initializer `SchemaValue(kind, var handles: List[Int64], var keys: List[String])` (:366): an ESTIMATOR has `integer` = its handle, a LIST `integer` = n and `keys` its n names (empty: an unnamed list). `struct SchemaNested` (:257): `handle: Int64, family, kind, index, role, mask, fitted: Bool, name: String`, initializers `SchemaNested()` (family -1: 'drop' / 'passthrough') and `SchemaNested(handle, family, kind, index, role, mask, fitted, var name)`; filled ONCE per construction by the resolver (W1's C decoding, through `member_host_nested`, D10) BEFORE the reader runs; `value.text` is an optional display for {repr}. |
| D3 | readings C46-C51 | :65 `SCHEMA_ESTIMATOR = 16`, :66 `SCHEMA_ESTIMATOR_LIST = 17`, :67 `SCHEMA_PARAM_GRID = 18`, :68 `SCHEMA_SCORER = 19`, :69 `SCHEMA_CV = 20`, :70 `SCHEMA_PROGRAM = 21`. `SchemaParam` fields (:520-534): `est_roles: List[Int]` (SCHEMA_ESTIMATOR_* CODES, empty: any role), `est_role_text: String`, `est_needs: List[String]`, `est_need_texts: List[String]` (aligned with est_needs), `est_default_name: String`, `est_default_keys: List[String]`, `est_default_values: List[SchemaValue]`, `est_prefit: Bool`, `est_prefit_when: Int` (a cond index, -1 none), `est_named: Bool`, `est_allow_drop: Bool`, `est_allow_passthrough: Bool`, `grid_distributions: Bool`, `scorer_multi: Bool`. Placeholders {nested} (the nested class) and {role} (its role word, `schema_role_name` :166) in the role / need texts, besides the common ones. Capability names of `needs` (core/member_schema.mojo:1450 `schema_need_mask`): fit, predict, predict_proba, decision_function, score, transform, inverse_transform, partial_fit, score_samples, sample_weight, classifier, multi_output, coef_, feature_importances_, export, import, return_std; any other name is refused in words. The wrong-kind refusal of these readings is the param's `enum_text` when given, else the reader's words (member_schema.mojo:1548 `_nested_reading`). A cv 'prefit' is a `spellings` entry; a cv int is range-checked by the param's has_low / low / low_text. A nested value given to a param of any other reading is refused: "TypeError: {estimator}: <p>={repr} is an estimator, which <p> does not take". |
| D4 | roles | :162 `SCHEMA_ESTIMATOR_SPEC = 6` ("spec"), :163 `SCHEMA_ESTIMATOR_SPLITTER = 7` ("splitter"). A scorer value's roles default to [SPEC], a cv value's to [SPLITTER], when `est_roles` is empty. |
| D5 | value forms the spec did not fix | several scorer names: one TEXT joined by chr(31) (needs `scorer_multi`); a dict name -> make_scorer spec: a NAMED ESTIMATOR_LIST of role-spec handles; a program: a non-empty TEXT (its saved file's path). A dict name -> scorer NAME has no form. |
| D6 | param_grid and folds | a SCHEMA_PARAM_GRID param is never a missing required argument; given by name: "TypeError: mojolearn core C API: pass <p> through mojolearn_estimator_grid". core/member_host_door.mojo:925 `member_host_grid(mut record, grid: Int, key: String, values: List[SchemaValue])` (empty candidates: "ValueError: Parameter grid for parameter {repr(key)} need to be a non-empty sequence.", bindings/msel_parameter_grid_door.mojo:37); :973 `member_host_folds(mut record, fold, train: Int, n_train, test: Int, n_test)` (int64 row numbers, folds in order 0, 1, ...). Record fields core/member_schema_state.mojo:84-91: `grid_dicts`, `grid_keys`, `grid_counts`, `grid_values` (end to end), `fold_train: List[Int64]`, `fold_train_ends`, `fold_test: List[Int64]`, `fold_test_ends`. |
| D7 | available_when | `SchemaMethod.available_when: Int` (types :861, a cond index of the estimator, -1 always) and `available_text: String` (:863; "" gives "AttributeError: '<Est>' object has no attribute '<method>'"). Decided ONCE at construction (member_schema.mojo:1906 `schema_cond_holds(e, which, keys, values)`) and refused through the pending-method list, before the call's keywords (member_host_door.mojo:694 `_pending_refuse`). set_params (W1) must rebuild the record to decide it again. |
| D8 | several outputs | `SchemaMethod.out_names: List[String]`, `out_dtypes: List[Int]` (MEMBER_*), `out_ranks: List[Int]` (0 / 1 / 2), `out_blocks: List[Int]` (types :868-871; empty: the one output `output` / `output_dtype` of every method before ABI 9). Output 0 is the call's dst, output 1 the member's `call.y` (in out_dtypes[1]); a method that reads y has no second output (refused in words); no third output view. |
| D9 | RESULT | types :210 `SCHEMA_OUTPUT_RESULT = 3` (a method's `output`); output k of such a method is the member's export block `out_blocks[k]`, read right after the call. AUDIT CHANGE: copied once into the ONE result type, core/result_store.mojo `ResultArray` (lane F0), by core/member_result.mojo `member_result_array(var name, view: MemberMatrix, rank: Int) -> ResultArray` (rank from out_ranks[k]; a vector is n x 0); R1's second type `MemberResult` is deleted. The caller mints the list: `result_mint(-1, arrays^)`. |
| D10 | the call | member_host_door.mojo:841 `member_host_call(plan, record, operation, mut call, keys: List[String], values: List[SchemaValue], second: MemberMatrix, mut result: List[ResultArray])` (AUDIT CHANGE: was `mut result: MemberResult`); a call with no keywords, no second output and no RESULT is `member_host_apply`'s body (`_apply` :704) at its cost. Method keywords pack into the method's option words and are SUMMED with the record's call words (as a fit's): GEN keeps call_option and method option indexes disjoint. X-less: SCHEMA_INPUT_NO_X on a non-fit method; the record keeps (op, query) in `no_x_ops` / `no_x_queries` (state :80-81, `no_x(op, query)` :151); RESULT methods in `result_ops` / `result_queries` (:82-83, `returns_result` :159). :909 `member_host_nested(plan, state: Int, record, handle: Int) -> SchemaNested` (its `fitted` from one shape read). |
| D11 | aux lending | `SchemaEstimator.aux_lent: Bool` (types :1092; JSON "aux_lent": true, default false: false keeps the construction refusal "NotImplementedError: mojolearn core C API: <Est> takes an array parameter the member reads as an auxiliary buffer, which the C path does not lend yet", word for word as before). True: member_host_door.mojo:999 `_aux_copy` makes the state's own float32 copy at construction (record `aux: List[Float32]`, `aux_parts: List[Int]` = per array [aux index, first word, rows, cols], state :78-79), :1024 `_aux_lend` lends it at every FIT / PARTIAL_FIT with MEMBER_SEEDS_LENT as ONE dense view (one array in its rows x cols, a vector 1 x n; several end to end 1 x total). AUDIT CHANGE: the view goes to `call.eval_x` for role regressor / classifier, else to `call.y`, by the schema role (was: by whether the caller passed a y). |
| D12 | list / text attributes | types :241 `SCHEMA_ATTR_LIST = 15` (item i = export block `block + i * list_step`, dtype `list_dtypes[i]` or `dtype`; count `list_count` > 0, else the float64 word SCALARS[`list_count_at`]), :244 `SCHEMA_ATTR_TEXT_CODES = 16` (the block's float64 / int32 codes printed as `texts[code]`, a NUL after each); `SchemaAttribute` fields `list_count`, `list_count_at`, `list_step` (default 1), `list_dtypes`, `texts` (:913-917); :212 `SCHEMA_DTYPE_TEXT = 5`. core/member_schema_run.mojo:317 `schema_attribute_items(plan, record, state, e, which) -> Int` (-1: not a list), :342 `schema_attribute_item(plan, record, state, e, which, item) -> SchemaAttributeRead`; `SchemaAttributeRead.text: Bool` (:77) marks NUL-ended UTF-8 bytes (dtype MEMBER_U8 inside; the C library answers 5). `schema_attribute_read` of a LIST refuses, naming the two calls. |
| D13 | function schema | SUPERSEDED (9.5, lane RECONCILE): R1's core/function_schema.mojo (`FunctionSchema`, `FunctionArray`, `FunctionOutput`, `function_check` / `_pack` / `_arrays_admit` / `_output_shape`, its `FUNCTION_*` constants), `SCHEMA_PACK_INT 13` / `SCHEMA_PACK_FLOAT 14` and `SchemaPacked.ints` / `.floats` are DELETED (recoverable at 3ea2819e7a). A function is described once, by lane F0's core/function_call.mojo (9.3). What stays of D13: an estimator whose `function` is "" is refused in a FUNCTION's words (member_schema.mojo `_callable`: "TypeError: r2_score() got an unexpected keyword argument 'x'"), and a function's params are read by this reader as F0's call body calls it (core/tests/schema_reader3_suite.mojo `function_case`). |
| D14 | C43 unlabeled | core/member_labels.mojo:134 `member_labels_encode_unlabeled(y, est, mut codes) -> MemberLabels` (-1 is no class; its rows keep code -1), used by `_fit_steps` when `SchemaEstimator.unlabeled`. |

Also: core/member_schema.mojo:1892 `schema_check_param(e, keys, values, j, c_path, at)` checks one parameter ahead of
its stage (P35: SelectKBest's score_func before y; AUDIT CHANGE: a y_by_param estimator's float32 y is now also CAST
after that check, with an int y cast as the Python door's admit_f32 casts it).

### 9.2 E0 with R1 (reconciled)

| what | the contract (file) | lane RECONCILE's change |
|---|---|---|
| a nested handle | E0 resolves each handle itself (core/meta_admit.mojo `meta_nested_of_handle` -> core/member_state_table.mojo `member_state_find(handle)`, the family-free lookup) and clones plan + record; the reader checks `SchemaValue.nested` (filled by W1's resolver through member_host_door.mojo `member_host_nested`). Two readers of one handle with two jobs (the reader's checks; E0's clone) | `member_state_find` added (E0 SHARED NEED 1, its text) |
| a nested state with lent aux arrays (D11) | refused in words: meta_admit.mojo `META_NESTED_AUX` + the class name (C_PENDING: the META's member set fits nested members with NEW words only) | added beside META_NESTED_OPTIONS |
| handle 0 | the reader's words ("<estimator>: <p> names state 0 ...") reach the user (the reader runs first at construction); meta_admit's own text stays as a guard for a caller that skips the reader | none (confirmed) |
| THE NESTED FIT-STAGE CHECKS (E0 SHARED NEED 2) | the META's C owner keeps each nested estimator at construction: core/member_host_door.mojo `member_host_nested_fit(mut record, index, keys, values)` (schema index, the fit stages its params use, a copy of its named values; record fields `nested_index` / `nested_stages` / `nested_keys` / `nested_values`, core/member_schema_state.mojo); the META's fit (`_fit_steps`) runs each nested estimator's FIT, FIT_X, FIT_XY, FIT_DATA checks right after the META's own (`_nested_stage`): one length test for every other state | added; the E1 kind lanes / W1 call `member_host_nested_fit` once per MetaNested before the mint (W1 MUST DO) |

### 9.3 THE FUNCTION DESCRIPTION: F0's, and R1's reader as F0 calls it (reconciled)

| what | the contract |
|---|---|
| the description | ONE: core/function_call.mojo `FunctionLayout` (+ `FunctionArraySpec`, `FunctionOutputSpec`, `FunctionTextSpec`) and `FunctionPlan.params: SchemaEstimator`; the contract table of p3-f0-audit-RESULT.md is the function lanes' one reference. R1's core/function_schema.mojo is deleted (9.1 D13) |
| the generated table | core/function_schema_table.mojo (tools/ops/gen_function_schema.py; also with zero function files): `FUNCTION_SCHEMA_COUNT`, `FUNCTION_SCHEMA_HASH`, `FUNCTION_INDEX_<PATH>`, `function_schema_path(i) -> String`, `function_schema_params(i) raises -> SchemaEstimator` (`SchemaEstimator(<name>, -1, 0, ints + floats)`, `function = ""`), `function_schema_layout(i) raises -> FunctionLayout`; it imports `FunctionLayout, FunctionArraySpec, FunctionOutputSpec, FunctionTextSpec, FUNCTION_DTYPE_*, FUNCTION_RANK_1_OR_2` from core/function_call.mojo and no entry file |
| the params' words | ONE word list (`schema_words_staged_on`) that IS the request's spans: {"int": k} -> SCHEMA_PACK_WORD_BITS k (the entry reads the word's bits as Int64), {"float": k} -> SCHEMA_PACK_WORD at ints + k, {"word": k} (words layout) -> WORD_BITS for an integer reading (int, enum code, truthy, a truncated number) and WORD for a float reading (type number with "float" and no truncate: the float64's own bits; F0 `_put_int` / `_get_int`, settled from the call body), {"address": k} -> SCHEMA_PACK_AUX k (an ARRAY, NUMBERS or list value lent as float64; its element count into an int with `aux_counts`); a fixed int word, `mode_identical` / `mode_fast` as the float64 bitcast of their Int64 |
| `FUNCTION_DTYPE_LABELS` | 64, declared once (core/function_call.mojo); the table imports it |
| `function_output_shape` | one signature: `function_output_shape(plan, which, dims) -> Tuple[Int, Int]` (the flat rows x cols view), and `function_output_extent(plan, which, dims, axis) -> Int` for an axis of a rank > 2 output |
| the result type | core/result_store.mojo `ResultArray` (name, dtype, rank, rows, cols, data, + `shape` for rank > 2), minted by `result_mint`; member RESULT methods fill it through core/member_result.mojo `member_result_array` (R1 audit) |
| stages | the call body checks CONSTRUCT, FIT (before the arrays), FIT_X, FIT_XY (after the shapes), FIT_DATA (after the contents), only those its params use (`FunctionPlan.stages`) |
| the F0 audit's keys (generated) | `dim_params` -> `dim_param_slots` / `dim_fallback` (one per symbol), `texts` -> `FunctionTextSpec(param, slot, length_slot)`, `aux_counts` -> `aux_count_index` / `aux_count_slot`, arrays `cast_from` (a FUNCTION_DTYPE_* mask), `min_rows`, `inplace` (never cast, never optional), outputs `when` {"int": k, "equals" / "not": v} (k a param's int) -> `when_slot` / `when_value` / `when_equal`, `bound` "s * m // d + a" -> `bound_mul` / `bound_div` / `bound_add` (`bound_dim` for a DATA output; an ARRAY output's bound names its shape's first symbol) |

### 9.4 R2's generator with R1's types (reconciled: every row below was R2's to change and is changed; kept as the record of what the table emits)

| R2 (before) | R1 core/member_schema_types.mojo | what was wrong | now emitted |
|---|---|---|---|
| role strings | `est_roles: List[Int]` | name and element type | `est_roles.append(SCHEMA_ESTIMATOR_<ROLE>)` |
| role_text, needs, need_texts, default_estimator*, prefit*, list_named, allow_* | `est_role_text`, `est_needs`, `est_need_texts`, `est_default_name` / `_keys` / `_values`, `est_prefit`, `est_prefit_when`, `est_named`, `est_allow_drop`, `est_allow_passthrough` | field names | R1's names (gen_member_schema.py `reading_lines`) |
| no "splitter" role | `SCHEMA_ESTIMATOR_SPLITTER = 7` | a splitter written "spec" refused by every cv | "splitter": 7 |
| `unavailable_text` | `available_text` | field name | `available_text` |
| output_names / _kinds / _dtypes / _ranks / _when | `out_names`, `out_dtypes`, `out_ranks`, `out_blocks` | names | R1's four lists (`method_pass3_lines`); RECONCILE: the second dst output is refused the labels dtype at generation (the core refuses -1 at every call) and a method output has at most two axes |
| SCHEMA_ATTR_TEXT with a UTF-8 form, `text_names` | `SCHEMA_ATTR_TEXT_CODES = 16`, `texts` | names | `texts` of codes (the UTF-8 form: 9.6) |
| list count in arg0 / arg1 | `list_count`, `list_count_at`, `list_step`, `list_dtypes` | encoding | R1's fields (a count outside SCALARS: 9.6) |
| `SCHEMA_PACK_ADDRESS = 15` | none | an undeclared pack | dropped: {"address": k} is SCHEMA_PACK_AUX (9.3); RECONCILE: rule zero takes it for an array, numbers or list value |
| no "aux_lent" key | `aux_lent` | no aux array could be lent | "aux_lent": true (estimator level, needs an {"aux": k} param) |
| available_when at stage "call" | decided at construction | a cond reading data | refused at generation when it reads data |
| `SchemaFunction` | none | the function table did not compile | F0's table (9.3) |

Existing estimators: their generated tables change only by the imports (core_words now names R1's new SCHEMA_*
words), the schema hash (the manifest gains "functions", "constants", value kinds 8 / 9 and "estimator_list_words")
and nothing else: kind_texts[8] / [9] are emitted only when the JSON gives them, every pass-3 field only when its key
is given, the D10 option-word rule refuses nothing in the repository (method option packs exist only in forest.json
and prep.json, call_option only in sequence.json and neighbors.json).

### 9.5 THE ORCHESTRATOR'S CALL, APPLIED: one function description, ABI 9 ranks, the notice text channel

- One function description (F0's): done (9.1 D13, 9.3).
- ABI 9 RANKS (decided for fftn / image volumes and the neural surface, C_LIBRARY_NN_SURFACE.md 6.2 D2): an array or
  output of a function has a rank 0 .. 8 (`FUNCTION_RANK_MAX`); "[n] or [n,k]" is `FUNCTION_RANK_1_OR_2` = 12 (it was
  3, a real rank now). core/function_call.mojo `FunctionView(data, rows, cols, dtype)` stays the rank 1 / 2 form (a
  plain rank-2 call: two more Int words in the view, nothing read); `FunctionView.ranked(data, rank, shape_at, dtype)`
  is the ABI 9 form (rank 0-2 become rows / cols; rank > 2 keeps the caller's int64 extents by address, borrowed,
  and its row-major FLAT view rows = extent 0, cols = the product of the rest), `.extent(axis)`; specs carry `axes`
  (the symbols past the second); `function_bind_dims` binds every axis; a dst of a rank > 2 output gives the same rank
  and extents, row-major; a RESULT field of rank > 2 keeps its `shape` (core/result_store.mojo `ResultArray.shape`,
  `.extent`; read row-major only); `function_sizes` answers `FUNCTION_SIZE_WORDS` = 10 words per visible output:
  rank, dtype, 8 extents (data-sized: extent 0 = -1; absent: rank 0, dtype -1). The generator writes shapes "[]" ..
  eight symbols and the manifest's array "rank" (an int, or [1, 2] for "[n] or [n,k]"). Member methods keep rank <= 2
  (a member writes a rows x cols view) until the NN array block (D2, wave 2).
- THE C TEXT CHANNEL FOR NOTICES: core/member_notice_text.mojo `member_notice_texts(words)` (the one table of notice
  code -> category and text with its values filled in, the Python PACK's words and order), `member_notices_render(plan,
  state)` (a state's pending notices as texts), `member_notice_category_name`; categories MEMBER_NOTICE_CATEGORY_USER 1
  / RUNTIME 2 / UNDEFINED_METRIC 3; core/member_schema_text.mojo `schema_float_g` (Python's format(x, 'g')). The
  header constants MOJOLEARN_NOTICE_<CODE> / MOJOLEARN_NOTICE_CATEGORY_<NAME> are generated into
  capi/mojolearn_estimators.h from the core's lines (gen_member_schema.py `notice_lines`); the C entry
  `mojolearn_estimator_notice` is W1's (~/mojolearn-evidence/briefs-20261205/p3-reconcile-RESULT.md, W1 MUST DO).

### 9.6 OPEN (each with its owner lane)

| item | owner | why still open |
|---|---|---|
| the C entries of everything above (function entries with ranks, result shape, notice entry, nested resolution, grid / folds, call_named, attribute items, state table V3, family numbers 44-61) | W1 | capi/ and core/member_route_resolve.mojo are W1's files: p3-reconcile-RESULT.md "W1 MUST DO" gives each signature and body |
| `output_when` (a method keyword that turns an output on: GaussianProcessRegressor predict(return_std=True)) | R1's reader with M-GP | not small: the second output's existence must follow a method keyword at the call (a cond over method keywords, which the cond table does not hold); no member lane needs it in wave 1 |
| a list attribute counted outside SCALARS; a UTF-8 text block attribute | R1's reader with the lane that needs it | no schema needs them; the generator refuses both in words |
| sparse X (spec 2.6) | M-MANI with R1 and W1 | no input bit and no C form declared |
| the Python PACK's copy of the notice texts (bindings/member_fit_notices_pack.mojo) | the Python pass (7.4) | bindings/ is not edited before it; the pass raises core/member_notice_text.mojo's texts and deletes its copy |
| MEMBER_NOTICE_SCORE_FAILED's text | E1c (searches) | its words live in the search result's `score_failed` list, not in the triple; the core text names where |
| the order of a META's own and its nested estimators' fit-stage refusals | E1 kind lanes | the C fit runs the META's stage then the nested ones'; the Python door's order per kind was not traced (doubt in p3-reconcile-RESULT.md) |
| kneighbors through C (NearestNeighbors, KNeighborsClassifier / Regressor) | a neighbors member lane | the member's NB_QUERY_KNEIGHBORS answers only a state fitted in the Python door's form (`slot.door_route`, core/neighbors_member.mojo:877 / :887), from the door's query words (k at word 1, the family word at 7), with 32-bit ids on the brute and ball-cover routes; a C-fitted state needs the member's own kneighbors (n_neighbors from the call or the state, int64 ids); its c_pending words say so (core/schema/neighbors.json). The ABI 9 two-output form (dst distances, second dst indices) is ready for it. THE DESIGN (lane AUDIT-W1B): (1) ONE BODY: `_door_kneighbors` split into `_kneighbors_run(slot, call, k, rbc, KnnDistWords, query_tile, untested)` (the brute `knn_search_run` / ball-cover `knn_rbc_search_run` call and `knn_query_refuse`'s order) called by the door form (its words as now) and by a C form; (2) the C form: `_neighbors_member` routes MEMBER_FAMILY_QUERY without NB_ROUTE_DOOR, block NB_QUERY_KNEIGHBORS, to it (today such a call falls through to `_predict`); k = the method keyword n_neighbors (an option word) else `slot.k`, checked as `neighbor_k_admit`; ids int32 into a member temporary widened once into call.y int64 (`radius_widen_run`, as the fingerprint route); (3) the ROUTE RULE moves into core: the ball cover is chosen by `algorithm` (bindings/parallel_neighbor_worker_door.mojo:196 `neighbor_knn_rbc`) with its metric words (`host_archive_rbc_metric_object`, :223): the NEW words gain the algorithm word (a member ABI change, 6 -> 7 words) and the rbc metric words are computed in core, once at construction; the rbc `neighbor_filled_admit` check (:232) moves in too; (4) schema: kneighbors gets `params` n_neighbors (int or None) and return_distance (bool), `"outputs"` distances F32[n,k] and indices I64[n,k], `size_as` none (k from the keyword or state: the member's OUTPUTS answers k for this query); (5) the query reports `used_query_tile_` / `n_candidate_distances_` (Python writes them as fitted attributes, :229-239): kept in the record and served as attributes, or stated as not served; (6) NearestNeighbors (unsupervised kind 2, `_fit_points`) takes the same C form. Python's door then calls the same body (its `_wide` copy deleted) |
| a query method's output sized before its call when its shape names a size the inputs do not give (kneighbors' k, sample's n_samples) | the member lanes | `mojolearn_member_outputs` refuses it in words (9.7); the member's OUTPUTS learns the query, then the size rule says so |

### 9.7 THE ADAPTERS' C INTERFACE (lane P3-W1B, 2026-12-06; ABI 9 amended before its release, no new number)

| what | the contract (file) |
|---|---|
| TEXT LABELS (no adapter encodes labels) | a TEXT y: y_dtype MOJOLEARN_DTYPE_TEXT, y_rows values x 1, ONE buffer of NUL-ended UTF-8 values (the TEXT attribute form; every language copies at most once into it; a pointer array was not chosen: Go cannot hand C an array of Go pointers, and the classes come back in this same form), with `classes` MOJOLEARN_CLASSES_LABELS (refused otherwise, capi/mojolearn_core_capi.mojo `mojolearn_member_fit`). core/member_labels.mojo `member_labels_encode_text`: the Python door's str-label encoder (core/str_labels_native_run.mojo `_str_unique_native`, as bindings/str_labels_native_door.mojo:161 calls it) over the values' bytes (UTF-8 byte order = code-point order), so classes_ and the codes are Python's. `MemberLabels.text` / `.words` (offsets) hold the classes. classes_: TEXT whole (rows 1, cols its byte count) and a list by item (core/member_schema_run.mojo `schema_attribute_items` / `_item`). PREDICT: the CLASS INDEX (`member_labels_decode_rows` writes the codes in the dst's dtype); RULE FOR EVERY ADAPTER: map the index through classes_ (read once after the fit). SCORE: TEXT y (`member_labels_codes` -> `_text_codes`, the str-label lookup). Restore: `mojolearn_member_labels_restore` with MOJOLEARN_DTYPE_TEXT. digest_: refused in words (Python's digest_ of a str-label fit is its rule 2) |
| text lengths | `mojolearn_estimator_get_param(..., text_buf, text_cap, *text_length, *handle)`, `mojolearn_function_output(..., name_buf, cap, *length, *kind, *dtype, *rank)`: the length always written, a short buffer refused, nothing written into it; `mojolearn_result_name` writes its length before a refusal |
| the two-call protocol | `mojolearn_member_outputs(family, state, op, flags, rows, features, targets, *out_rows, *out_cols, *out_dtype)` (core/member_host_door.mojo `member_host_outputs_sized`); a query by `SchemaMethod.size_rule` (generated, gen_member_schema.py `query_size_rule`: SCHEMA_SIZE_BASE with `size_op` the op of the method its schema `"size_as"` names (lane AUDIT-W1B: data, not the shape text, whose letters are not one size per estimator: KNeighborsClassifier's kneighbors `[n,k]` vs predict_proba `[n,k]`; NB / LDA / QDA predict_log_proba and predict_joint_log_proba as predict_proba), _SCALAR, else _UNKNOWN: refused in words); a fit output asked of the unfitted state (KMeans fit_transform: n_clusters); no RESULT route for fit outputs |
| threads | the header's THREADS paragraph (any-time reads, construction / free under the state table's lock, one state one thread, MOJOLEARN_GIL_FREE kinds on several threads, the core's per-device work lock, functions one at a time until `mojolearn_function_describe`'s new *flags says MOJOLEARN_GIL_FREE: none does yet, result reads from any thread, the per-thread error text) |
| NULL rules | the header's NULL RULES, one line per entry; the entries check them (a NULL estimator name refused as NULL; `mojolearn_function_call`'s values by n_values) |
| sizing of TEXT and byte attributes | TEXT: rows 1 x cols bytes, copied as stored only; U8 (bool): one byte 0 / 1 an element, copied as stored only |
| constants | MOJOLEARN_OUTPUT_RESULT, MOJOLEARN_STAGE_*, MOJOLEARN_SCORE_*, MOJOLEARN_INPUT_Y_OPTIONAL; tools/ops/check_capi_header.py walks every manifest code table against the header both ways |
| a missing required y | core/member_host_door.mojo `_fit_steps`: "TypeError: <Est>.<method>() missing 1 required positional argument: 'y'" for a fit method with SCHEMA_INPUT_Y and without SCHEMA_INPUT_Y_OPTIONAL ("y:...?"), after an unknown keyword, before every stage; an INHERITED fit says Python's own words from the estimator's `"fit_missing_y"` (lane AUDIT-W1B: `_GLMBase.fit()`, `_DiscreteNB.fit()`, `ElasticNet.fit()`, `AutoTheta.fit()`, `ETS.fit()`, `_LabelPropagationBase.fit()`, `_PLS.fit()` with 'Y'). Every fit listing y was checked against bindings/mojolearn/*.py: y is "?" where Python binds y=None (SelectKBest fit / fit_transform, PLSRegression, RegressOut fit / fit_transform, the six recurrent fit / partial_fit) |
| positional order | the manifest's method `"positional"` (gen_member_schema.py `positional_order`: X, y (Python's ignored y=None named, for fit, partial_fit and score; not for a SCORE query: GaussianMixture.bic(X) / aic(X)), classes, the rest); checked against every served method's Python signature (lane AUDIT-W1B); PLSCanonical / CCA name it Y in Python (`_PLS.fit(X, Y)`), the manifest keeps the input's name y |
| function conformance | capi/tests/function_conformance.json: each function's cases INLINE (values, arrays as data, expectations; `case_elements_max` 4096), `source` its provenance; tools/ops/gen_adapters.py hands it to every template whose render takes `function_conformance` |

### 9.8 ABI 10: THE WAVE-1 WIRING (lane W1C-CAPI with W1C-GEN and W1C-CORE, 2026-12-06)

One bump (capi/capi_abi.mojo CAPI_ABI_VERSION 10, capi/mojolearn_core.h MOJOLEARN_CORE_ABI_VERSION 10): ABI 9 had
been built, so the new entries and the amended meanings take a number. Every ABI 9 signature is kept. The
orchestrator's decisions (a)-(l) of ~/mojolearn-evidence/briefs-20261206/w1c-common.md bind it; the three lanes'
names are in ~/mojolearn-evidence/briefs-20261206/wiring-contracts.md.

| what | the contract (file) |
|---|---|
| version | `mojolearn_core_version(buf, cap, *length)`: core/member_schema_table.mojo SCHEMA_PACKAGE_VERSION (generated from the package's version file) |
| digests (M-DIGEST) | `mojolearn_member_digest` / `mojolearn_member_training_digest`: ONE rule in core (core/member_digest.mojo), not the Python package's digest_ value; served for every estimator made by name; refused for a FAST library and a raw state |
| what a state runs on (F9) | `mojolearn_member_used(family, state, *device, *vendor, *mode)`: the state's route record (core/member_used.mojo); numeric_mode_used / vendor_used in every adapter |
| model files (S1) | `mojolearn_model_save` (the sizing call builds the file ONCE and keeps it on the state's record, `save_bytes`; the copy call takes it), `mojolearn_model_load` (the one load tail: construction by name, imports, labels; decision (k): the one way a saved model reaches the core, HostForest's file included), `mojolearn_model_format` |
| clone (decision (e)) | `mojolearn_estimator_clone(state, *family, *clone)`: core/member_host_door.mojo `member_host_clone` (an unfitted state of the record's named values) |
| refit sizing (decision (e)) | MOJOLEARN_SIZE_FIT_OUTPUT (bit 48) in `mojolearn_member_outputs`' flags: a fit output sized from the settings and THIS input (`member_host_fit_outputs_sized`), fitted or not; the R glue asks with it |
| attribute shape (decision (f)) | `mojolearn_estimator_attribute_shape(estimator, state, attribute, *rank, extents[3])` (`schema_attribute_shape`); attribute_info answers rank -2 for an attribute whose rank a setting decides (`rank_at`) |
| handle-valued attributes (decision (d)) | `mojolearn_estimator_result(state, name, *result)`: a RESULT whose field `name` is int64 NEW state handle(s) the caller frees and "family"; attribute source SCHEMA_ATTR_STATE 21, `member_host_attribute_state` (e1c's best_estimator_ form; GP kernel_ and a META's estimators_ when their members export their spec words) |
| get_params' elements | `mojolearn_estimator_get_param_items(state, key, numbers, cap, integers, cap, texts_buf, cap, *count, *texts_length)` (a2-go SHARED NEED 1) |
| value kinds (decision (c)) | MOJOLEARN_VALUE_INTEGERS 11 (integers[i] count, numbers[i] columns, tuples[i] int64 elements: decoded into NUMBERS / ARRAY with `SchemaValue.exact`) and MOJOLEARN_VALUE_TEXTS 12 (integers[i] count, texts[i] NUL-ended values back to back: TEXT with `SchemaValue.texts`); a TEXT rank-1 array of labels to a function |
| sparse X (decision (g)) | `mojolearn_sparse` (12 words) of docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1 with MOJOLEARN_LAYOUT_SPARSE 1024, MOJOLEARN_SPARSE_*, and MOJOLEARN_INPUT_SPARSE **4096** (2048 is MOJOLEARN_INPUT_Y_OPTIONAL); lands only together with `member_host_cast`'s passthrough (W1C-CORE) |
| set_params on a fitted state | the fit is CARRIED into the remade state (export by index, import, the labels and fitted shape kept), so predict answers and partial_fit / warm start continue; a member that refuses the carry refuses set_params in words and the state is unchanged; GBDT's other-library names mapped first (`member_host_names`); a spec state refused (`member_host_set_params_refusal`) |
| FIT with a RESULT | `mojolearn_member_call_named` op MOJOLEARN_OP_FIT, flags' query field = the method's fit_output, result required (`member_host_fit_result`; RandomTreesEmbedding.fit_transform) |
| TEXT y | SCORE and TRANSFORM (label transformers; splitters) take a TEXT y, y_rows x 1 |
| TEXT result field (decision (a)) | `mojolearn_result_get` of a TEXT field: *rows values, *cols its byte count (get_feature_names_out's "names") |
| THREADS (decision (b)) | ONE process-wide adapter lock for every kind without MOJOLEARN_GIL_FREE and every function (was one per family); a META clones its nested states at construction (audit-p3-e1a Q3); model_save's two calls are one operation of the state |
| routes and rows | core/member_route_resolve.mojo: Gbdt (16) on both columns from core/member_route_rows_p3gbdt.mojo (fam2c's GBDT GPU guard removed with it), Split (57) from core/member_route_rows_split.mojo, the Forest row's x_trees glue (`forest_auxiliary_route`), Linear's R^2 program in `fifth`; core/member_route_rows_fam2d.mojo NEIGHBORS slots of M-NBR; core/function_route.mojo F9's and M-GBDT's function rows |
| the C smoke | a part per wave-1 lane (p3svm p3nb p3mix p3xnb p3fcst p3mani p3xdec p3gp p3mlpseq save p3prep p3gbdt p3split p3trees p3nbr p3xcl digest) and `abi10` (capi/tests/smoke_w1c.h); tools/ops/capi_smoke_each.sh runs each |

### 9.9 ABI 11: THE SECOND WIRING PASS (lane W2-CAPI with W2-GEN and W2-CORE, 2026-12-06)

One bump (capi/capi_abi.mojo CAPI_ABI_VERSION 11, capi/mojolearn_core.h MOJOLEARN_CORE_ABI_VERSION 11): ABI 10 had been
built. Every ABI 10 signature is kept. The orchestrator's decisions (m)-(v) of
~/mojolearn-evidence/briefs-20261206/w2-common.md bind it (with (a)-(l)); the three lanes' names are the "W2-GEN",
"W2-CORE" and "W2-CAPI" sections of ~/mojolearn-evidence/briefs-20261206/wiring-contracts.md.

| what | the contract (file) |
|---|---|
| a state's class (decision (m)) | `mojolearn_estimator_class(state, buf, cap, *length)`: the Python class name of a state made by name, loaded, cloned or handed out (core/member_host_params.mojo `member_host_class`), the text buffer protocol; a raw state refused in words |
| a class's model file (decision (m)) | `mojolearn_estimator_model_format(estimator, buf, cap, *length)`: the tag the save writes (core/archive_member_entry.mojo `archive_class_format`), "" none; the manifest's "model_format" equals it |
| warnings on a RESULT (THE ONE LIST row 2) | `mojolearn_result_notice(result, index, *category, buf, cap, *length)`: the fields "notices" (TEXT) / "notice_categories" (I64) (core/result_store.mojo `result_notice_at`); past the end *category -1, rc 0 |
| RESULT outputs (decision (m)) | `mojolearn_member_call_named` with n_dst 0 and result != NULL keeps EVERY output of the method in the RESULT, sized by the core from the call's keywords (core/member_host_door.mojo `member_host_call_result`): kneighbors, sample, predict(return_std), a forecaster's predict(h), PLS transform with y, get_covariance; a SCORE answered in a RESULT passes value NULL |
| THE ONE DTYPE TABLE | MOJOLEARN_DTYPE_U32 9, _I8 10, _C64 11, _C128 12 (interleaved parts; counts are elements), _ESTIMATOR 13, _NONE 14, _DATETIME_NS 15 (int64 ns since 1970, NaT INT64_MIN; an I64 array is days); 8 never used; core/member_abi.mojo MEMBER_* (W2-CORE); function dtype mask bits U8 16, TEXT 32, BF16 128, U32 512, I8 1024, C64 2048, C128 4096; MOJOLEARN_FUNCTION_RANK_ANY 13, _RANK_2_OR_3 14 |
| value kinds (decisions (q), (s)) | MOJOLEARN_VALUE_DATETIMES 13 (laid out as INTEGERS; SCHEMA_VALUE_DATETIMES); MOJOLEARN_VALUE_CALLABLE 14 (a caller's function, never called: SCHEMA_VALUE_CALLABLE, refused by the reader in the parameter's words); the flag MOJOLEARN_VALUE_LENT 256 on a construction's ARRAY / INTEGERS / DATETIMES value: BORROWED FOR THE STATE'S LIFE (until free, or until set_params replaces it; clones and nested clones borrow it under the same rule), the adapter keeps the array alive and unmodified beside the handle; in this pass capi decodes it as a copy (SchemaValue `lent_data` / `lent_dtype` / `lent_count` declared by W2-CORE, the reader's in-place form owed) |
| None attributes (audit-p3-n-rand N-1) | SCHEMA_ATTR_NONE 22: mojolearn_estimator_attribute answers rows 0, cols 0, dtype NONE, nothing copied; attribute_info rank 0, dtype NONE |
| as-given inputs | MOJOLEARN_X_AS_GIVEN 2^35 / MOJOLEARN_Y_AS_GIVEN 2^33: capability bits (THE ONE GENERAL PAIR, audit-p3-n-prophet); an adapter hands such X / y in its own dtype |
| given empty y (decision (o)) | a non-NULL y with y_rows 0 is GIVEN and empty (`MemberMatrix.supplied`), refused as empty in Python's words, not as missing |
| get_param (audit-a3-rust SN2) | *number of an ARRAY / matrix INTEGERS / DATETIMES value is its column count |
| THE LAYERING (decision (r)) | META construction (`member_host_meta_new_named`, with audit-p3-e1c W-2 and audit-p3-e0b I), set_params (`member_host_set_params` / `member_host_carry_fit`), get_param's lookup (`member_host_param_value`), a specification's nested fit stages (mixbayes R1-H, `member_host_spec_nested_fit`) and lent specifications (seqss SN2, `member_host_lend_specs`) are core/member_host_params.mojo's; capi decodes the C words and reports; the Mojo API calls the same bodies |
| META kinds | the fit-time admission in mojolearn_member_fit (audit-p3-e0b A: `meta_admit_renew`, labels encoded once, groups), a META's RESULT attributes through mojolearn_estimator_result (B: `meta_admit_result`), a search's notices through mojolearn_estimator_notice (audit-p3-e1c W-5) |
| families | BIOMED 73, SIGNAL_SPATIAL 74, COVARIANCE 75 (NN0 holds 62-72; P1b / P1c take 76 on); MOJOLEARN_FAMILY_COUNT 76 |
| routes | core/member_route_resolve.mojo: Survival 44 / Survx 45, SeqMC 46 / StateSpace 47, MixedModels 48 / Bayes 49, Nlme 50, Geostat 51, Copula 52 / RandStream 53, ForecastX 58 (by kind: AutoARIMA's plan, ProphetForecaster's member, tsa/forecast_x_rows.mojo), Graph 59, Signal 60 / Fft 61, Biomed 73, SignalSpatial 74, Covariance 75; HDBSCAN's query entry as fam2d's `second`; core/function_route.mojo: f1 (metrics), f2a, f2b, f3a, f3b, f4, f5, f6a, f6b, f7, f8, p3nlme, new_signal, new_csp, new_finance, biomed (each rows file keeps its device tables behind `comptime if MEMBER_ROUTE_COLUMN_HOST`), and `function_sizes` with the entry's sizing call, aux counts, entry-minted outputs (rank -1), shape_of outputs and the counted axis |
| refusals (decisions (n), (p)) | a core refusal begins with its Python exception class; a refused refit keeps the previous fit unless the old package clears it for that estimator (the core's list) |
| check() (decision (s)) | written once in the adapter templates over two loaded libraries (identical check, model_save / model_load, the runtime functions activity_begin / activity_end and check_verdict) until the core loads its sibling library (Q5) |
| the C smoke | a part per second-batch lane (p3hdb p3vote p3boost p3search p3select p3surv p3sv_audit p3seqss p3mixbayes p3nlme p3geo p3rand p3fcstx p3prophet p3autoarima p3graph p3sigspec new_finance new_csp biomed) and `abi11` (capi/tests/smoke_w2c.h); a part whose stored fixture is not generated prints SKIP and why; capi/tests/function_smoke.c replays every function_conformance_*.json with W2-GEN's case fields (ranks, shapes, etexts, edtypes) |

