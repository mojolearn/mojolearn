# THE C LIBRARY, PASS 3: EVERYTHING THAT IS NOT YET IN IT (lane PASS3-SPEC, 2026-12-06)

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
2026-12-04), tools/oracle/endpoint_map.tsv, bindings/mojolearn/__init__.py and every public module's `__all__`.

---------------------------------------------------------------------------------------------------------------------

## 1. THE INVENTORY

### 1.1 How the list was built (so it can be re-checked)

| step | what | evidence |
|---|---|---|
| a | The pinned public-name snapshot of 0.9.1: 894 names (top-level `__all__` plus each public submodule's `__all__`, a name already top-level listed once) | tools/oracle/public_api_0.9.1.json (snapshot commit 6c76eba0a1), tools/oracle/endpoint_map.tsv:1-2 |
| b | No public name was added or removed since: `git diff -M 6c76eba0a1 77389f4a07 -- python/mojolearn bindings/mojolearn` changes no `__all__` (the package moved python/ -> bindings/ in d644b934fd; rg over the diff for `__all__` lines finds none) | the diff, 17,801 lines, scanned with rg |
| c | Top-level: the static list bindings/mojolearn/__init__.py:431-579 (173 names) plus the door names it appends at :581-582 (`_LAZY_NAMES` values starting `._expansion_`, 275 names) = 448. The snapshot has 447 of them: it dropped `__version__` | rg extraction of both lists, `comm` against the snapshot |
| d | The snapshot's de-duplication by NAME lost four submodule names that are DIFFERENT objects from the top-level name they share: `fft.fft` (the function; top-level `fft` is the module, bindings/mojolearn/fft.py:43), `linalg.numeric_mode` (from `_linalg_impl`, bindings/mojolearn/linalg.py:35-51, not the backend's), `resample.resample` (the function, bindings/mojolearn/resample.py:514), `parallel_model_selection.cross_val_score` (the multi-GPU one, bindings/mojolearn/parallel_model_selection.py:5) | each module's `__all__` against the snapshot counts (32 modules compared) |
| e | `mojolearn.metrics` has no `__all__` of its own: it IS `mojolearn._metrics_impl` (bindings/mojolearn/metrics.py:10-13), whose `__all__` (bindings/mojolearn/_metrics_impl.py:63-134) holds 69 names the snapshot never listed | the file |
| f | Not counted (no `__all__` makes them public): modules without `__all__` (cluster, decomposition, density, extratrees, linear_model, neighbors, randomforest: each defines only top-level classes already counted); the scikit-learn layout modules (calibration, covariance, cross_decomposition, discriminant_analysis, feature_selection, gaussian_process, impute, isotonic, kernel_approximation, kernel_ridge, multiclass, multioutput, naive_bayes, random_projection, semi_supervised, tree: each `__all__` re-exports top-level names only, e.g. multiclass.py:7); `parallel_training.ordered_sum_gradients` (bindings/mojolearn/parallel_training.py:209: reachable, in no `__all__`: open question Q16); the opt-in framework adapters `mojolearn.adapters.*` (AGENTS.md:264-273: they compute nothing); packaging helpers gpu_plugins.py, host_surface.py | the files |

TOTAL: 894 + 1 (`__version__`) + 4 (step d) + 69 (step e) = **968 public names**: 448 top-level, 520 in submodules.
A top-level name and the same object re-exported by a submodule (`training.SGD`, `linalg.Cholesky`,
`mamba.Mamba1Block`, ...) is ONE row, at the top level (the snapshot's rule).

### 1.2 Kinds (each name has exactly one)

| kind | meaning | count |
|---|---|---|
| MS | member estimator SERVED by the C library: `mojolearn_estimator_new_named` makes it (capi/mojolearn_core.h:548), every method and attribute not listed in section 2 works | 143 |
| MP | member estimator `c_pending`: in the schema and the manifest, refused by name before any argument (capi/mojolearn_core.h:116-118; capi/mojolearn_api.json "c_pending") | 15 |
| META | an estimator that takes estimators (section 3) | 28 |
| FN | a function (section 4) | 456 |
| NM | a non-member estimator, model, layer, index, stream or session: a class with state (section 5) | 147 |
| CU | a class utility: a result object, a specification value (kernel, model family, sampler, splitter), a state record | 73 |
| CONST | a constant or a table of names (`ensemble.LOSSES`, `astro.GM_EARTH`, `__version__`) | 43 |
| AO | adapter-only: a Python idiom with no meaning in another language (the reason is on its row) | 10 |
| MOD | a module (a namespace: each language's adapter lays out its own) | 53 |
| | | **968** |

Top-level 448 = MS 143 + MP 15 + META 22 + MOD 53 + FN 89 + NM 102 + CU 19 + CONST 1 + AO 4.
Submodules 520 = FN 367 + NM 45 + CU 54 + CONST 42 + META 6 + AO 6.
In C today: the 143 MS names only (and the two C-only aliases HostStandardScaler / HostMinMaxScaler,
core/schema/scaler.json:449, :457, which have no public Python name), plus `mojolearn_core_column`
(capi/mojolearn_core.h:378) for part of `numeric_mode` / `vendor` and `mojolearn_member_digest` (:412) for part of
`digest`. **825 of the 968 names have no C form.**

Python-free core entries: every member family has its member entry (table 1.3); 37 of the 40 non-member families
of table 1.5 have a Python-free typed entry (`NativeDescriptorCall`, docs/plans/PYTHON_OUT_OF_CORE.md:36-67) or a
Python-free word RUN for at least their host column. None of them is compiled into or exported by the C library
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
| KernelDensity | MS | density.py:356 | density.json:8 |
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
| RandomForestClassifier | MS | randomforest.py:288 | forest.json:8 |
| RandomForestRegressor | MS | randomforest.py:481 | forest.json:699 |
| GradientBoosting | MP | ensemble.py:575 | gbdt.json:8 (c_pending :14) |
| GradientBoostingClassifier | MP | _gbdt_adapters.py:155 | gbdt.json:90 (:97) |
| GradientBoostingRegressor | MP | _gbdt_adapters.py:291 | gbdt.json:165 (:172) |
| OrderedRMSE | MP | ensemble.py:1509 | gbdt.json:236 (:242) |
| ExperimentalTwoLevelFeatureFreq | MP | ensemble.py:1450 | gbdt.json:264 (:270) |
| GaussianProcessRegressor | MS | _gp_impl.py:546 | gp.json:8 |
| GaussianProcessClassifier | MS | _gpc_impl.py:150 | gp.json:126 |
| HDBSCAN | MP | hdbscan.py:90 | hdbscan.json:8 (c_pending :9) |
| AgglomerativeClustering | MS | _hierarchy_impl.py:116 | hierarchy.json:8 |
| IsolationForest | MS | _iforest_impl.py:93 | isolation_forest.json:8 |
| Nystroem | MS | kernel_methods.py:330 | kernel_approx.json:8 |
| RBFSampler | MS | kernel_methods.py:514 | kernel_approx.json:93 |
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
| RadiusNeighborsClassifier | MP | neighbors.py:1302 | neighbors.json:601 (:602) |
| RadiusNeighborsRegressor | MP | neighbors.py:1476 | neighbors.json:777 (:778) |
| IVFIndex | MP | _ivf_impl.py:91 | neighbors.json:941 (:942) |
| PLSRegression | MS | _decomp_pls.py:187 | pls.json:8 |
| PLSCanonical | MS | _decomp_pls.py:257 | pls.json:86 |
| CCA | MS | _decomp_pls.py:319 | pls.json:170 |
| RobustScaler | MS | _prep_robust.py:18 | prep.json:8 |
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
| StandardScaler | MS | preprocessing.py:345 | scaler.json:8 |
| MinMaxScaler | MS | preprocessing.py:68 | scaler.json:231 |
| VarianceThreshold | MS | _prep_stateless.py:542 | select.json:8 |
| SelectKBest | MS | _prep_encode.py:1484 | select.json:43 |
| LSTMRegressor | MS | _x_sequence_rnn.py:478 | sequence.json:8 |
| LSTMClassifier | MS | _x_sequence_rnn.py:616 | sequence.json:71 |
| GRURegressor | MS | _x_sequence_rnn.py:758 | sequence.json:136 |
| GRUClassifier | MS | _x_sequence_rnn.py:896 | sequence.json:199 |
| RNNRegressor | MS | _x_sequence_rnn.py:1037 | sequence.json:264 |
| RNNClassifier | MS | _x_sequence_rnn.py:1175 | sequence.json:327 |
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
| NMF | MS | _decomp_owner.py:265 | xdecomp.json:60 |
| GaussianRandomProjection | MS | _decomp_owner.py:131 | xdecomp.json:153 |
| SparseRandomProjection | MS | _decomp_owner.py:190 | xdecomp.json:204 |
| FastICA | MS | _decomp_owner.py:447 | xdecomp.json:263 |
| FactorAnalysis | MS | _decomp_owner.py:606 | xdecomp.json:343 |
| DictionaryLearning | MS | _decomp_dl.py:120 | xdecomp.json:407 |
| MiniBatchDictionaryLearning | MS | _decomp_dl.py:253 | xdecomp.json:507 |
| SparseCoder | MS | _decomp_dl.py:609 | xdecomp.json:611 |
| SparsePCA | MS | _decomp_dl.py:460 | xdecomp.json:678 |
| MiniBatchSparsePCA | MS | _decomp_dl.py:537 | xdecomp.json:748 |
| MinCovDet | MS | _decomp_mcd.py:21 | xdecomp.json:820 |
| EllipticEnvelope | MS | _decomp_mcd.py:158 | xdecomp.json:866 |
| LatentDirichletAllocation | MS | _decomp_owner.py:784 | xdecomp.json:924 |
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

<!-- PART2 -->
