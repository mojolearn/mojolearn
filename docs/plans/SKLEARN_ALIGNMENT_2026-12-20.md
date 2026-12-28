# w511: Mojolearn against scikit-learn 1.9.1 (read-only inventory)

Compared against **scikit-learn 1.9.1**, read as source (never imported or run) from
`~/mojolearn-wt/w506/.pixi/envs/test/lib/python3.14/site-packages/sklearn` (`__version__ = "1.9.1"`). Mojolearn side:
`~/mojolearn-wt/w506` at `b51c010fa0` (lane/w506), `src/capi/mojolearn_api.json` (generated from `src/core/schema/*.json`;
443 estimator entries, 559 function entries) plus `src/core/schema/` for file:line, and
`python_capi/mojolearn_capi/__init__.py` / `_runtime.py` for how names reach `import mojolearn` (every estimator is
exported at top level and also from each submodule in its `modules` list; a function lives only in its one `module`, or
at top level when `module` is empty). Every row below was read from those two trees; nothing is from memory.

## Summary

- **A.** Public scikit-learn names checked: 529; **275 have, 254 missing**. Without `datasets` (46 missing), `utils` (2 have / 56 missing), the five top-level `sklearn` helpers and the 13 plotting names (`*Display`, `plot_tree`, `export_graphviz`), the estimator modules have 273 and miss 134.
- **B.** 176 Mojolearn estimators carry a scikit-learn class name; 152 show at least one difference, 125 show one beyond extra attributes/methods of our own, 24 none. Differences by kind (estimators affected / items): module placement 10; missing parameters 25 / 83; extra parameters 38 / 130 (besides `numeric_mode`/`device` on all); default differs 55 / 94; keyword-only status 9 / 38; positional order 0; missing methods 43 / 71; extra methods 11; missing fitted attributes 60 / 140 (plus `feature_names_in_` on all 176); our own extra attributes 121; `fit` takes a setting scikit-learn's does not 18; scikit-learn's `fit` takes an argument ours does not 20.
- **C.** 263 estimator entries and 464 function entries have no scikit-learn counterpart by name.

### The ten most important differences

1. **`GradientBoostingClassifier` / `GradientBoostingRegressor` have scikit-learn's names but CatBoost's parameters**
   (`core/schema/gbdt.json:108`, `:188`). Missing: `loss`, `criterion`, `min_samples_split`, `min_samples_leaf`,
   `min_weight_fraction_leaf`, `min_impurity_decrease`, `init`, `max_features`, `verbose`, `max_leaf_nodes`, `warm_start`,
   `validation_fraction`, `n_iter_no_change`, `tol`, `ccp_alpha` (and `alpha` on the regressor); 35 extra CatBoost/LightGBM/XGBoost
   names; `max_depth` 6 vs 3, `n_estimators`/`learning_rate`/`subsample` default None vs 100/0.1/1.0; the classifier is
   binary only (`"classifier_tags.multi_class": false`, `gbdt.json:108`) where scikit-learn's is multiclass; `fit` takes
   `eval_set`; no `staged_*`, `apply`, `predict_log_proba`, `estimators_`, `train_score_`, `oob_*`. `HistGradientBoosting*`
   are missing entirely.
2. **Names are not where scikit-learn users import them from.** `from mojolearn.covariance import OAS` (also
   `EmpiricalCovariance`, `LedoitWolf`, `ShrunkCovariance`) fails: top level only (`core/schema/covariance.json:8,65,125,184`).
   There is no `mojolearn.gaussian_process.kernels` (RBF, Matern, ConstantKernel, WhiteKernel are in `gaussian_process`;
   `Sum`, `Product` top level only, `gp_kernels.json:164,195`). `mojolearn.model_selection.cross_val_score` does not exist
   (top level and `parallel_model_selection`, `functions/model_selection_cv_top.json:6`). `f_classif`, `chi2`,
   `f_regression`, `r_regression`, `mutual_info_classif`, `mutual_info_regression` are top level, not `feature_selection`
   (`functions/prep.json`); `randomized_svd`, `sparse_encode` not in `decomposition`; `johnson_lindenstrauss_min_dim` not
   in `random_projection`; `make_scorer`, `get_scorer`, `get_scorer_names` are in `model_selection`, not `metrics`;
   `trustworthiness` is in `metrics`, not `manifold`.
3. **`LinearRegression` and `Ridge` lack common parameters.** `LinearRegression` (`linear.json:8`): no `copy_X`, `tol`,
   `n_jobs`, `positive`, no `rank_`/`singular_`. `Ridge` (`linear.json:132`): no `copy_X`, `max_iter`, `tol`, `positive`,
   `random_state`, no `n_iter_`; it accepts and refuses `normalize`, which scikit-learn removed in 1.2 (`linear.json:198`).
4. **`LogisticRegression`** (`logistic.json:8`): no `dual`, `intercept_scaling`, `random_state`, `verbose`, `warm_start`,
   `n_jobs`; `max_iter` 1000 vs 100; `solver` default `"qn"` vs `"lbfgs"` (our solver names are not scikit-learn's);
   `l1_ratio` None vs 0.0; `penalty` "l2" vs 1.9's "deprecated". `LogisticRegressionCV` lacks `l1_ratios_`, `coefs_paths_`,
   `l1_ratio_`, `predict_log_proba` (`xlinear.json:455`).
5. **Neighbors defaults and graph API.** `NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor`
   (`neighbors.json:8,210,411`): `metric` "euclidean" vs "minkowski", `algorithm` "brute" vs "auto", `metric_params`
   missing, `kneighbors_graph` method missing, `effective_metric_` missing. Missing functions `kneighbors_graph`,
   `radius_neighbors_graph` (we have top-level `knn_graph`, a different signature), `KNeighborsTransformer`,
   `RadiusNeighborsTransformer`, `BallTree`, `KDTree`, `NeighborhoodComponentsAnalysis`.
6. **SVM defaults.** `SVC`/`SVR` (`kernel_svm.json:8,213`): `gamma` "auto" vs "scale" (a different model by default),
   `cache_size` 1024 vs 200, `shrinking` missing, `fit_status_`/`shape_fit_`/`class_weight_` missing. `LinearSVC`/`LinearSVR`
   (`linear_svm.json:8,127`): no `dual`, `intercept_scaling` (and `random_state` on LinearSVC); `NuSVC`, `NuSVR`, `l1_min_c`
   missing.
7. **Seeds and `n_init`.** `random_state` defaults to 0 where scikit-learn has None (KMeans `kmeans.json:140`, RBFSampler,
   Nystroem, TSNE, GBDT); this follows AGENTS.md "Unseeded calls: fits and searches are fixed", but by "Parameters are what
   people expect" each docstring must say so. `KMeans` also has `n_init` 1 vs "auto", no `algorithm`, and takes
   `init`..`random_state` positionally where scikit-learn makes them keyword-only.
8. **`partial_fit` missing where scikit-learn has it**: `SGDClassifier`, `SGDRegressor`, `SGDOneClassSVM`, `Perceptron`,
   `PassiveAggressiveClassifier/Regressor` (`sgd.json`), `MaxAbsScaler` (`prep.json:82`), `MiniBatchDictionaryLearning`
   (`xdecomp.json:558`), `OneVsRestClassifier`, `MultiOutputClassifier/Regressor`; the SGD family's `fit` also lacks
   `coef_init`/`intercept_init`.
9. **Methods missing across families**: `predict_log_proba` on 14 estimators (AdaBoostClassifier, BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier,
   DecisionTree, GBC, SGD, MLP, LogisticRegressionCV, RFE, the four searches); `decision_path` on trees and forests;
   `staged_*` on AdaBoost and GB; `inverse_transform` on `MaxAbsScaler`, `RobustScaler`, `SimpleImputer`, `SelectKBest`,
   `VarianceThreshold`, `RFE`; `PCA.score`/`score_samples`; `OneVsRestClassifier.decision_function`;
   `EllipticEnvelope`/`MinCovDet.error_norm`. Tree models expose no `estimators_`, `tree_`, `n_outputs_`, `estimator_`.
10. **Whole areas absent**: `feature_extraction` (all text vectorizers, `DictVectorizer`, `FeatureHasher`, patches),
    `datasets` (all 46), `inspection` (`permutation_importance`, `partial_dependence`), `dummy`, `FrozenEstimator`, the
    preprocessing function forms (`scale`, `normalize`, `minmax_scale`, `robust_scale`, `binarize`, `label_binarize`, ...),
    `FunctionTransformer`, `KernelCenterer`, `MissingIndicator`, the `*CV`/`*IC` linear models (`LarsCV`, `LassoLarsCV`,
    `LassoLarsIC`, `RidgeClassifierCV`, `MultiTask*`, `OrthogonalMatchingPursuit*`), the path functions (`lasso_path`,
    `enet_path`, `lars_path`), pairwise distances (`pairwise_distances`, `euclidean_distances`, `pairwise_kernels`), and the
    top-level `clone` / `get_config` / `set_config` / `config_context` / `show_versions`.

## A. What scikit-learn has that we do not

One table per public scikit-learn module (the names in each module's `__all__`, or the module file's public classes and
functions where it has no `__all__`; `gaussian_process.kernels`, `feature_extraction.text`/`.image`, `metrics.cluster`
and the `utils` submodules listed by their public defs). "have" names our estimator or function, the submodules it is
exported from, and its schema `file:line` under `src/`. A name counted "have" in the wrong module is still listed in
B.0 / C.1 as a placement difference.

### sklearn.calibration — have 1, missing 2

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `CalibratedClassifierCV` | have: estimator `CalibratedClassifierCV` (exported: top level, `calibration`) `core/schema/ensemble_vote.json:336`; |
| `calibration_curve` | **missing** |
| `CalibrationDisplay` | **missing** |

### sklearn.cluster — have 10, missing 17

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `DBSCAN` | have: estimator `DBSCAN` (exported: top level, `cluster,density`) `core/schema/density.json:186`; |
| `HDBSCAN` | have: estimator `HDBSCAN` (exported: top level, `cluster,hdbscan`) `core/schema/hdbscan.json:8`; |
| `OPTICS` | have: estimator `OPTICS` (exported: top level, `cluster`) `core/schema/xcluster.json:473`; |
| `AffinityPropagation` | have: estimator `AffinityPropagation` (exported: top level, `cluster`) `core/schema/xcluster.json:660`; |
| `AgglomerativeClustering` | have: estimator `AgglomerativeClustering` (exported: top level, `cluster`) `core/schema/hierarchy.json:8`; |
| `Birch` | written (lane w735, not yet run): `core/schema/hierarchy.json`, `hierarchy/cf_tree.mojo`; `root_` and `dummy_leaf_` (the Python node objects of its tree) are not offered: the leaves' centroids are `subcluster_centers_`; |
| `BisectingKMeans` | have: estimator `BisectingKMeans` (exported: top level, `cluster`) `core/schema/xcluster.json:194`; |
| `FeatureAgglomeration` | written (lane w735, not yet run): `core/schema/hierarchy.json` over `AgglomerativeClustering`'s rows; |
| `KMeans` | have: estimator `KMeans` (exported: top level, `cluster`) `core/schema/kmeans.json:8`; |
| `MeanShift` | have: estimator `MeanShift` (exported: top level, `cluster`) `core/schema/xcluster.json:362`; |
| `MiniBatchKMeans` | have: estimator `MiniBatchKMeans` (exported: top level, `cluster`) `core/schema/xcluster.json:8`; |
| `SpectralBiclustering` | written (lane w738, not yet run): `core/schema/cluster_ext.json`, `cluster/bicluster_run.mojo`; |
| `SpectralClustering` | have: estimator `SpectralClustering` (exported: top level, `cluster`) `core/schema/spectral.json:8`; |
| `SpectralCoclustering` | written (lane w738, not yet run): `core/schema/cluster_ext.json`, `cluster/bicluster_run.mojo`; |
| `affinity_propagation` | **missing** |
| `cluster_optics_dbscan` | **missing** |
| `cluster_optics_xi` | **missing** |
| `compute_optics_graph` | **missing** |
| `dbscan` | **missing** |
| `estimate_bandwidth` | **missing** |
| `get_bin_seeds` | **missing** |
| `k_means` | **missing** |
| `kmeans_plusplus` | **missing** |
| `linkage_tree` | **missing** |
| `mean_shift` | **missing** |
| `spectral_clustering` | **missing** |
| `ward_tree` | **missing** |

### sklearn.compose — have 3, missing 1

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `ColumnTransformer` | have: estimator `ColumnTransformer` (exported: top level, `compose`) `core/schema/compose.json:51`; |
| `TransformedTargetRegressor` | have: estimator `TransformedTargetRegressor` (exported: top level, `compose`) `core/schema/compose.json:137`; |
| `make_column_selector` | refused in words (lane w743): `ColumnTransformer`'s X is one float32 array, whose columns have one dtype, and the selector is a Python callable; names, indices, a slice or a mask are taken; |
| `make_column_transformer` | have: estimator `make_column_transformer` (exported: top level, `compose`) `core/schema/compose.json:104`; |

### sklearn.covariance — have 12, missing 4

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `OAS` | have: estimator `OAS` (exported: top level) `core/schema/covariance.json:184`; |
| `EllipticEnvelope` | have: estimator `EllipticEnvelope` (exported: top level, `covariance`) `core/schema/xdecomp.json:935`; |
| `EmpiricalCovariance` | have: estimator `EmpiricalCovariance` (exported: top level) `core/schema/covariance.json:8`; |
| `GraphicalLasso` | written (lane w734, not yet run): `core/schema/covariance.json`; |
| `GraphicalLassoCV` | written (lane w734, not yet run): `core/schema/covariance.json`; |
| `LedoitWolf` | have: estimator `LedoitWolf` (exported: top level) `core/schema/covariance.json:125`; |
| `MinCovDet` | have: estimator `MinCovDet` (exported: top level, `covariance`) `core/schema/xdecomp.json:885`; |
| `ShrunkCovariance` | have: estimator `ShrunkCovariance` (exported: top level) `core/schema/covariance.json:65`; |
| `empirical_covariance` | have: function `mojolearn.covariance.empirical_covariance` `core/schema/functions/covariance.json:7`; |
| `fast_mcd` | **missing** |
| `graphical_lasso` | written (lane w734, not yet run): function `mojolearn.covariance.graphical_lasso` `core/schema/functions/covariance.json`; |
| `ledoit_wolf` | have: function `mojolearn.covariance.ledoit_wolf` `core/schema/functions/covariance.json:63`; |
| `ledoit_wolf_shrinkage` | have: function `mojolearn.covariance.ledoit_wolf_shrinkage` `core/schema/functions/covariance.json:94`; |
| `log_likelihood` | have: function `mojolearn.covariance.log_likelihood` `core/schema/functions/covariance.json:151`; |
| `oas` | have: function `mojolearn.covariance.oas` `core/schema/functions/covariance.json:124`; |
| `shrunk_covariance` | have: function `mojolearn.covariance.shrunk_covariance` `core/schema/functions/covariance.json:33`; |

### sklearn.cross_decomposition — have 3, missing 1

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `CCA` | have: estimator `CCA` (exported: top level, `cross_decomposition`) `core/schema/pls.json:196`; |
| `PLSSVD` | written (lane w736, not yet run): `core/schema/pls.json` over the PLS members' centring and scaling; |
| `PLSCanonical` | have: estimator `PLSCanonical` (exported: top level, `cross_decomposition`) `core/schema/pls.json:99`; |
| `PLSRegression` | have: estimator `PLSRegression` (exported: top level, `cross_decomposition`) `core/schema/pls.json:8`; |

### sklearn.datasets — 20 generators written (lane w743, not yet run), 26 not here

The `make_*` functions are `core/schema/functions/datasets.json` over `randstreams/datasets_run.mojo`, one body on the
CPU and on a GPU (`randstreams/datasets_cells.mojo`, audit w743a). The bundled
loaders (`load_*`) are data files, `fetch_*` and the data home need the network: neither is computation.

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `clear_data_home` | **missing** |
| `dump_svmlight_file` | **missing** |
| `fetch_20newsgroups` | **missing** |
| `fetch_20newsgroups_vectorized` | **missing** |
| `fetch_california_housing` | **missing** |
| `fetch_covtype` | **missing** |
| `fetch_file` | **missing** |
| `fetch_kddcup99` | **missing** |
| `fetch_lfw_pairs` | **missing** |
| `fetch_lfw_people` | **missing** |
| `fetch_olivetti_faces` | **missing** |
| `fetch_openml` | **missing** |
| `fetch_rcv1` | **missing** |
| `fetch_species_distributions` | **missing** |
| `get_data_home` | **missing** |
| `load_breast_cancer` | **missing** |
| `load_diabetes` | **missing** |
| `load_digits` | **missing** |
| `load_files` | **missing** |
| `load_iris` | **missing** |
| `load_linnerud` | **missing** |
| `load_sample_image` | **missing** |
| `load_sample_images` | **missing** |
| `load_svmlight_file` | **missing** |
| `load_svmlight_files` | **missing** |
| `load_wine` | **missing** |
| `make_biclusters` | written (lane w743, not yet run) |
| `make_blobs` | written (lane w743, not yet run) |
| `make_checkerboard` | written (lane w743, not yet run) |
| `make_circles` | written (lane w743, not yet run) |
| `make_classification` | written (lane w743, not yet run); `return_X_y=False` answers a Bunch |
| `make_friedman1` | written (lane w743, not yet run) |
| `make_friedman2` | written (lane w743, not yet run) |
| `make_friedman3` | written (lane w743, not yet run) |
| `make_gaussian_quantiles` | written (lane w743, not yet run) |
| `make_hastie_10_2` | written (lane w743, not yet run) |
| `make_low_rank_matrix` | written (lane w743, not yet run) |
| `make_moons` | written (lane w743, not yet run) |
| `make_multilabel_classification` | written (lane w743, not yet run); `sparse=True` and `return_indicator='sparse'` answer CSR; `return_indicator=False` answers the rows' lists of labels (lane w1064, not yet run) |
| `make_regression` | written (lane w743, not yet run) |
| `make_s_curve` | written (lane w743, not yet run) |
| `make_sparse_coded_signal` | written (lane w743, not yet run) |
| `make_sparse_spd_matrix` | written (lane w743, not yet run); `sparse_format` 'csr', 'csc', 'coo', 'dia' and 'bsr' (lane w1046); 'lil' and 'dok', which no array holds, refused by name |
| `make_sparse_uncorrelated` | written (lane w743, not yet run) |
| `make_spd_matrix` | written (lane w743, not yet run) |
| `make_swiss_roll` | written (lane w743, not yet run) |

### sklearn.decomposition — have 15, missing 5

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `NMF` | have: estimator `NMF` (exported: top level, `decomposition`) `core/schema/xdecomp.json:63`; |
| `PCA` | have: estimator `PCA` (exported: top level, `decomposition`) `core/schema/decomposition.json:8`; |
| `DictionaryLearning` | have: estimator `DictionaryLearning` (exported: top level, `decomposition`) `core/schema/xdecomp.json:453`; |
| `FactorAnalysis` | have: estimator `FactorAnalysis` (exported: top level, `decomposition`) `core/schema/xdecomp.json:381`; |
| `FastICA` | have: estimator `FastICA` (exported: top level, `decomposition`) `core/schema/xdecomp.json:294`; |
| `IncrementalPCA` | have: estimator `IncrementalPCA` (exported: top level, `decomposition`) `core/schema/xdecomp.json:8`; |
| `KernelPCA` | have: estimator `KernelPCA` (exported: top level, `decomposition`) `core/schema/xneighbors.json:329`; |
| `LatentDirichletAllocation` | have: estimator `LatentDirichletAllocation` (exported: top level, `decomposition`) `core/schema/xdecomp.json:997`; |
| `MiniBatchDictionaryLearning` | have: estimator `MiniBatchDictionaryLearning` (exported: top level, `decomposition`) `core/schema/xdecomp.json:558`; |
| `MiniBatchNMF` | written (lane w736, not yet run): `core/schema/xdecomp.json` over `NMF`'s multiplicative update; |
| `MiniBatchSparsePCA` | have: estimator `MiniBatchSparsePCA` (exported: top level, `decomposition`) `core/schema/xdecomp.json:810`; |
| `SparseCoder` | have: estimator `SparseCoder` (exported: top level, `decomposition`) `core/schema/xdecomp.json:666`; |
| `SparsePCA` | have: estimator `SparsePCA` (exported: top level, `decomposition`) `core/schema/xdecomp.json:735`; |
| `TruncatedSVD` | have: estimator `TruncatedSVD` (exported: top level, `decomposition`) `core/schema/decomposition.json:133`; |
| `dict_learning` | **missing** |
| `dict_learning_online` | **missing** |
| `fastica` | **missing** |
| `non_negative_factorization` | **missing** |
| `randomized_svd` | have: function `mojolearn.randomized_svd` `core/schema/functions/decomposition.json:107`; |
| `sparse_encode` | have: function `mojolearn.sparse_encode` `core/schema/functions/decomposition.json:136`; |

### sklearn.discriminant_analysis — have 2, missing 0

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `LinearDiscriminantAnalysis` | have: estimator `LinearDiscriminantAnalysis` (exported: top level, `discriminant_analysis`) `core/schema/discriminant.json:8`; |
| `QuadraticDiscriminantAnalysis` | have: estimator `QuadraticDiscriminantAnalysis` (exported: top level, `discriminant_analysis`) `core/schema/discriminant.json:395`; |

### sklearn.dummy — have 0, missing 2

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `DummyClassifier` | written (lane w743, not yet run): `core/schema/dummy.json`, `x_prep/dummy_member.mojo`; |
| `DummyRegressor` | written (lane w743, not yet run): `core/schema/dummy.json`, `x_prep/dummy_member.mojo`; |

### sklearn.ensemble — have 16, missing 2

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `AdaBoostClassifier` | have: estimator `AdaBoostClassifier` (exported: top level, `ensemble`) `core/schema/ensemble_boost.json:190`; |
| `AdaBoostRegressor` | have: estimator `AdaBoostRegressor` (exported: top level, `ensemble`) `core/schema/ensemble_boost.json:273`; |
| `BaggingClassifier` | have: estimator `BaggingClassifier` (exported: top level, `ensemble`) `core/schema/ensemble_boost.json:8`; |
| `BaggingRegressor` | have: estimator `BaggingRegressor` (exported: top level, `ensemble`) `core/schema/ensemble_boost.json:101`; |
| `ExtraTreesClassifier` | have: estimator `ExtraTreesClassifier` (exported: top level, `ensemble,extratrees`) `core/schema/extra_trees.json:8`; |
| `ExtraTreesRegressor` | have: estimator `ExtraTreesRegressor` (exported: top level, `ensemble,extratrees`) `core/schema/extra_trees.json:601`; |
| `GradientBoostingClassifier` | have: estimator `GradientBoostingClassifier` (exported: top level, `ensemble`) `core/schema/gbdt.json:108`; |
| `GradientBoostingRegressor` | have: estimator `GradientBoostingRegressor` (exported: top level, `ensemble`) `core/schema/gbdt.json:188`; |
| `HistGradientBoostingClassifier` | **missing** |
| `HistGradientBoostingRegressor` | **missing** |
| `IsolationForest` | have: estimator `IsolationForest` (exported: top level, `ensemble`) `core/schema/isolation_forest.json:8`; |
| `RandomForestClassifier` | have: estimator `RandomForestClassifier` (exported: top level, `ensemble,randomforest`) `core/schema/forest.json:8`; |
| `RandomForestRegressor` | have: estimator `RandomForestRegressor` (exported: top level, `ensemble,randomforest`) `core/schema/forest.json:757`; |
| `RandomTreesEmbedding` | have: estimator `RandomTreesEmbedding` (exported: top level, `ensemble`) `core/schema/trees_extra.json:8`; |
| `StackingClassifier` | have: estimator `StackingClassifier` (exported: top level, `ensemble`) `core/schema/ensemble_vote.json:142`; |
| `StackingRegressor` | have: estimator `StackingRegressor` (exported: top level, `ensemble`) `core/schema/ensemble_vote.json:222`; |
| `VotingClassifier` | have: estimator `VotingClassifier` (exported: top level, `ensemble`) `core/schema/ensemble_vote.json:9`; |
| `VotingRegressor` | have: estimator `VotingRegressor` (exported: top level, `ensemble`) `core/schema/ensemble_vote.json:83`; |

### sklearn.feature_extraction — have 0, missing 14

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `DictVectorizer` | **missing** |
| `FeatureHasher` | **missing** |
| `grid_to_graph` | written (lane w742, not yet run): `core/schema/functions/feature_extraction_image.json`; CSR, not COO |
| `img_to_graph` | written (lane w742, not yet run): the same file; float32 |
| `image.extract_patches_2d` | written (lane w742, not yet run): the same file; float32, its own draws |
| `image.reconstruct_from_patches_2d` | written (lane w742, not yet run): the same file; float32 |
| `image.PatchExtractor` | written (lane w742, not yet run): `core/schema/feature_extraction_image.json` |
| `text.HashingVectorizer` | **missing** |
| `text.CountVectorizer` | **missing** |
| `text.TfidfTransformer` | **missing** |
| `text.TfidfVectorizer` | **missing** |
| `text.strip_accents_unicode` | **missing** |
| `text.strip_accents_ascii` | **missing** |
| `text.strip_tags` | **missing** |

### sklearn.feature_selection — have 9, missing 9

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `RFE` | have: estimator `RFE` (exported: top level, `feature_selection`) `core/schema/ensemble_select.json:8`; |
| `RFECV` | **missing** |
| `GenericUnivariateSelect` | **missing** |
| `SelectFdr` | **missing** |
| `SelectFpr` | **missing** |
| `SelectFromModel` | **missing** |
| `SelectFwe` | **missing** |
| `SelectKBest` | have: estimator `SelectKBest` (exported: top level, `feature_selection`) `core/schema/select.json:45`; |
| `SelectPercentile` | **missing** |
| `SequentialFeatureSelector` | **missing** |
| `VarianceThreshold` | have: estimator `VarianceThreshold` (exported: top level, `feature_selection`) `core/schema/select.json:8`; |
| `chi2` | have: function `mojolearn.chi2` `core/schema/functions/prep.json:27`; |
| `f_classif` | have: function `mojolearn.f_classif` `core/schema/functions/prep.json:7`; |
| `f_oneway` | **missing** |
| `f_regression` | have: function `mojolearn.f_regression` `core/schema/functions/prep.json:47`; |
| `mutual_info_classif` | have: function `mojolearn.mutual_info_classif` `core/schema/functions/prep.json:90`; |
| `mutual_info_regression` | have: function `mojolearn.mutual_info_regression` `core/schema/functions/prep.json:115`; |
| `r_regression` | have: function `mojolearn.r_regression` `core/schema/functions/prep.json:69`; |

### sklearn.frozen — have 0, missing 1

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `FrozenEstimator` | **missing** |

### sklearn.gaussian_process — have 8, missing 6

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `GaussianProcessClassifier` | have: estimator `GaussianProcessClassifier` (exported: top level, `gaussian_process`) `core/schema/gp.json:165`; |
| `GaussianProcessRegressor` | have: estimator `GaussianProcessRegressor` (exported: top level, `gaussian_process`) `core/schema/gp.json:8`; |
| `kernels.CompoundKernel` | **missing** |
| `kernels.Sum` | have: estimator `Sum` (exported: top level) `core/schema/gp_kernels.json:164`; |
| `kernels.Product` | have: estimator `Product` (exported: top level) `core/schema/gp_kernels.json:195`; |
| `kernels.Exponentiation` | have: estimator `Exponentiation` `core/schema/gp_kernels.json` (lane w737); |
| `kernels.ConstantKernel` | have: estimator `ConstantKernel` (exported: top level, `gaussian_process`) `core/schema/gp_kernels.json:8`; |
| `kernels.WhiteKernel` | have: estimator `WhiteKernel` (exported: top level, `gaussian_process`) `core/schema/gp_kernels.json:33`; |
| `kernels.RBF` | have: estimator `RBF` (exported: top level, `gaussian_process`) `core/schema/gp_kernels.json:58`; |
| `kernels.Matern` | have: estimator `Matern` (exported: top level, `gaussian_process`) `core/schema/gp_kernels.json:84`; |
| `kernels.RationalQuadratic` | have: estimator `RationalQuadratic` `core/schema/gp_kernels.json` (lane w737); |
| `kernels.ExpSineSquared` | have: estimator `ExpSineSquared` `core/schema/gp_kernels.json` (lane w737); |
| `kernels.DotProduct` | have: estimator `DotProduct` `core/schema/gp_kernels.json` (lane w737); |
| `kernels.PairwiseKernel` | have: estimator `PairwiseKernel` `core/schema/gp_kernels.json` (lane w737); |

### sklearn.impute — have 3, missing 1

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `KNNImputer` | have: estimator `KNNImputer` (exported: top level, `impute`) `core/schema/xneighbors.json:744`; |
| `MissingIndicator` | **missing** |
| `SimpleImputer` | have: estimator `SimpleImputer` (exported: top level, `impute`) `core/schema/prep.json:406`; |
| `IterativeImputer` | have: estimator `IterativeImputer` (exported: top level, `impute`) `core/schema/ensemble_select.json:116`; |

### sklearn.inspection — have 0, missing 4

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `DecisionBoundaryDisplay` | **missing** |
| `PartialDependenceDisplay` | **missing** |
| `partial_dependence` | **missing** |
| `permutation_importance` | **missing** |

### sklearn.isotonic — have 1, missing 2

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `IsotonicRegression` | have: estimator `IsotonicRegression` (exported: top level, `isotonic`) `core/schema/xlinear.json:501`; |
| `check_increasing` | **missing** |
| `isotonic_regression` | **missing** |

### sklearn.kernel_approximation — have 5, missing 0

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `PolynomialCountSketch` | have: estimator `PolynomialCountSketch` (exported: top level, `kernel_approximation`) `core/schema/xneighbors.json:478`; |
| `RBFSampler` | have: estimator `RBFSampler` (exported: top level, `kernel_approximation,kernel_methods`) `core/schema/kernel_approx.json:102`; |
| `SkewedChi2Sampler` | have: estimator `SkewedChi2Sampler` (exported: top level, `kernel_approximation`) `core/schema/xneighbors.json:551`; |
| `AdditiveChi2Sampler` | have: estimator `AdditiveChi2Sampler` (exported: top level, `kernel_approximation`) `core/schema/xneighbors.json:507`; |
| `Nystroem` | have: estimator `Nystroem` (exported: top level, `kernel_approximation,kernel_methods`) `core/schema/kernel_approx.json:8`; |

### sklearn.kernel_ridge — have 1, missing 0

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `KernelRidge` | have: estimator `KernelRidge` (exported: top level, `kernel_methods,kernel_ridge`) `core/schema/kernel_ridge.json:8`; |

### sklearn.linear_model — have 25, missing 19

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `ARDRegression` | have: estimator `ARDRegression` (exported: top level, `linear_model`) `core/schema/xlinear.json:171`; |
| `BayesianRidge` | have: estimator `BayesianRidge` (exported: top level, `linear_model`) `core/schema/xlinear.json:130`; |
| `ElasticNet` | have: estimator `ElasticNet` (exported: top level, `linear_model`) `core/schema/cd.json:8`; |
| `ElasticNetCV` | have: estimator `ElasticNetCV` (exported: top level, `linear_model`) `core/schema/xlinear.json:412`; |
| `GammaRegressor` | have: estimator `GammaRegressor` (exported: top level, `linear_model`) `core/schema/xlinear.json:37`; |
| `HuberRegressor` | have: estimator `HuberRegressor` (exported: top level, `linear_model`) `core/schema/xlinear.json:100`; |
| `Lars` | have: estimator `Lars` (exported: top level, `linear_model`) `core/schema/xlinear.json:209`; |
| `LarsCV` | **missing** |
| `Lasso` | have: estimator `Lasso` (exported: top level, `linear_model`) `core/schema/cd.json:112`; |
| `LassoCV` | have: estimator `LassoCV` (exported: top level, `linear_model`) `core/schema/xlinear.json:371`; |
| `LassoLars` | have: estimator `LassoLars` (exported: top level, `linear_model`) `core/schema/xlinear.json:242`; |
| `LassoLarsCV` | **missing** |
| `LassoLarsIC` | **missing** |
| `LinearRegression` | have: estimator `LinearRegression` (exported: top level, `linear_model`) `core/schema/linear.json:8`; |
| `LogisticRegression` | have: estimator `LogisticRegression` (exported: top level, `linear_model`) `core/schema/logistic.json:8`; |
| `LogisticRegressionCV` | have: estimator `LogisticRegressionCV` (exported: top level, `linear_model`) `core/schema/xlinear.json:455`; |
| `MultiTaskElasticNet` | **missing** |
| `MultiTaskElasticNetCV` | **missing** |
| `MultiTaskLasso` | **missing** |
| `MultiTaskLassoCV` | **missing** |
| `OrthogonalMatchingPursuit` | **missing** |
| `OrthogonalMatchingPursuitCV` | **missing** |
| `PassiveAggressiveClassifier` | have: estimator `PassiveAggressiveClassifier` (exported: top level, `linear_model`) `core/schema/sgd.json:151`; |
| `PassiveAggressiveRegressor` | have: estimator `PassiveAggressiveRegressor` (exported: top level, `linear_model`) `core/schema/sgd.json:196`; |
| `Perceptron` | have: estimator `Perceptron` (exported: top level, `linear_model`) `core/schema/sgd.json:105`; |
| `PoissonRegressor` | have: estimator `PoissonRegressor` (exported: top level, `linear_model`) `core/schema/xlinear.json:8`; |
| `QuantileRegressor` | have: estimator `QuantileRegressor` (exported: top level, `linear_model`) `core/schema/xlinear.json:278`; |
| `RANSACRegressor` | **missing** |
| `Ridge` | have: estimator `Ridge` (exported: top level, `linear_model`) `core/schema/linear.json:132`; |
| `RidgeCV` | have: estimator `RidgeCV` (exported: top level, `linear_model`) `core/schema/xlinear.json:340`; |
| `RidgeClassifier` | have: estimator `RidgeClassifier` (exported: top level, `linear_model`) `core/schema/xlinear.json:307`; |
| `RidgeClassifierCV` | **missing** |
| `SGDClassifier` | have: estimator `SGDClassifier` (exported: top level, `linear_model`) `core/schema/sgd.json:8`; |
| `SGDOneClassSVM` | have: estimator `SGDOneClassSVM` (exported: top level, `linear_model`) `core/schema/sgd.json:238`; |
| `SGDRegressor` | have: estimator `SGDRegressor` (exported: top level, `linear_model`) `core/schema/sgd.json:59`; |
| `TheilSenRegressor` | **missing** |
| `TweedieRegressor` | have: estimator `TweedieRegressor` (exported: top level, `linear_model`) `core/schema/xlinear.json:67`; |
| `enet_path` | **missing** |
| `lars_path` | **missing** |
| `lars_path_gram` | **missing** |
| `lasso_path` | **missing** |
| `orthogonal_mp` | **missing** |
| `orthogonal_mp_gram` | **missing** |
| `ridge_regression` | **missing** |

### sklearn.manifold — have 8, missing 2

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `MDS` | have: estimator `MDS` (exported: top level, `manifold`) `core/schema/xdecomp.json:1270`; |
| `TSNE` | have: estimator `TSNE` (exported: top level, `manifold`) `core/schema/tsne.json:8`; |
| `ClassicalMDS` | have: estimator `ClassicalMDS` (exported: top level, `manifold`) `core/schema/xdecomp.json:1354`; |
| `Isomap` | have: estimator `Isomap` (exported: top level, `manifold`) `core/schema/xdecomp.json:1097`; |
| `LocallyLinearEmbedding` | have: estimator `LocallyLinearEmbedding` (exported: top level, `manifold`) `core/schema/xdecomp.json:1192`; |
| `SpectralEmbedding` | have: estimator `SpectralEmbedding` (exported: top level, `manifold`) `core/schema/spectral.json:253`; |
| `locally_linear_embedding` | **missing** |
| `smacof` | **missing** |
| `spectral_embedding` | have: function `mojolearn.manifold.spectral_embedding` `core/schema/functions/manifold.json:7`; |
| `trustworthiness` | have: function `mojolearn.metrics.trustworthiness` `core/schema/functions/metrics.json:1066`; |

### sklearn.metrics — have 69, missing 17

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `ConfusionMatrixDisplay` | **missing** |
| `DetCurveDisplay` | **missing** |
| `DistanceMetric` | **missing** |
| `PrecisionRecallDisplay` | **missing** |
| `PredictionErrorDisplay` | **missing** |
| `RocCurveDisplay` | **missing** |
| `accuracy_score` | have: function `mojolearn.metrics.accuracy_score` `core/schema/functions/metrics.json:716`; |
| `adjusted_mutual_info_score` | have: function `mojolearn.metrics.adjusted_mutual_info_score` `core/schema/functions/metrics.json:1498`; |
| `adjusted_rand_score` | have: function `mojolearn.metrics.adjusted_rand_score` `core/schema/functions/metrics.json:888`; |
| `auc` | have: function `mojolearn.metrics.auc` `core/schema/functions/metrics.json:582`; |
| `average_precision_score` | have: function `mojolearn.metrics.average_precision_score` `core/schema/functions/metrics.json:1363`; |
| `balanced_accuracy_score` | have: function `mojolearn.metrics.balanced_accuracy_score` `core/schema/functions/metrics.json:1102`; |
| `brier_score_loss` | have: function `mojolearn.metrics.brier_score_loss` `core/schema/functions/metrics.json:1411`; |
| `calinski_harabasz_score` | have: function `mojolearn.metrics.calinski_harabasz_score` `core/schema/functions/metrics.json:1516`; |
| `check_scoring` | **missing** |
| `class_likelihood_ratios` | have: function `mojolearn.metrics.class_likelihood_ratios` `core/schema/functions/metrics.json:1124`; |
| `classification_report` | have: function `mojolearn.metrics.classification_report` `core/schema/functions/metrics.json:1150`; |
| `cohen_kappa_score` | have: function `mojolearn.metrics.cohen_kappa_score` `core/schema/functions/metrics.json:1176`; |
| `completeness_score` | have: function `mojolearn.metrics.completeness_score` `core/schema/functions/metrics.json:902`; |
| `confusion_matrix` | have: function `mojolearn.metrics.confusion_matrix` `core/schema/functions/metrics.json:736`; |
| `confusion_matrix_at_thresholds` | **missing** |
| `consensus_score` | **missing** |
| `coverage_error` | have: function `mojolearn.metrics.coverage_error` `core/schema/functions/metrics.json:516`; |
| `d2_absolute_error_score` | have: function `mojolearn.metrics.d2_absolute_error_score` `core/schema/functions/metrics.json:336`; |
| `d2_brier_score` | have: function `mojolearn.metrics.d2_brier_score` `core/schema/functions/metrics.json:1433`; |
| `d2_log_loss_score` | have: function `mojolearn.metrics.d2_log_loss_score` `core/schema/functions/metrics.json:1457`; |
| `d2_pinball_score` | have: function `mojolearn.metrics.d2_pinball_score` `core/schema/functions/metrics.json:439`; |
| `d2_tweedie_score` | have: function `mojolearn.metrics.d2_tweedie_score` `core/schema/functions/metrics.json:414`; |
| `davies_bouldin_score` | have: function `mojolearn.metrics.davies_bouldin_score` `core/schema/functions/metrics.json:1557`; |
| `dcg_score` | have: function `mojolearn.metrics.dcg_score` `core/schema/functions/metrics.json:467`; |
| `det_curve` | have: function `mojolearn.metrics.det_curve` `core/schema/functions/metrics.json:631`; |
| `euclidean_distances` | **missing** |
| `explained_variance_score` | have: function `mojolearn.metrics.explained_variance_score` `core/schema/functions/metrics.json:212`; |
| `f1_score` | have: function `mojolearn.metrics.f1_score` `core/schema/functions/metrics.json:811`; |
| `fbeta_score` | have: function `mojolearn.metrics.fbeta_score` `core/schema/functions/metrics.json:1200`; |
| `fowlkes_mallows_score` | have: function `mojolearn.metrics.fowlkes_mallows_score` `core/schema/functions/metrics.json:931`; |
| `get_scorer` | have: function `mojolearn.model_selection.get_scorer` `core/schema/functions/model_selection.json:133`; |
| `get_scorer_names` | have: function `mojolearn.model_selection.get_scorer_names` `core/schema/functions/model_selection.json:120`; |
| `hamming_loss` | have: function `mojolearn.metrics.hamming_loss` `core/schema/functions/metrics.json:1227`; |
| `hinge_loss` | have: function `mojolearn.metrics.hinge_loss` `core/schema/functions/metrics.json:1479`; |
| `homogeneity_completeness_v_measure` | have: function `mojolearn.metrics.homogeneity_completeness_v_measure` `core/schema/functions/metrics.json:948`; |
| `homogeneity_score` | have: function `mojolearn.metrics.homogeneity_score` `core/schema/functions/metrics.json:969`; |
| `jaccard_score` | have: function `mojolearn.metrics.jaccard_score` `core/schema/functions/metrics.json:1245`; |
| `label_ranking_average_precision_score` | have: function `mojolearn.metrics.label_ranking_average_precision_score` `core/schema/functions/metrics.json:538`; |
| `label_ranking_loss` | have: function `mojolearn.metrics.label_ranking_loss` `core/schema/functions/metrics.json:560`; |
| `log_loss` | have: function `mojolearn.metrics.log_loss` `core/schema/functions/metrics.json:693`; |
| `make_scorer` | have: estimator `make_scorer` (exported: top level, `model_selection`) `core/schema/scorer.json:8`; |
| `matthews_corrcoef` | have: function `mojolearn.metrics.matthews_corrcoef` `core/schema/functions/metrics.json:1271`; |
| `max_error` | have: function `mojolearn.metrics.max_error` `core/schema/functions/metrics.json:268`; |
| `mean_absolute_error` | have: function `mojolearn.metrics.mean_absolute_error` `core/schema/functions/metrics.json:58`; |
| `mean_absolute_percentage_error` | have: function `mojolearn.metrics.mean_absolute_percentage_error` `core/schema/functions/metrics.json:160`; |
| `mean_gamma_deviance` | have: function `mojolearn.metrics.mean_gamma_deviance` `core/schema/functions/metrics.json:313`; |
| `mean_pinball_loss` | have: function `mojolearn.metrics.mean_pinball_loss` `core/schema/functions/metrics.json:363`; |
| `mean_poisson_deviance` | have: function `mojolearn.metrics.mean_poisson_deviance` `core/schema/functions/metrics.json:290`; |
| `mean_squared_error` | have: function `mojolearn.metrics.mean_squared_error` `core/schema/functions/metrics.json:33`; |
| `mean_squared_log_error` | have: function `mojolearn.metrics.mean_squared_log_error` `core/schema/functions/metrics.json:108`; |
| `mean_tweedie_deviance` | have: function `mojolearn.metrics.mean_tweedie_deviance` `core/schema/functions/metrics.json:390`; |
| `median_absolute_error` | have: function `mojolearn.metrics.median_absolute_error` `core/schema/functions/metrics.json:186`; |
| `metric_at_thresholds` | **missing** |
| `multilabel_confusion_matrix` | have: function `mojolearn.metrics.multilabel_confusion_matrix` `core/schema/functions/metrics.json:1289`; |
| `mutual_info_score` | have: function `mojolearn.metrics.mutual_info_score` `core/schema/functions/metrics.json:997`; |
| `nan_euclidean_distances` | **missing** |
| `ndcg_score` | have: function `mojolearn.metrics.ndcg_score` `core/schema/functions/metrics.json:492`; |
| `normalized_mutual_info_score` | have: function `mojolearn.metrics.normalized_mutual_info_score` `core/schema/functions/metrics.json:1574`; |
| `pair_confusion_matrix` | have: function `mojolearn.metrics.pair_confusion_matrix` `core/schema/functions/metrics.json:1592`; |
| `pairwise_distances` | **missing** |
| `pairwise_distances_argmin` | **missing** |
| `pairwise_distances_argmin_min` | **missing** |
| `pairwise_distances_chunked` | **missing** |
| `pairwise_kernels` | **missing** |
| `precision_recall_curve` | have: function `mojolearn.metrics.precision_recall_curve` `core/schema/functions/metrics.json:862`; |
| `precision_recall_fscore_support` | have: function `mojolearn.metrics.precision_recall_fscore_support` `core/schema/functions/metrics.json:1312`; |
| `precision_score` | have: function `mojolearn.metrics.precision_score` `core/schema/functions/metrics.json:759`; |
| `r2_score` | have: function `mojolearn.metrics.r2_score` `core/schema/functions/metrics.json:7`; |
| `rand_score` | have: function `mojolearn.metrics.rand_score` `core/schema/functions/metrics.json:1014`; |
| `recall_score` | have: function `mojolearn.metrics.recall_score` `core/schema/functions/metrics.json:785`; |
| `roc_auc_score` | have: function `mojolearn.metrics.roc_auc_score` `core/schema/functions/metrics.json:837`; |
| `roc_curve` | have: function `mojolearn.metrics.roc_curve` `core/schema/functions/metrics.json:604`; |
| `root_mean_squared_error` | have: function `mojolearn.metrics.root_mean_squared_error` `core/schema/functions/metrics.json:83`; |
| `root_mean_squared_log_error` | have: function `mojolearn.metrics.root_mean_squared_log_error` `core/schema/functions/metrics.json:134`; |
| `silhouette_samples` | have: function `mojolearn.metrics.silhouette_samples` `core/schema/functions/metrics.json:1028`; |
| `silhouette_score` | have: function `mojolearn.metrics.silhouette_score` `core/schema/functions/metrics.json:1046`; |
| `top_k_accuracy_score` | have: function `mojolearn.metrics.top_k_accuracy_score` `core/schema/functions/metrics.json:1387`; |
| `v_measure_score` | have: function `mojolearn.metrics.v_measure_score` `core/schema/functions/metrics.json:1085`; |
| `zero_one_loss` | have: function `mojolearn.metrics.zero_one_loss` `core/schema/functions/metrics.json:1343`; |
| `cluster.contingency_matrix` | have: function `mojolearn.metrics.contingency_matrix` `core/schema/functions/metrics.json:1533`; |

### sklearn.mixture — have 2, missing 0

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `BayesianGaussianMixture` | have: estimator `BayesianGaussianMixture` (exported: top level, `mixture`) `core/schema/xcluster.json:793`; |
| `GaussianMixture` | have: estimator `GaussianMixture` (exported: top level, `mixture`) `core/schema/mixture.json:8`; |

### sklearn.model_selection — have 29, missing 4

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `FixedThresholdClassifier` | **missing** |
| `GridSearchCV` | have: estimator `GridSearchCV` (exported: top level, `model_selection`) `core/schema/ensemble_search.json:8`; |
| `GroupKFold` | have: estimator `GroupKFold` (exported: top level, `model_selection`) `core/schema/split.json:84`; |
| `GroupShuffleSplit` | have: estimator `GroupShuffleSplit` (exported: top level, `model_selection`) `core/schema/split.json:433`; |
| `HalvingGridSearchCV` | have: estimator `HalvingGridSearchCV` (exported: top level, `model_selection`) `core/schema/ensemble_search.json:453`; |
| `HalvingRandomSearchCV` | have: estimator `HalvingRandomSearchCV` (exported: top level, `model_selection`) `core/schema/ensemble_search.json:695`; |
| `KFold` | have: estimator `KFold` (exported: top level, `model_selection`) `core/schema/split.json:8`; |
| `LearningCurveDisplay` | **missing** |
| `LeaveOneGroupOut` | have: estimator `LeaveOneGroupOut` (exported: top level, `model_selection`) `core/schema/split.json:271`; |
| `LeaveOneOut` | have: estimator `LeaveOneOut` (exported: top level, `model_selection`) `core/schema/split.json:192`; |
| `LeavePGroupsOut` | have: estimator `LeavePGroupsOut` (exported: top level, `model_selection`) `core/schema/split.json:301`; |
| `LeavePOut` | have: estimator `LeavePOut` (exported: top level, `model_selection`) `core/schema/split.json:223`; |
| `ParameterGrid` | have: estimator `ParameterGrid` (exported: top level, `model_selection`) `core/schema/split.json:571`; |
| `ParameterSampler` | have: estimator `ParameterSampler` (exported: top level, `model_selection`) `core/schema/split.json:602`; |
| `PredefinedSplit` | have: estimator `PredefinedSplit` (exported: top level, `model_selection`) `core/schema/split.json:333`; |
| `RandomizedSearchCV` | have: estimator `RandomizedSearchCV` (exported: top level, `model_selection`) `core/schema/ensemble_search.json:238`; |
| `RepeatedKFold` | have: estimator `RepeatedKFold` (exported: top level, `model_selection`) `core/schema/split.json:505`; |
| `RepeatedStratifiedKFold` | have: estimator `RepeatedStratifiedKFold` (exported: top level, `model_selection`) `core/schema/split.json:538`; |
| `ShuffleSplit` | have: estimator `ShuffleSplit` (exported: top level, `model_selection`) `core/schema/split.json:399`; |
| `StratifiedGroupKFold` | have: estimator `StratifiedGroupKFold` (exported: top level, `model_selection`) `core/schema/split.json:121`; |
| `StratifiedKFold` | have: estimator `StratifiedKFold` (exported: top level, `model_selection`) `core/schema/split.json:46`; |
| `StratifiedShuffleSplit` | have: estimator `StratifiedShuffleSplit` (exported: top level, `model_selection`) `core/schema/split.json:468`; |
| `TimeSeriesSplit` | have: estimator `TimeSeriesSplit` (exported: top level, `model_selection`) `core/schema/split.json:158`; |
| `TunedThresholdClassifierCV` | **missing** |
| `ValidationCurveDisplay` | **missing** |
| `check_cv` | have: function `mojolearn.model_selection.check_cv` `core/schema/functions/model_selection.json:70`; |
| `cross_val_predict` | have: function `mojolearn.model_selection.cross_val_predict` `core/schema/functions/model_selection_cv.json:55`; |
| `cross_val_score` | have: function `mojolearn.cross_val_score` `core/schema/functions/model_selection_cv_top.json:6`; function `mojolearn.parallel_model_selection.cross_val_score` `core/schema/functions/model_selection_cv_top.json:6`; |
| `cross_validate` | have: function `mojolearn.model_selection.cross_validate` `core/schema/functions/model_selection_cv.json:7`; |
| `learning_curve` | have: function `mojolearn.model_selection.learning_curve` `core/schema/functions/model_selection_cv.json:127`; |
| `permutation_test_score` | have: function `mojolearn.model_selection.permutation_test_score` `core/schema/functions/model_selection_cv.json:172`; |
| `train_test_split` | have: function `mojolearn.model_selection.train_test_split` `core/schema/functions/model_selection.json:94`; |
| `validation_curve` | have: function `mojolearn.model_selection.validation_curve` `core/schema/functions/model_selection_cv.json:87`; |

### sklearn.multiclass — have 1, missing 2

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `OneVsOneClassifier` | **missing** |
| `OneVsRestClassifier` | have: estimator `OneVsRestClassifier` (exported: top level, `multiclass`) `core/schema/ensemble_vote.json:291`; |
| `OutputCodeClassifier` | **missing** |

### sklearn.multioutput — have 2, missing 2

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `ClassifierChain` | **missing** |
| `MultiOutputClassifier` | have: estimator `MultiOutputClassifier` (exported: top level, `multioutput`) `core/schema/ensemble_vote.json:442`; |
| `MultiOutputRegressor` | have: estimator `MultiOutputRegressor` (exported: top level, `multioutput`) `core/schema/ensemble_vote.json:398`; |
| `RegressorChain` | **missing** |

### sklearn.naive_bayes — have 5, missing 0

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `BernoulliNB` | have: estimator `BernoulliNB` (exported: top level, `naive_bayes`) `core/schema/naive_bayes.json:141`; |
| `CategoricalNB` | have: estimator `CategoricalNB` (exported: top level, `naive_bayes`) `core/schema/naive_bayes.json:297`; |
| `ComplementNB` | have: estimator `ComplementNB` (exported: top level, `naive_bayes`) `core/schema/naive_bayes.json:222`; |
| `GaussianNB` | have: estimator `GaussianNB` (exported: top level, `naive_bayes`) `core/schema/naive_bayes.json:8`; |
| `MultinomialNB` | have: estimator `MultinomialNB` (exported: top level, `naive_bayes`) `core/schema/naive_bayes.json:72`; |

### sklearn.neighbors — have 8, missing 8

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `BallTree` | written (lane w738, not yet run): `core/schema/cluster_ext.json`, `cluster/space_tree.mojo`; |
| `KDTree` | written (lane w738, not yet run): `core/schema/cluster_ext.json`, `cluster/space_tree.mojo`; |
| `KNeighborsClassifier` | have: estimator `KNeighborsClassifier` (exported: top level, `neighbors`) `core/schema/neighbors.json:210`; |
| `KNeighborsRegressor` | have: estimator `KNeighborsRegressor` (exported: top level, `neighbors`) `core/schema/neighbors.json:411`; |
| `KNeighborsTransformer` | written (lane w743, not yet run): `core/schema/neighbors.json` over `NearestNeighbors`' member; |
| `KernelDensity` | have: estimator `KernelDensity` (exported: top level, `density,neighbors`) `core/schema/density.json:8`; |
| `LocalOutlierFactor` | have: estimator `LocalOutlierFactor` (exported: top level, `neighbors`) `core/schema/xneighbors.json:85`; |
| `NearestCentroid` | have: estimator `NearestCentroid` (exported: top level, `neighbors`) `core/schema/xneighbors.json:8`; |
| `NearestNeighbors` | have: estimator `NearestNeighbors` (exported: top level, `neighbors`) `core/schema/neighbors.json:8`; |
| `NeighborhoodComponentsAnalysis` | written (lane w738, not yet run): `core/schema/cluster_ext.json`, `cluster/nca_run.mojo`; |
| `RadiusNeighborsClassifier` | have: estimator `RadiusNeighborsClassifier` (exported: top level, `neighbors`) `core/schema/neighbors.json:751`; |
| `RadiusNeighborsRegressor` | have: estimator `RadiusNeighborsRegressor` (exported: top level, `neighbors`) `core/schema/neighbors.json:961`; |
| `RadiusNeighborsTransformer` | written (lane w743, not yet run): `core/schema/neighbors.json` over `NearestNeighbors`' member; |
| `kneighbors_graph` | **missing** |
| `radius_neighbors_graph` | **missing** |
| `sort_graph_by_row_values` | **missing** |

### sklearn.neural_network — have 2, missing 1

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `BernoulliRBM` | written (lane w743, not yet run): `core/schema/xdecomp.json`, `x_decomp/rbm_run.mojo`; |
| `MLPClassifier` | have: estimator `MLPClassifier` (exported: top level, `neural_network`) `core/schema/mlp.json:446`; |
| `MLPRegressor` | have: estimator `MLPRegressor` (exported: top level, `neural_network`) `core/schema/mlp.json:8`; |

### sklearn.pipeline — have 4, missing 0

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `FeatureUnion` | have: estimator `FeatureUnion` (exported: top level, `pipeline`) `core/schema/compose.json:9`; |
| `Pipeline` | have: estimator `Pipeline` (exported: top level, `pipeline`) `core/schema/pipeline.json:9`; |
| `make_pipeline` | have: estimator `make_pipeline` (exported: top level, `pipeline`) `core/schema/pipeline.json:70`; |
| `make_union` | have: estimator `make_union` (exported: top level, `pipeline`) `core/schema/pipeline.json:97`; |

### sklearn.preprocessing — have 17, missing 12

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `Binarizer` | have: estimator `Binarizer` (exported: top level, `preprocessing`) `core/schema/prep.json:127`; |
| `FunctionTransformer` | **missing** |
| `KBinsDiscretizer` | have: estimator `KBinsDiscretizer` (exported: top level, `preprocessing`) `core/schema/prep.json:482`; |
| `KernelCenterer` | **missing** |
| `LabelBinarizer` | have: estimator `LabelBinarizer` (exported: top level, `preprocessing`) `core/schema/prep.json:1320`; |
| `LabelEncoder` | have: estimator `LabelEncoder` (exported: top level, `preprocessing`) `core/schema/prep.json:1290`; |
| `MaxAbsScaler` | have: estimator `MaxAbsScaler` (exported: top level, `preprocessing`) `core/schema/prep.json:82`; |
| `MinMaxScaler` | have: estimator `MinMaxScaler` (exported: top level, `preprocessing`) `core/schema/scaler.json:242`; |
| `MultiLabelBinarizer` | have: estimator `MultiLabelBinarizer` (exported: top level, `preprocessing`) `core/schema/prep.json:1373`; |
| `Normalizer` | have: estimator `Normalizer` (exported: top level, `preprocessing`) `core/schema/prep.json:168`; |
| `OneHotEncoder` | have: estimator `OneHotEncoder` (exported: top level, `preprocessing`) `core/schema/prep.json:778`; |
| `OrdinalEncoder` | have: estimator `OrdinalEncoder` (exported: top level, `preprocessing`) `core/schema/prep.json:674`; |
| `PolynomialFeatures` | have: estimator `PolynomialFeatures` (exported: top level, `preprocessing`) `core/schema/prep.json:210`; |
| `PowerTransformer` | have: estimator `PowerTransformer` (exported: top level, `preprocessing`) `core/schema/prep.json:350`; |
| `QuantileTransformer` | have: estimator `QuantileTransformer` (exported: top level, `preprocessing`) `core/schema/prep.json:274`; |
| `RobustScaler` | have: estimator `RobustScaler` (exported: top level, `preprocessing`) `core/schema/prep.json:8`; |
| `SplineTransformer` | have: estimator `SplineTransformer` (exported: top level, `preprocessing`) `core/schema/prep.json:579`; |
| `StandardScaler` | have: estimator `StandardScaler` (exported: top level, `preprocessing`) `core/schema/scaler.json:8`; |
| `TargetEncoder` | have: estimator `TargetEncoder` (exported: top level, `preprocessing`) `core/schema/prep.json:876`; |
| `add_dummy_feature` | **missing** |
| `binarize` | **missing** |
| `label_binarize` | **missing** |
| `maxabs_scale` | **missing** |
| `minmax_scale` | **missing** |
| `normalize` | **missing** |
| `power_transform` | **missing** |
| `quantile_transform` | **missing** |
| `robust_scale` | **missing** |
| `scale` | **missing** |

### sklearn.random_projection — have 3, missing 0

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `GaussianRandomProjection` | have: estimator `GaussianRandomProjection` (exported: top level, `random_projection`) `core/schema/xdecomp.json:178`; |
| `SparseRandomProjection` | have: estimator `SparseRandomProjection` (exported: top level, `random_projection`) `core/schema/xdecomp.json:232`; |
| `johnson_lindenstrauss_min_dim` | have: function `mojolearn.johnson_lindenstrauss_min_dim` `core/schema/functions/decomposition.json:169`; |

### sklearn.semi_supervised — have 2, missing 1

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `LabelPropagation` | have: estimator `LabelPropagation` (exported: top level, `semi_supervised`) `core/schema/xneighbors.json:597`; |
| `LabelSpreading` | have: estimator `LabelSpreading` (exported: top level, `semi_supervised`) `core/schema/xneighbors.json:664`; |
| `SelfTrainingClassifier` | **missing** |

### sklearn.svm — have 5, missing 3

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `SVC` | have: estimator `SVC` (exported: top level, `svm`) `core/schema/kernel_svm.json:8`; |
| `SVR` | have: estimator `SVR` (exported: top level, `svm`) `core/schema/kernel_svm.json:213`; |
| `LinearSVC` | have: estimator `LinearSVC` (exported: top level, `svm`) `core/schema/linear_svm.json:8`; |
| `LinearSVR` | have: estimator `LinearSVR` (exported: top level, `svm`) `core/schema/linear_svm.json:127`; |
| `NuSVC` | written (lane w732, not yet run): `core/schema/kernel_svm.json` over `SVC`'s rows; |
| `NuSVR` | written (lane w732, not yet run): `core/schema/kernel_svm.json` over `SVR`'s rows; |
| `OneClassSVM` | have: estimator `OneClassSVM` (exported: top level, `svm`) `core/schema/xneighbors.json:198`; |
| `l1_min_c` | **missing** |

### sklearn.tree — have 2, missing 5

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `DecisionTreeClassifier` | have: estimator `DecisionTreeClassifier` (exported: top level, `tree`) `core/schema/tree.json:8`; |
| `DecisionTreeRegressor` | have: estimator `DecisionTreeRegressor` (exported: top level, `tree`) `core/schema/tree.json:536`; |
| `ExtraTreeClassifier` | written (lane w732, not yet run): `core/schema/tree.json` over `DecisionTreeClassifier`'s rows; |
| `ExtraTreeRegressor` | written (lane w732, not yet run): `core/schema/tree.json` over `DecisionTreeRegressor`'s rows; |
| `export_graphviz` | **missing** |
| `export_text` | **missing** |
| `plot_tree` | **missing** |

### sklearn.utils — have 2, missing 56

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `Bunch` | **missing** |
| `all_estimators` | **missing** |
| `as_float_array` | **missing** |
| `assert_all_finite` | **missing** |
| `check_X_y` | **missing** |
| `check_array` | **missing** |
| `check_consistent_length` | **missing** |
| `check_random_state` | **missing** |
| `check_scalar` | **missing** |
| `check_symmetric` | **missing** |
| `column_or_1d` | **missing** |
| `compute_class_weight` | **missing** |
| `compute_sample_weight` | **missing** |
| `estimator_html_repr` | **missing** |
| `gen_batches` | **missing** |
| `gen_even_slices` | **missing** |
| `get_tags` | **missing** |
| `indexable` | **missing** |
| `murmurhash3_32` | **missing** |
| `resample` | have: function `mojolearn.resample.resample` `core/schema/functions/resample.json:127`; |
| `safe_mask` | **missing** |
| `safe_sqr` | **missing** |
| `shuffle` | **missing** |
| `validation.check_is_fitted` | **missing** |
| `validation.has_fit_parameter` | **missing** |
| `validation.check_non_negative` | **missing** |
| `validation.check_memory` | **missing** |
| `validation.validate_data` | **missing** |
| `multiclass.unique_labels` | **missing** |
| `multiclass.type_of_target` | **missing** |
| `multiclass.is_multilabel` | **missing** |
| `multiclass.check_classification_targets` | **missing** |
| `multiclass.class_distribution` | **missing** |
| `extmath.randomized_svd` | have: function `mojolearn.randomized_svd` `core/schema/functions/decomposition.json:107`; |
| `extmath.randomized_range_finder` | **missing** |
| `extmath.row_norms` | **missing** |
| `extmath.safe_sparse_dot` | **missing** |
| `extmath.softmax` | **missing** |
| `extmath.svd_flip` | **missing** |
| `extmath.weighted_mode` | **missing** |
| `extmath.cartesian` | **missing** |
| `extmath.stable_cumsum` | **missing** |
| `extmath.fast_logdet` | **missing** |
| `extmath.density` | **missing** |
| `extmath.squared_norm` | **missing** |
| `extmath.make_nonnegative` | **missing** |
| `sparsefuncs.mean_variance_axis` | **missing** |
| `sparsefuncs.incr_mean_variance_axis` | **missing** |
| `sparsefuncs.min_max_axis` | **missing** |
| `sparsefuncs.inplace_column_scale` | **missing** |
| `sparsefuncs.inplace_row_scale` | **missing** |
| `sparsefuncs.csc_median_axis_0` | **missing** |
| `sparsefuncs.count_nonzero` | **missing** |
| `graph.single_source_shortest_path_length` | **missing** |
| `random.sample_without_replacement` | **missing** |
| `metaestimators.available_if` | **missing** |
| `discovery.all_displays` | **missing** |
| `discovery.all_functions` | **missing** |

### (top level of `sklearn`) — have 0, missing 5

| scikit-learn 1.9.1 name | Mojolearn |
|---|---|
| `clone` | **missing** |
| `get_config` | **missing** |
| `set_config` | **missing** |
| `config_context` | **missing** |
| `show_versions` | **missing** |
### A.2 The missing names, grouped by how much work each is

Judged from what the core already has (kernels, solvers and estimators read in `src/core/schema/`). "Small" = a new
public name over an existing core routine (a function form of an estimator we have, a selector over score functions we
have, a parameter mapping); "medium" = a new algorithm of moderate size or a new estimator wrapper with its own fit
loop; "large" = a new subsystem.

**Small (a door over work the core already does)**
- Function forms of estimators we have: `cluster.k_means`, `dbscan`, `affinity_propagation`, `mean_shift`,
  `spectral_clustering`, `kmeans_plusplus`, `estimate_bandwidth`, `get_bin_seeds`, `cluster_optics_dbscan`,
  `cluster_optics_xi`, `compute_optics_graph`; `decomposition.fastica`, `dict_learning`, `dict_learning_online`,
  `non_negative_factorization`; `covariance.fast_mcd`; `manifold.locally_linear_embedding`, `smacof`;
  `isotonic.isotonic_regression`, `check_increasing`; `linear_model.ridge_regression`.
- Preprocessing function forms over our transformers: `scale`, `minmax_scale`, `maxabs_scale`, `robust_scale`, `normalize`,
  `binarize`, `power_transform`, `quantile_transform`, `label_binarize`, `add_dummy_feature`; `KernelCenterer`;
  `MissingIndicator` (the indicator our imputers already compute for `add_indicator`).
- Selectors over the score functions we have (`f_classif`, `chi2`, ...): `SelectPercentile`, `SelectFpr`, `SelectFdr`,
  `SelectFwe`, `GenericUnivariateSelect`, `f_oneway` (the ANOVA F our `f_classif` computes); `SelectFromModel`, `RFECV`
  (over `RFE` + our CV splitters).
- Neighbors: `kneighbors_graph`, `radius_neighbors_graph`, `sort_graph_by_row_values`, `KNeighborsTransformer`,
  `RadiusNeighborsTransformer` (over `NearestNeighbors.kneighbors`/`radius_neighbors`), the `kneighbors_graph` method.
- Metrics: `pairwise_distances`, `euclidean_distances`, `nan_euclidean_distances`, `pairwise_distances_argmin(_min)`,
  `pairwise_distances_chunked`, `pairwise_kernels` (our neighbor and kernel-approximation kernels compute these),
  `confusion_matrix_at_thresholds`, `metric_at_thresholds`, `check_scoring`, `consensus_score`; `calibration_curve`;
  moving/aliasing `make_scorer`, `get_scorer`, `get_scorer_names` into `metrics`.
- Linear models whose solver we have: `RidgeClassifierCV` (RidgeCV + RidgeClassifier), `LarsCV`, `LassoLarsCV`,
  `LassoLarsIC` (Lars/LassoLars + CV/IC), `lasso_path`, `enet_path` (coordinate descent; a path exists for Cox,
  `survival.cox_elastic_net_path`), `lars_path`, `lars_path_gram`, `MultiTaskLasso(CV)`/`MultiTaskElasticNet(CV)`
  (coordinate descent with a group penalty), `l1_min_c`.
- Trees: `ExtraTreeClassifier`/`ExtraTreeRegressor` (one tree of our ExtraTrees forests), `export_text`.
- GP kernels: `RationalQuadratic`, `ExpSineSquared`, `DotProduct`, `Exponentiation`, `PairwiseKernel`, `CompoundKernel`.
- `DummyClassifier`, `DummyRegressor`, `make_column_selector` (dtype/name rule), `FrozenEstimator` (a fitted estimator
  whose `fit` does nothing; the core would hold the flag).
- `utils`: `compute_class_weight`, `compute_sample_weight`, `unique_labels`, `type_of_target`, `is_multilabel`,
  `check_classification_targets`, `shuffle`, `gen_batches`, `gen_even_slices`, `murmurhash3_32`, `row_norms`, `softmax`,
  `svd_flip`, `weighted_mode`, `cartesian`, `stable_cumsum`, `fast_logdet`, `density`, `squared_norm`,
  `randomized_range_finder`, `sample_without_replacement`, `mean_variance_axis`, `incr_mean_variance_axis`,
  `min_max_axis`, `single_source_shortest_path_length`; `randomized_svd` exists at top level only.
- Top level: `clone` (our `_Estimator` already implements `get_params`/`__sklearn_clone__`,
  `python_capi/mojolearn_capi/_runtime.py:5990,7534`), `show_versions` (our `runtime_report`), `get_config` /
  `set_config` / `config_context` (our `numeric_mode`/`set_numeric_mode` are the nearest; a context form is new).

**Medium (a new algorithm or meta-estimator with its own loop)**
- `HistGradientBoostingClassifier`/`Regressor` (our binned GBDT kernels exist; scikit-learn's parameter set, multiclass,
  categorical and missing-value handling and early stopping must be mapped), multiclass for `GradientBoostingClassifier`
  and the scikit-learn parameter set of item 1.
- `Birch`, `FeatureAgglomeration`, `ward_tree`, `linkage_tree` (we have `AgglomerativeClustering`), `SpectralBiclustering`,
  `SpectralCoclustering`; `MiniBatchNMF`; `PLSSVD`; `GraphicalLasso`, `GraphicalLassoCV`, `graphical_lasso`.
- `RANSACRegressor`, `TheilSenRegressor`, `OrthogonalMatchingPursuit(CV)`, `orthogonal_mp(_gram)`, `NuSVC`, `NuSVR`.
- Meta-estimators: `OneVsOneClassifier`, `OutputCodeClassifier`, `ClassifierChain`, `RegressorChain`,
  `SelfTrainingClassifier`, `SequentialFeatureSelector`, `FixedThresholdClassifier`, `TunedThresholdClassifierCV`.
- `NeighborhoodComponentsAnalysis`, `BernoulliRBM`, `BallTree`, `KDTree`, `DistanceMetric`.
- `inspection.permutation_importance`, `partial_dependence`; `feature_extraction.image` (`extract_patches_2d`,
  `reconstruct_from_patches_2d`, `PatchExtractor`, `img_to_graph`, `grid_to_graph`).
- `datasets.make_*` generators (19 names: random draws through `core/seed_none.mojo`'s groups) and the svmlight reader /
  writer (`load_svmlight_file(s)`, `dump_svmlight_file`).
- `FunctionTransformer`: scikit-learn's form takes a Python callable, which the core cannot call ("The core is Mojo
  only"); it can exist only with named built-in functions (as our `Log1pTransformer`, `ArcsinhTransformer` are) and a
  refusal of callables.

**Large (a new subsystem, or outside what the core can hold; for Andrew to decide)**
- `feature_extraction.text` (`CountVectorizer`, `TfidfVectorizer`, `HashingVectorizer`, `TfidfTransformer`,
  `strip_accents_*`, `strip_tags`), `DictVectorizer`, `FeatureHasher`: string tokenizing, vocabulary building and sparse
  outputs in the core (our BPE tokenizers are the nearest code).
- `datasets.load_*` (bundled data files in the package) and `datasets.fetch_*` / `get_data_home` / `clear_data_home` /
  `fetch_file` (network downloads and a cache directory).
- The plotting names (`ConfusionMatrixDisplay`, `RocCurveDisplay`, `DetCurveDisplay`, `PrecisionRecallDisplay`,
  `PredictionErrorDisplay`, `CalibrationDisplay`, `DecisionBoundaryDisplay`, `PartialDependenceDisplay`,
  `LearningCurveDisplay`, `ValidationCurveDisplay`, `plot_tree`, `export_graphviz`): they draw with matplotlib, which the
  core cannot import; only an adapter could hold them, and the rules say adapters compute nothing.
- The Python input-validation helpers of `utils` (`check_array`, `check_X_y`, `as_float_array`, `assert_all_finite`,
  `column_or_1d`, `check_consistent_length`, `indexable`, `safe_mask`, `check_scalar`, `check_symmetric`,
  `check_random_state`, `check_is_fitted`, `has_fit_parameter`, `check_non_negative`, `check_memory`, `validate_data`,
  `Bunch`, `all_estimators`, `all_displays`, `all_functions`, `get_tags`, `estimator_html_repr`, `available_if`,
  `safe_sparse_dot`, the `inplace_*` sparse scalers, `csc_median_axis_0`, `count_nonzero`, `make_nonnegative`,
  `resample` with scikit-learn's signature): these are scikit-learn's own Python plumbing; in our design admission is
  done in the core, so they would be thin public doors at most.


## B. Is what we have written the scikit-learn way (only differences)

### B.0 Differences common to every estimator (not repeated per entry)

- **Two extra keyword parameters on every estimator**: `numeric_mode` (`identical`/`fast`) and `device` (`gpu`/`cpu`).
  They have no scikit-learn counterpart; they are keyword-only and default to None, so scikit-learn calls are unaffected.
- **`get_params`, `set_params`, `__sklearn_tags__`, `__sklearn_clone__`** come from the Python adapter's base class
  `_Estimator` (`python_capi/mojolearn_capi/_runtime.py:5759`, `:5990`, `:6021`, `:6151`, `:7534`), so
  `sklearn.base.clone` and scikit-learn meta-estimators can drive ours; they are not schema methods, so the other
  languages' adapters do not get them from the schema. There is no `mojolearn.clone`.
- **`feature_names_in_` is on none of our 443 estimator entries** (`jq` count 0). scikit-learn sets it whenever `X` has
  string column names (a DataFrame); downstream code reading it breaks.
- **Not offered**: `set_output` (pandas/polars output), metadata routing (`get_metadata_routing`, `set_fit_request`, ...),
  `set_callbacks` (new in 1.9).
- **Seeds**: `random_state` defaults to 0 on many fits where scikit-learn says None; this is AGENTS.md part 2 "Unseeded
  calls: fits and searches are fixed". Splitters keep None. The parameter is the same; the docstring must state the
  difference ("Parameters are what people expect").
- **Positional versus keyword-only**: where ours is positional and scikit-learn keyword-only (KMeans, TSNE,
  GaussianMixture, RBFSampler, Nystroem, KernelRidge, NearestNeighbors, DBSCAN), scikit-learn calls still work. The one
  reverse case breaks scikit-learn calls: `StratifiedGroupKFold(5, True, 0)` (ours keyword-only `shuffle`,
  `random_state`; `core/schema/split.json:121`).
- **Defaults "None -> (required)"**: the meta-estimators (`Pipeline`, `FeatureUnion`, `ColumnTransformer`, the searches,
  `Voting*`, `Stacking*`, `RFE`, `OneVsRest`, `MultiOutput*`) and `Sum`/`Product`, `SparseCoder`, `ParameterGrid`, ...
  declare a None default where scikit-learn makes the argument required; calls written for scikit-learn work.
- **`fit(..., sample_weight)` on meta-estimators** (`Voting*`, `Stacking*`, `TransformedTargetRegressor`, `RFE`) is a named
  argument where scikit-learn routes `**fit_params`; the searches take `groups` by name where scikit-learn takes it in
  `**params`. Calls written for scikit-learn work.

### B.1 Per estimator

### DBSCAN — `sklearn.cluster`; ours core/schema/density.json:186 (ref sklearn/cluster/_dbscan.py:201)
- missing p: `metric_params` `leaf_size` `p` `n_jobs`
- extra p: `max_mbytes_per_batch` (core/schema/density.json:290) `max_iterations` (core/schema/density.json:277) `prediction_data` (core/schema/density.json:195)
- default: `algorithm`: "rbc" -> "auto" (core/schema/density.json:231);
- kw-only: `min_samples` (pos/kw)
- extra m: `predict`
- extra a: `n_iter_` `n_samples_fit_`

### HDBSCAN — `sklearn.cluster`; ours core/schema/hdbscan.json:8 (ref sklearn/cluster/_hdbscan/hdbscan.py:423)
- missing p: `metric_params` `algorithm` `leaf_size` `n_jobs` `store_centers` `copy`
- extra p: `prediction_data` (core/schema/hdbscan.json:127)
- default: `max_cluster_size`: 0 -> None (core/schema/hdbscan.json:35);
- missing a: `centroids_` `medoids_`
- extra a: `core_distances_` `n_clusters_` `n_outliers_` `n_boruvka_rounds_` `n_condensed_clusters_` `_raw_data` `condensed_parents_` `condensed_lambdas_` `exemplars_` `deaths_` `selected_clusters_` `exemplar_label_offsets_` `index_into_children_`

### OPTICS — `sklearn.cluster`; ours core/schema/xcluster.json:473 (ref sklearn/cluster/_optics.py:33)
- default: `max_eps`: null -> np.inf (core/schema/xcluster.json:575);

### AffinityPropagation — `sklearn.cluster`; ours core/schema/xcluster.json:660 (ref sklearn/cluster/_affinity_propagation.py:312)
- extra a: `message_diag_`

### AgglomerativeClustering — `sklearn.cluster`; ours core/schema/hierarchy.json:8 (ref sklearn/cluster/_agglomerative.py:780)
- extra p: `c` (core/schema/hierarchy.json:73) `prediction_data` (core/schema/hierarchy.json:137)
- extra m: `predict`
- extra a: `_fit_X` `n_boruvka_rounds_`

### BisectingKMeans — `sklearn.cluster`; ours core/schema/xcluster.json:194 (ref sklearn/cluster/_bisect_k_means.py:83)
- extra a: `tree_nodes_` `tree_centers_`

### KMeans — `sklearn.cluster`; ours core/schema/kmeans.json:8 (ref sklearn/cluster/_kmeans.py:1191)
- missing p: `algorithm`
- extra p: `init_centroids` (core/schema/kmeans.json:32) `metric` (core/schema/kmeans.json:79) `oversampling_factor` (core/schema/kmeans.json:103)
- default: `n_init`: 1 -> "auto" (core/schema/kmeans.json:202); `random_state`: 0 -> None (core/schema/kmeans.json:140);
- kw-only: `init` (pos/kw) `n_init` (pos/kw) `max_iter` (pos/kw) `tol` (pos/kw) `random_state` (pos/kw)
- extra a: `fit_loop_` `sum_scale_` `weight_scale_`

### MeanShift — `sklearn.cluster`; ours core/schema/xcluster.json:362 (ref sklearn/cluster/_mean_shift.py:300)
- extra a: `bandwidth_`

### MiniBatchKMeans — `sklearn.cluster`; ours core/schema/xcluster.json:8 (ref sklearn/cluster/_kmeans.py:1680)
- extra a: `counts_` `fit_loop_`

### SpectralClustering — `sklearn.cluster`; ours core/schema/spectral.json:8 (ref sklearn/cluster/_spectral.py:380)
- extra p: `prediction_data` (core/schema/spectral.json:54)
- default: `eigen_tol`: 0.00001 -> "auto" (core/schema/spectral.json:150); `affinity`: "nearest_neighbors" -> "rbf" (core/schema/spectral.json:18); `gamma`: null -> 1.0 (core/schema/spectral.json:78); `degree`: null -> 3 (core/schema/spectral.json:95); `coef0`: null -> 1 (core/schema/spectral.json:106);
- extra m: `predict`
- extra a: `embedding_` `_fit_X` `eigenvalues_` `eigenvectors_` `degrees_` `centroids_` `n_components_` `n_iter_assign_`

### SpectralCoclustering, SpectralBiclustering — `sklearn.cluster`; ours core/schema/cluster_ext.json (ref sklearn/cluster/_bicluster.py:139)
- meaning of `svd_method='arpack'`: scikit-learn's `_svd` drops the first `n_discard` of `svds`' ascending vectors, so
  it leaves out the smallest one and keeps the constant one; ours leaves out the leading ones, as `'randomized'` does
  in both libraries. Why: the constant vector tells no cluster from another (Dhillon 2001 and Kluger 2003 leave it
  out), and labels made of its rounding would differ between vendors (cluster/bicluster_run.mojo `_by_lanczos`).

### ColumnTransformer — `sklearn.compose`; ours core/schema/compose.json:51 (ref sklearn/compose/_column_transformer.py:65)
- extra p: `force_int_remainder_cols` (core/schema/compose.json:82)
- default: `transformers`: null -> (required) (core/schema/compose.json:60);
- missing a: `sparse_output_` `output_indices_`

### TransformedTargetRegressor — `sklearn.compose`; ours core/schema/compose.json:137 (ref sklearn/compose/_target.py:28)
- fit: ours takes `sample_weight` (sklearn fit: X y **fit_params)

### OAS — `sklearn.covariance`; ours core/schema/covariance.json:184 (ref sklearn/covariance/_shrunk_covariance.py:688)
- module: `mojolearn.covariance` does not export it; ours: top level only
- extra a: `covariance_eigenvalues_` `precision_pinv_`

### EllipticEnvelope — `sklearn.covariance`; ours core/schema/xdecomp.json:935 (ref sklearn/covariance/_elliptic_envelope.py:15)
- missing m: `error_norm`

### EmpiricalCovariance — `sklearn.covariance`; ours core/schema/covariance.json:8 (ref sklearn/covariance/_empirical_covariance.py:114)
- module: `mojolearn.covariance` does not export it; ours: top level only
- extra a: `covariance_eigenvalues_` `precision_pinv_`

### LedoitWolf — `sklearn.covariance`; ours core/schema/covariance.json:125 (ref sklearn/covariance/_shrunk_covariance.py:467)
- module: `mojolearn.covariance` does not export it; ours: top level only
- extra a: `covariance_eigenvalues_` `precision_pinv_`

### MinCovDet — `sklearn.covariance`; ours core/schema/xdecomp.json:885 (ref sklearn/covariance/_robust_covariance.py:621)
- missing m: `error_norm`

### ShrunkCovariance — `sklearn.covariance`; ours core/schema/covariance.json:65 (ref sklearn/covariance/_shrunk_covariance.py:159)
- module: `mojolearn.covariance` does not export it; ours: top level only
- extra a: `covariance_eigenvalues_` `precision_pinv_`

### CCA — `sklearn.cross_decomposition`; ours core/schema/pls.json:196 (ref sklearn/cross_decomposition/_pls.py:793)
- extra a: `_x_mean` `_x_std` `_y_std`

### PLSCanonical — `sklearn.cross_decomposition`; ours core/schema/pls.json:99 (ref sklearn/cross_decomposition/_pls.py:660)
- extra a: `_x_mean` `_x_std` `_y_std`

### PLSRegression — `sklearn.cross_decomposition`; ours core/schema/pls.json:8 (ref sklearn/cross_decomposition/_pls.py:507)
- extra a: `_x_mean` `_x_std` `_y_std`
- fit: ours takes `Y` (sklearn fit: X y)

### NMF — `sklearn.decomposition`; ours core/schema/xdecomp.json:63 (ref sklearn/decomposition/_nmf.py:1320)
- extra a: `fit_loop_`
- fit: ours takes `W` `H` (sklearn fit: X y **params)

### PCA — `sklearn.decomposition`; ours core/schema/decomposition.json:8 (ref sklearn/decomposition/_pca.py:113)
- missing m: `score` `score_samples`
- extra a: `input_copied_`

### DictionaryLearning — `sklearn.decomposition`; ours core/schema/xdecomp.json:453 (ref sklearn/decomposition/_dict_learning.py:1417)
- no difference found

### FactorAnalysis — `sklearn.decomposition`; ours core/schema/xdecomp.json:381 (ref sklearn/decomposition/_factor_analysis.py:39)
- extra a: `fit_loop_`

### FastICA — `sklearn.decomposition`; ours core/schema/xdecomp.json:294 (ref sklearn/decomposition/_fastica.py:375)
- extra a: `fit_loop_`

### IncrementalPCA — `sklearn.decomposition`; ours core/schema/xdecomp.json:8 (ref sklearn/decomposition/_incremental_pca.py:19)
- no difference found

### KernelPCA — `sklearn.decomposition`; ours core/schema/xneighbors.json:329 (ref sklearn/decomposition/_kernel_pca.py:32)
- missing a: `gamma_`
- extra a: `K_fit_rows_` `K_fit_all_`

### LatentDirichletAllocation — `sklearn.decomposition`; ours core/schema/xdecomp.json:997 (ref sklearn/decomposition/_lda.py:160)
- missing a: `random_state_`

### MiniBatchDictionaryLearning — `sklearn.decomposition`; ours core/schema/xdecomp.json:558 (ref sklearn/decomposition/_dict_learning.py:1760)
- missing m: `partial_fit`

### MiniBatchSparsePCA — `sklearn.decomposition`; ours core/schema/xdecomp.json:810 (ref sklearn/decomposition/_sparse_pca.py:342)
- no difference found

### SparseCoder — `sklearn.decomposition`; ours core/schema/xdecomp.json:666 (ref sklearn/decomposition/_dict_learning.py:1182)
- default: `dictionary`: null -> (required) (core/schema/xdecomp.json:681);
- extra a: `components_`

### SparsePCA — `sklearn.decomposition`; ours core/schema/xdecomp.json:735 (ref sklearn/decomposition/_sparse_pca.py:162)
- no difference found

### TruncatedSVD — `sklearn.decomposition`; ours core/schema/decomposition.json:133 (ref sklearn/decomposition/_truncated_svd.py:28)
- default: `algorithm`: "covariance_eigh" -> "randomized" (core/schema/decomposition.json:153);
- extra a: `input_copied_` `n_components_`

### LinearDiscriminantAnalysis — `sklearn.discriminant_analysis`; ours core/schema/discriminant.json:8 (ref sklearn/discriminant_analysis.py:255)
- extra a: `numeric_mode_` `_max_components` `_coef` `_inter`

### QuadraticDiscriminantAnalysis — `sklearn.discriminant_analysis`; ours core/schema/discriminant.json:395 (ref sklearn/discriminant_analysis.py:841)
- extra a: `numeric_mode_` `_rot` `_logc`

### AdaBoostClassifier — `sklearn.ensemble`; ours core/schema/ensemble_boost.json:190 (ref sklearn/ensemble/_weight_boosting.py:321)
- extra p: `algorithm` (core/schema/ensemble_boost.json:219)
- missing m: `predict_log_proba` `staged_predict` `staged_predict_proba` `staged_decision_function` `staged_score`
- missing a: `estimator_` `feature_importances_`
- extra a: `fit_loop_`

### AdaBoostRegressor — `sklearn.ensemble`; ours core/schema/ensemble_boost.json:273 (ref sklearn/ensemble/_weight_boosting.py:823)
- missing m: `staged_predict` `staged_score`
- missing a: `estimator_` `feature_importances_`
- extra a: `fit_loop_`

### BaggingClassifier — `sklearn.ensemble`; ours core/schema/ensemble_boost.json:8 (ref sklearn/ensemble/_bagging.py:683)
- missing m: `predict_log_proba`
- missing a: `estimator_`
- extra a: `fit_loop_`

### BaggingRegressor — `sklearn.ensemble`; ours core/schema/ensemble_boost.json:101 (ref sklearn/ensemble/_bagging.py:1192)
- missing a: `estimator_`
- extra a: `fit_loop_`

### ExtraTreesClassifier — `sklearn.ensemble`; ours core/schema/extra_trees.json:8 (ref sklearn/ensemble/_forest.py:1961)
- extra p: `inference_engine` (core/schema/extra_trees.json:102)
- missing m: `predict_log_proba` `decision_path`
- extra m: `staged_predict`
- missing a: `estimator_` `estimators_` `feature_importances_` `n_outputs_` `oob_score_` `oob_decision_function_` `estimators_samples_`
- extra a: `n_trees` `model_sha256` `_offsets` `_colid` `_quesval` `_left_child` `_leaves` `_n_node_samples` `fit_loop_` `inference_engine_` `n_classes_per_output_`

### ExtraTreesRegressor — `sklearn.ensemble`; ours core/schema/extra_trees.json:601 (ref sklearn/ensemble/_forest.py:2349)
- extra p: `inference_engine` (core/schema/extra_trees.json:693)
- missing m: `decision_path`
- extra m: `staged_predict`
- missing a: `estimator_` `estimators_` `feature_importances_` `n_outputs_` `oob_score_` `oob_prediction_` `estimators_samples_`
- extra a: `n_trees` `model_sha256` `_offsets` `_colid` `_quesval` `_left_child` `_leaves` `_n_node_samples` `fit_loop_` `inference_engine_`

### GradientBoostingClassifier — `sklearn.ensemble`; ours core/schema/gbdt.json:108 (ref sklearn/ensemble/_gb.py:1145)
- missing p: `loss` `criterion` `min_samples_split` `min_samples_leaf` `min_weight_fraction_leaf` `min_impurity_decrease` `init` `max_features` `verbose` `max_leaf_nodes` `warm_start` `validation_fraction` `n_iter_no_change` `tol` `ccp_alpha`
- extra p: `l2_leaf_reg` (core/schema/gbdt.json:155) `border_count` (core/schema/gbdt.json:156) `leaf_estimation_method` (core/schema/gbdt.json:131) `leaf_estimation_iterations` (core/schema/gbdt.json:152) `bootstrap_type` (core/schema/gbdt.json:128) `bagging_temperature` (core/schema/gbdt.json:130) `od_type` (core/schema/gbdt.json:123) `od_pvalue` (core/schema/gbdt.json:158) `od_wait` (core/schema/gbdt.json:159) `use_best_model` (core/schema/gbdt.json:160) `best_model_min_trees` (core/schema/gbdt.json:151) `score_function` (core/schema/gbdt.json:138) `nan_mode` (core/schema/gbdt.json:140) `random_strength` (core/schema/gbdt.json:143) `use_pointwise_searcher` (core/schema/gbdt.json:142) `boost_from_average` (core/schema/gbdt.json:161) `border_build_max_samples` (core/schema/gbdt.json:144) `class_weights` (core/schema/gbdt.json:145) `grow_policy` (core/schema/gbdt.json:132) `max_leaves` (core/schema/gbdt.json:136) `min_data_in_leaf` (core/schema/gbdt.json:137) `min_split_gain` (core/schema/gbdt.json:134) `min_child_hessian` (core/schema/gbdt.json:139) `feature_fraction` (core/schema/gbdt.json:133) `feature_border_type` (core/schema/gbdt.json:141) `boosting_type` (core/schema/gbdt.json:146) `fold_len_multiplier` (core/schema/gbdt.json:147) `fold_permutation_block` (core/schema/gbdt.json:148) `monotone_constraints` (core/schema/gbdt.json:126) `interaction_constraints` (core/schema/gbdt.json:127) `reg_alpha` (core/schema/gbdt.json:122) `max_delta_step` (core/schema/gbdt.json:124) `scale_pos_weight` (core/schema/gbdt.json:150) `monotone_constraints_method` (core/schema/gbdt.json:149) `monotone_penalty` (core/schema/gbdt.json:125)
- default: `n_estimators`: null -> 100 (core/schema/gbdt.json:153); `max_depth`: 6 -> 3 (core/schema/gbdt.json:135); `learning_rate`: null -> 0.1 (core/schema/gbdt.json:154); `random_state`: 0 -> None (core/schema/gbdt.json:157); `subsample`: null -> 1.0 (core/schema/gbdt.json:129);
- missing m: `predict_log_proba` `staged_predict` `staged_predict_proba` `staged_decision_function` `apply`
- missing a: `n_estimators_` `n_trees_per_iteration_` `oob_improvement_` `oob_scores_` `oob_score_` `train_score_` `init_` `estimators_` `max_features_`
- extra a: `best_iteration_` `stopped_early_` `learning_rate_` `loss_curve_` `test_loss_curve_` `numeric_mode_` `fit_loop_` `model_`
- fit: ours takes `eval_set` (sklearn fit: X y sample_weight monitor)
- fit: sklearn fit takes `monitor` that ours does not

### GradientBoostingRegressor — `sklearn.ensemble`; ours core/schema/gbdt.json:188 (ref sklearn/ensemble/_gb.py:1756)
- missing p: `loss` `criterion` `min_samples_split` `min_samples_leaf` `min_weight_fraction_leaf` `min_impurity_decrease` `init` `max_features` `alpha` `verbose` `max_leaf_nodes` `warm_start` `validation_fraction` `n_iter_no_change` `tol` `ccp_alpha`
- extra p: `l2_leaf_reg` (core/schema/gbdt.json:235) `border_count` (core/schema/gbdt.json:236) `leaf_estimation_method` (core/schema/gbdt.json:212) `leaf_estimation_iterations` (core/schema/gbdt.json:232) `bootstrap_type` (core/schema/gbdt.json:209) `bagging_temperature` (core/schema/gbdt.json:211) `od_type` (core/schema/gbdt.json:204) `od_pvalue` (core/schema/gbdt.json:238) `od_wait` (core/schema/gbdt.json:239) `use_best_model` (core/schema/gbdt.json:240) `best_model_min_trees` (core/schema/gbdt.json:231) `score_function` (core/schema/gbdt.json:219) `nan_mode` (core/schema/gbdt.json:221) `random_strength` (core/schema/gbdt.json:224) `use_pointwise_searcher` (core/schema/gbdt.json:223) `boost_from_average` (core/schema/gbdt.json:241) `border_build_max_samples` (core/schema/gbdt.json:225) `class_weights` (core/schema/gbdt.json:202) `grow_policy` (core/schema/gbdt.json:213) `max_leaves` (core/schema/gbdt.json:217) `min_data_in_leaf` (core/schema/gbdt.json:218) `min_split_gain` (core/schema/gbdt.json:215) `min_child_hessian` (core/schema/gbdt.json:220) `feature_fraction` (core/schema/gbdt.json:214) `feature_border_type` (core/schema/gbdt.json:222) `boosting_type` (core/schema/gbdt.json:226) `fold_len_multiplier` (core/schema/gbdt.json:227) `fold_permutation_block` (core/schema/gbdt.json:228) `monotone_constraints` (core/schema/gbdt.json:207) `interaction_constraints` (core/schema/gbdt.json:208) `reg_alpha` (core/schema/gbdt.json:203) `max_delta_step` (core/schema/gbdt.json:205) `scale_pos_weight` (core/schema/gbdt.json:230) `monotone_constraints_method` (core/schema/gbdt.json:229) `monotone_penalty` (core/schema/gbdt.json:206)
- default: `n_estimators`: null -> 100 (core/schema/gbdt.json:233); `max_depth`: 6 -> 3 (core/schema/gbdt.json:216); `learning_rate`: null -> 0.1 (core/schema/gbdt.json:234); `random_state`: 0 -> None (core/schema/gbdt.json:237); `subsample`: null -> 1.0 (core/schema/gbdt.json:210);
- missing m: `staged_predict` `apply`
- missing a: `n_estimators_` `n_trees_per_iteration_` `oob_improvement_` `oob_scores_` `oob_score_` `train_score_` `init_` `estimators_` `max_features_`
- extra a: `best_iteration_` `stopped_early_` `learning_rate_` `loss_curve_` `test_loss_curve_` `numeric_mode_` `fit_loop_` `model_`
- fit: ours takes `eval_set` (sklearn fit: X y sample_weight monitor)
- fit: sklearn fit takes `monitor` that ours does not

### IsolationForest — `sklearn.ensemble`; ours core/schema/isolation_forest.json:8 (ref sklearn/ensemble/_iforest.py:54)
- extra p: `max_depth` (core/schema/isolation_forest.json:105) `output_type` (core/schema/isolation_forest.json:267)
- default: `verbose`: false -> 0 (core/schema/isolation_forest.json:250);
- missing a: `estimator_` `estimators_` `estimators_features_` `estimators_samples_`
- extra a: `_offsets` `_feature` `_threshold` `_left` `_right` `fit_loop_`
- fit: sklearn fit takes `sample_weight` that ours does not

### RandomForestClassifier — `sklearn.ensemble`; ours core/schema/forest.json:8 (ref sklearn/ensemble/_forest.py:1174)
- extra p: `max_leaves` (core/schema/forest.json:418) `n_bins` (core/schema/forest.json:467) `n_streams` (core/schema/forest.json:585) `max_batch_size` (core/schema/forest.json:605) `inference_engine` (core/schema/forest.json:86)
- missing m: `predict_log_proba` `decision_path`
- extra m: `staged_predict`
- missing a: `estimator_` `estimators_` `n_outputs_` `estimators_samples_`
- extra a: `n_trees` `model_sha256` `_offsets` `_colid` `_quesval` `_left_child` `_leaves` `_n_node_samples` `fit_loop_` `inference_engine_` `n_classes_per_output_`
- fit: ours takes `feature_importances` (sklearn fit: X y sample_weight)

### RandomForestRegressor — `sklearn.ensemble`; ours core/schema/forest.json:757 (ref sklearn/ensemble/_forest.py:1576)
- extra p: `max_leaves` (core/schema/forest.json:1144) `n_bins` (core/schema/forest.json:1193) `n_streams` (core/schema/forest.json:1311) `max_batch_size` (core/schema/forest.json:1331) `inference_engine` (core/schema/forest.json:833)
- missing m: `decision_path`
- extra m: `staged_predict`
- missing a: `estimator_` `estimators_` `n_outputs_` `estimators_samples_`
- extra a: `n_trees` `model_sha256` `_offsets` `_colid` `_quesval` `_left_child` `_leaves` `_n_node_samples` `fit_loop_` `inference_engine_`
- fit: ours takes `feature_importances` (sklearn fit: X y sample_weight)

### RandomTreesEmbedding — `sklearn.ensemble`; ours core/schema/trees_extra.json:8 (ref sklearn/ensemble/_forest.py:2713)
- default: `sparse_output`: false -> True (core/schema/trees_extra.json:88);
- missing m: `decision_path`
- missing a: `estimator_` `estimators_` `feature_importances_` `n_outputs_` `one_hot_encoder_` `estimators_samples_`
- extra a: `n_trees_` `n_output_features_` `_offsets` `_colid` `_quesval` `_left_child` `_leaves` `_n_node_samples` `_node_col` `_tree_base` `forest_`
- fit: sklearn fit takes `sample_weight` that ours does not

### StackingClassifier — `sklearn.ensemble`; ours core/schema/ensemble_vote.json:142 (ref sklearn/ensemble/_stacking.py:422)
- default: `estimators`: null -> (required) (core/schema/ensemble_vote.json:177);
- missing m: `decision_function`
- extra a: `_vote_form`
- fit: ours takes `sample_weight` (sklearn fit: X y **fit_params)

### StackingRegressor — `sklearn.ensemble`; ours core/schema/ensemble_vote.json:222 (ref sklearn/ensemble/_stacking.py:841)
- default: `estimators`: null -> (required) (core/schema/ensemble_vote.json:250);
- extra a: `_vote_form`
- fit: ours takes `sample_weight` (sklearn fit: X y **fit_params)

### VotingClassifier — `sklearn.ensemble`; ours core/schema/ensemble_vote.json:9 (ref sklearn/ensemble/_voting.py:194)
- default: `estimators`: null -> (required) (core/schema/ensemble_vote.json:37);
- missing a: `le_`
- extra a: `n_classes_` `_vote_form`
- fit: ours takes `sample_weight` (sklearn fit: X y **fit_params)

### VotingRegressor — `sklearn.ensemble`; ours core/schema/ensemble_vote.json:83 (ref sklearn/ensemble/_voting.py:546)
- default: `estimators`: null -> (required) (core/schema/ensemble_vote.json:106);
- extra a: `_vote_form`
- fit: ours takes `sample_weight` (sklearn fit: X y **fit_params)

### RFE — `sklearn.feature_selection`; ours core/schema/ensemble_select.json:8 (ref sklearn/feature_selection/_rfe.py:74)
- default: `estimator`: null -> (required) (core/schema/ensemble_select.json:19);
- missing m: `predict_log_proba` `inverse_transform`
- missing a: `classes_`
- extra a: `numeric_mode_`
- fit: ours takes `sample_weight` `feature_importances` (sklearn fit: X y **fit_params)

### SelectKBest — `sklearn.feature_selection`; ours core/schema/select.json:45 (ref sklearn/feature_selection/_univariate_selection.py:698)
- missing m: `inverse_transform`
- extra a: `numeric_mode_` `_support_mask`

### VarianceThreshold — `sklearn.feature_selection`; ours core/schema/select.json:8 (ref sklearn/feature_selection/_variance_threshold.py:15)
- missing m: `inverse_transform`
- extra a: `numeric_mode_`

### GaussianProcessClassifier — `sklearn.gaussian_process`; ours core/schema/gp.json:165 (ref sklearn/gaussian_process/_gpc.py:516)
- default: `optimizer` is "fmin_l_bfgs_b" (lane w737);
- missing a: `base_estimator_`
- extra a: `X_train_` `n_iter_` `nb_` `y_train_` `L_` `pi_` `W_sr_` `estimators_` `input_copied_`

### GaussianProcessRegressor — `sklearn.gaussian_process`; ours core/schema/gp.json:8 (ref sklearn/gaussian_process/_gpr.py:32)
- default: `alpha`: 2.0 ** -20 -> 1e-10 (core/schema/gp.json:98); `optimizer`: null -> "fmin_l_bfgs_b" (core/schema/gp.json:41);
- extra a: `info_` `nb_` `_y_train_mean` `_y_train_std` `alpha_used_` `optimizer_runs_` `clamped_` `n_clamped_` `input_copied_`

### Sum — `sklearn.gaussian_process.kernels`; ours core/schema/gp_kernels.json:164 (ref sklearn/gaussian_process/kernels.py:799)
- module: `mojolearn.gaussian_process.kernels` does not export it; ours: top level only
- default: `k1`: null -> (required) (core/schema/gp_kernels.json:176); `k2`: null -> (required) (core/schema/gp_kernels.json:181);
- extra a: `n_dims` `theta` `bounds`

### Product — `sklearn.gaussian_process.kernels`; ours core/schema/gp_kernels.json:195 (ref sklearn/gaussian_process/kernels.py:896)
- module: `mojolearn.gaussian_process.kernels` does not export it; ours: top level only
- default: `k1`: null -> (required) (core/schema/gp_kernels.json:207); `k2`: null -> (required) (core/schema/gp_kernels.json:212);
- extra a: `n_dims` `theta` `bounds`

### ConstantKernel — `sklearn.gaussian_process.kernels`; ours core/schema/gp_kernels.json:8 (ref sklearn/gaussian_process/kernels.py:1187)
- module: `mojolearn.gaussian_process.kernels` does not export it; ours: top level and `gaussian_process`
- extra a: `n_dims` `theta` `bounds`

### WhiteKernel — `sklearn.gaussian_process.kernels`; ours core/schema/gp_kernels.json:33 (ref sklearn/gaussian_process/kernels.py:1325)
- module: `mojolearn.gaussian_process.kernels` does not export it; ours: top level and `gaussian_process`
- extra a: `n_dims` `theta` `bounds`

### RBF — `sklearn.gaussian_process.kernels`; ours core/schema/gp_kernels.json:58 (ref sklearn/gaussian_process/kernels.py:1448)
- module: `mojolearn.gaussian_process.kernels` does not export it; ours: top level and `gaussian_process`
- extra a: `n_dims` `theta` `bounds`

### Matern — `sklearn.gaussian_process.kernels`; ours core/schema/gp_kernels.json:84 (ref sklearn/gaussian_process/kernels.py:1601)
- module: `mojolearn.gaussian_process.kernels` does not export it; ours: top level and `gaussian_process`
- extra a: `n_dims` `theta` `bounds`

### KNNImputer — `sklearn.impute`; ours core/schema/xneighbors.json:744 (ref sklearn/impute/_knn.py:24)
- default: `missing_values`: null -> np.nan (core/schema/xneighbors.json:754);
- missing a: `indicator_`
- extra a: `_fit_X` `_valid_mask` `_missing_features`

### SimpleImputer — `sklearn.impute`; ours core/schema/prep.json:406 (ref sklearn/impute/_base.py:171)
- missing m: `inverse_transform`
- missing a: `indicator_`
- extra a: `numeric_mode_` `fill_values_` `kept_features_` `indicator_features_`

### IterativeImputer — `sklearn.impute`; ours core/schema/ensemble_select.json:116 (ref sklearn/impute/_iterative.py:60)
- missing a: `indicator_` `random_state_`
- extra a: `_steps` `_fit_words` `numeric_mode_`

### IsotonicRegression — `sklearn.isotonic`; ours core/schema/xlinear.json:501 (ref sklearn/isotonic.py:181)
- missing a: `f_`
- extra a: `n_features_in_`

### PolynomialCountSketch — `sklearn.kernel_approximation`; ours core/schema/xneighbors.json:478 (ref sklearn/kernel_approximation.py:40)
- no difference found

### RBFSampler — `sklearn.kernel_approximation`; ours core/schema/kernel_approx.json:102 (ref sklearn/kernel_approximation.py:253)
- default: `random_state`: 0 -> None (core/schema/kernel_approx.json:131);
- kw-only: `gamma` (pos/kw) `n_components` (pos/kw) `random_state` (pos/kw)
- extra a: `sigma_` `scale_`

### SkewedChi2Sampler — `sklearn.kernel_approximation`; ours core/schema/xneighbors.json:551 (ref sklearn/kernel_approximation.py:425)
- no difference found

### AdditiveChi2Sampler — `sklearn.kernel_approximation`; ours core/schema/xneighbors.json:507 (ref sklearn/kernel_approximation.py:585)
- no difference found

### Nystroem — `sklearn.kernel_approximation`; ours core/schema/kernel_approx.json:8 (ref sklearn/kernel_approximation.py:859)
- missing p: `kernel_params`
- default: `degree`: 3 -> None (core/schema/kernel_approx.json:28); `coef0`: 1.0 -> None (core/schema/kernel_approx.json:52); `random_state`: 0 -> None (core/schema/kernel_approx.json:58);
- kw-only: `gamma` (pos/kw) `degree` (pos/kw) `coef0` (pos/kw) `n_components` (pos/kw) `random_state` (pos/kw)
- extra a: `eigenvalues_` `eigenvectors_` `sweeps_`

### KernelRidge — `sklearn.kernel_ridge`; ours core/schema/kernel_ridge.json:8 (ref sklearn/kernel_ridge.py:21)
- missing p: `kernel_params`
- kw-only: `kernel` (pos/kw) `gamma` (pos/kw) `degree` (pos/kw) `coef0` (pos/kw)
- extra a: `info_` `n_targets_`

### CalibratedClassifierCV — `sklearn.calibration`; ours core/schema/ensemble_vote.json:336 (ref sklearn/calibration.py:74)
- default: `ensemble`: true -> "auto" (core/schema/ensemble_vote.json:359);
- extra a: `calibrators_`
- fit: sklearn fit takes `sample_weight` that ours does not

### ARDRegression — `sklearn.linear_model`; ours core/schema/xlinear.json:171 (ref sklearn/linear_model/_bayes.py:467)
- missing a: `scores_`

### BayesianRidge — `sklearn.linear_model`; ours core/schema/xlinear.json:130 (ref sklearn/linear_model/_bayes.py:26)
- missing a: `scores_`
- extra a: `posterior_factor_`

### ElasticNet — `sklearn.linear_model`; ours core/schema/cd.json:8 (ref sklearn/linear_model/_coordinate_descent.py:884)
- extra p: `solver` (core/schema/cd.json:45)
- default: `tol`: 0.001 -> 1e-4 (core/schema/cd.json:92);
- missing a: `sparse_coef_` `dual_gap_`
- extra a: `input_copied_` `fortran_copied_`
- fit: sklearn fit takes `check_input` that ours does not

### ElasticNetCV — `sklearn.linear_model`; ours core/schema/xlinear.json:412 (ref sklearn/linear_model/_coordinate_descent.py:2284)
- extra p: `n_alphas` (core/schema/xlinear.json:425)
- missing a: `dual_gap_`

### GammaRegressor — `sklearn.linear_model`; ours core/schema/xlinear.json:37 (ref sklearn/linear_model/_glm/glm.py:629)
- no difference found

### HuberRegressor — `sklearn.linear_model`; ours core/schema/xlinear.json:100 (ref sklearn/linear_model/_huber.py:129)
- no difference found

### Lars — `sklearn.linear_model`; ours core/schema/xlinear.json:209 (ref sklearn/linear_model/_least_angle.py:923)
- missing a: `alphas_` `coef_path_`
- extra a: `alpha_`
- fit: sklearn fit takes `Xy` that ours does not

### Lasso — `sklearn.linear_model`; ours core/schema/cd.json:112 (ref sklearn/linear_model/_coordinate_descent.py:1329)
- extra p: `solver` (core/schema/cd.json:142)
- default: `tol`: 0.001 -> 1e-4 (core/schema/cd.json:189);
- missing a: `dual_gap_` `sparse_coef_`
- extra a: `input_copied_` `fortran_copied_`
- fit: sklearn fit takes `check_input` that ours does not

### LassoCV — `sklearn.linear_model`; ours core/schema/xlinear.json:371 (ref sklearn/linear_model/_coordinate_descent.py:2030)
- extra p: `n_alphas` (core/schema/xlinear.json:383)
- missing a: `dual_gap_`

### LassoLars — `sklearn.linear_model`; ours core/schema/xlinear.json:242 (ref sklearn/linear_model/_least_angle.py:1213)
- missing a: `alphas_` `coef_path_`
- extra a: `alpha_`
- fit: sklearn fit takes `Xy` that ours does not

### LinearRegression — `sklearn.linear_model`; ours core/schema/linear.json:8 (ref sklearn/linear_model/_base.py:519)
- missing p: `copy_X` `tol` `n_jobs` `positive`
- missing a: `rank_` `singular_`
- extra a: `input_copied_`

### LogisticRegression — `sklearn.linear_model`; ours core/schema/logistic.json:8 (ref sklearn/linear_model/_logistic.py:974)
- missing p: `dual` `intercept_scaling` `random_state` `verbose` `warm_start` `n_jobs`
- extra p: `linesearch_max_iter` (core/schema/logistic.json:82)
- default: `penalty`: "l2" -> "deprecated" (core/schema/logistic.json:24); `max_iter`: 1000 -> 100 (core/schema/logistic.json:77); `l1_ratio`: null -> 0.0 (core/schema/logistic.json:44); `solver`: "qn" -> "lbfgs" (core/schema/logistic.json:31);
- extra a: `objective_` `retcode_` `input_copied_`

### LogisticRegressionCV — `sklearn.linear_model`; ours core/schema/xlinear.json:455 (ref sklearn/linear_model/_logistic.py:1638)
- missing p: `use_legacy_attributes`
- default: `penalty`: "l2" -> "deprecated" (core/schema/xlinear.json:464); `scoring`: null -> "warn" (core/schema/xlinear.json:467); `l1_ratios`: null -> "warn" (core/schema/xlinear.json:466);
- missing m: `predict_log_proba`
- missing a: `l1_ratios_` `coefs_paths_` `l1_ratio_`

### PassiveAggressiveClassifier — `sklearn.linear_model`; ours core/schema/sgd.json:151 (ref sklearn/linear_model/_passive_aggressive.py:22)
- extra p: `batch_size` (core/schema/sgd.json:173)
- missing m: `partial_fit`
- extra a: `fit_loop_`
- fit: sklearn fit takes `coef_init` `intercept_init` that ours does not

### PassiveAggressiveRegressor — `sklearn.linear_model`; ours core/schema/sgd.json:196 (ref sklearn/linear_model/_passive_aggressive.py:348)
- extra p: `batch_size` (core/schema/sgd.json:218)
- missing m: `partial_fit`
- extra a: `fit_loop_`
- fit: sklearn fit takes `coef_init` `intercept_init` that ours does not

### Perceptron — `sklearn.linear_model`; ours core/schema/sgd.json:105 (ref sklearn/linear_model/_perceptron.py:10)
- extra p: `batch_size` (core/schema/sgd.json:128)
- missing m: `partial_fit`
- extra a: `fit_loop_`
- fit: sklearn fit takes `coef_init` `intercept_init` that ours does not

### PoissonRegressor — `sklearn.linear_model`; ours core/schema/xlinear.json:8 (ref sklearn/linear_model/_glm/glm.py:490)
- no difference found

### QuantileRegressor — `sklearn.linear_model`; ours core/schema/xlinear.json:278 (ref sklearn/linear_model/_quantile.py:20)
- extra p: `max_iter` (core/schema/xlinear.json:288) `tol` (core/schema/xlinear.json:289)

### Ridge — `sklearn.linear_model`; ours core/schema/linear.json:132 (ref sklearn/linear_model/_ridge.py:1022)
- missing p: `copy_X` `max_iter` `tol` `positive` `random_state`
- extra p: `normalize` (core/schema/linear.json:198)
- missing a: `n_iter_`
- extra a: `input_copied_`

### RidgeCV — `sklearn.linear_model`; ours core/schema/xlinear.json:340 (ref sklearn/linear_model/_ridge.py:2658)
- no difference found

### RidgeClassifier — `sklearn.linear_model`; ours core/schema/xlinear.json:307 (ref sklearn/linear_model/_ridge.py:1389)
- missing a: `n_iter_` `solver_`

### SGDClassifier — `sklearn.linear_model`; ours core/schema/sgd.json:8 (ref sklearn/linear_model/_stochastic_gradient.py:958)
- missing p: `validation_fraction`
- extra p: `batch_size` (core/schema/sgd.json:36)
- missing m: `predict_log_proba` `partial_fit`
- extra a: `fit_loop_`
- fit: sklearn fit takes `coef_init` `intercept_init` that ours does not

### SGDOneClassSVM — `sklearn.linear_model`; ours core/schema/sgd.json:238 (ref sklearn/linear_model/_stochastic_gradient.py:2125)
- extra p: `batch_size` (core/schema/sgd.json:259)
- missing m: `fit_predict` `partial_fit`
- extra a: `fit_loop_`
- fit: sklearn fit takes `coef_init` `offset_init` that ours does not

### SGDRegressor — `sklearn.linear_model`; ours core/schema/sgd.json:59 (ref sklearn/linear_model/_stochastic_gradient.py:1802)
- missing p: `validation_fraction`
- extra p: `batch_size` (core/schema/sgd.json:86)
- missing m: `partial_fit`
- extra a: `fit_loop_`
- fit: sklearn fit takes `coef_init` `intercept_init` that ours does not

### TweedieRegressor — `sklearn.linear_model`; ours core/schema/xlinear.json:67 (ref sklearn/linear_model/_glm/glm.py:761)
- no difference found

### MDS — `sklearn.manifold`; ours core/schema/xdecomp.json:1270 (ref sklearn/manifold/_mds.py:431)
- missing p: `dissimilarity`
- default: `init`: "random" -> "warn" (core/schema/xdecomp.json:1314);

### TSNE — `sklearn.manifold`; ours core/schema/tsne.json:8 (ref sklearn/manifold/_t_sne.py:557)
- missing p: `n_iter_without_progress` `min_grad_norm` `metric` `metric_params` `method` `angle`
- extra p: `post_exaggeration_learning_rate_factor` (core/schema/tsne.json:53)
- default: `random_state`: 0 -> None (core/schema/tsne.json:35);
- kw-only: `perplexity` (pos/kw) `early_exaggeration` (pos/kw) `learning_rate` (pos/kw) `max_iter` (pos/kw) `init` (pos/kw) `random_state` (pos/kw)
- missing m: `get_feature_names_out`
- extra a: `fit_loop_`

### ClassicalMDS — `sklearn.manifold`; ours core/schema/xdecomp.json:1354 (ref sklearn/manifold/_classical_mds.py:21)
- no difference found

### Isomap — `sklearn.manifold`; ours core/schema/xdecomp.json:1097 (ref sklearn/manifold/_isomap.py:29)
- missing a: `kernel_pca_` `nbrs_`
- extra a: `fit_X_` `K_fit_rows_` `K_fit_all_` `eigenvalues_` `Kc_` `eigenvectors_scaled_` `n_connected_components_`

### LocallyLinearEmbedding — `sklearn.manifold`; ours core/schema/xdecomp.json:1192 (ref sklearn/manifold/_locally_linear.py:608)
- missing a: `nbrs_`
- extra a: `fit_X_`

### SpectralEmbedding — `sklearn.manifold`; ours core/schema/spectral.json:253 (ref sklearn/manifold/_spectral_embedding.py:480)
- extra p: `verbose` (core/schema/spectral.json:372)
- default: `eigen_tol`: null -> "auto" (core/schema/spectral.json:307);
- extra a: `gamma_`

### BayesianGaussianMixture — `sklearn.mixture`; ours core/schema/xcluster.json:793 (ref sklearn/mixture/_bayesian_mixture.py:74)
- missing a: `precisions_` `lower_bounds_`
- extra a: `log_constants_` `labels_`

### GaussianMixture — `sklearn.mixture`; ours core/schema/mixture.json:8 (ref sklearn/mixture/_gaussian_mixture.py:556)
- missing p: `verbose` `verbose_interval`
- kw-only: `covariance_type` (pos/kw) `tol` (pos/kw) `reg_covar` (pos/kw) `max_iter` (pos/kw) `init_params` (pos/kw) `random_state` (pos/kw) `n_init` (pos/kw) `warm_start` (pos/kw) `means_init` (pos/kw) `weights_init` (pos/kw) `precisions_init` (pos/kw)
- missing a: `precisions_` `lower_bounds_`
- extra a: `log_det_chol_` `log_constants_`

### GridSearchCV — `sklearn.model_selection`; ours core/schema/ensemble_search.json:8 (ref sklearn/model_selection/_search.py:1346)
- default: `estimator`: null -> (required) (core/schema/ensemble_search.json:19); `param_grid`: null -> (required) (core/schema/ensemble_search.json:41); `error_score`: null -> np.nan (core/schema/ensemble_search.json:122);
- missing m: `predict_log_proba` `score_samples` `inverse_transform`
- missing a: `refit_time_` `n_features_in_`
- fit: ours takes `groups` (sklearn fit: X y **params)

### GroupKFold — `sklearn.model_selection`; ours core/schema/split.json:84 (ref sklearn/model_selection/_split.py:533)
- no difference found

### GroupShuffleSplit — `sklearn.model_selection`; ours core/schema/split.json:433 (ref sklearn/model_selection/_split.py:2087)
- default: `n_splits`: 10 -> 5 (core/schema/split.json:444);

### HalvingGridSearchCV — `sklearn.model_selection`; ours core/schema/ensemble_search.json:453 (ref sklearn/model_selection/_search_successive_halving.py:391)
- default: `estimator`: null -> (required) (core/schema/ensemble_search.json:465); `param_grid`: null -> (required) (core/schema/ensemble_search.json:486); `error_score`: null -> np.nan (core/schema/ensemble_search.json:582);
- missing m: `predict_log_proba` `score_samples` `inverse_transform`
- missing a: `refit_time_` `n_features_in_`
- fit: ours takes `groups` (sklearn fit: X y **params)

### HalvingRandomSearchCV — `sklearn.model_selection`; ours core/schema/ensemble_search.json:695 (ref sklearn/model_selection/_search_successive_halving.py:750)
- default: `estimator`: null -> (required) (core/schema/ensemble_search.json:707); `param_distributions`: null -> (required) (core/schema/ensemble_search.json:728); `error_score`: null -> np.nan (core/schema/ensemble_search.json:832);
- missing m: `predict_log_proba` `score_samples` `inverse_transform`
- missing a: `refit_time_` `n_features_in_`
- fit: ours takes `groups` (sklearn fit: X y **params)

### KFold — `sklearn.model_selection`; ours core/schema/split.json:8 (ref sklearn/model_selection/_split.py:437)
- no difference found

### LeaveOneGroupOut — `sklearn.model_selection`; ours core/schema/split.json:271 (ref sklearn/model_selection/_split.py:1330)
- (scikit-learn defines no __init__ in its class chain: parameterless)

### LeaveOneOut — `sklearn.model_selection`; ours core/schema/split.json:192 (ref sklearn/model_selection/_split.py:171)
- (scikit-learn defines no __init__ in its class chain: parameterless)

### LeavePGroupsOut — `sklearn.model_selection`; ours core/schema/split.json:301 (ref sklearn/model_selection/_split.py:1447)
- default: `n_groups`: null -> (required) (core/schema/split.json:312);

### LeavePOut — `sklearn.model_selection`; ours core/schema/split.json:223 (ref sklearn/model_selection/_split.py:250)
- default: `p`: null -> (required) (core/schema/split.json:234);

### ParameterGrid — `sklearn.model_selection`; ours core/schema/split.json:571 (ref sklearn/model_selection/_search.py:70)
- default: `param_grid`: null -> (required) (core/schema/split.json:580);

### ParameterSampler — `sklearn.model_selection`; ours core/schema/split.json:602 (ref sklearn/model_selection/_search.py:223)
- default: `param_distributions`: null -> (required) (core/schema/split.json:612); `n_iter`: null -> (required) (core/schema/split.json:613);

### PredefinedSplit — `sklearn.model_selection`; ours core/schema/split.json:333 (ref sklearn/model_selection/_split.py:2520)
- default: `test_fold`: null -> (required) (core/schema/split.json:344);

### RandomizedSearchCV — `sklearn.model_selection`; ours core/schema/ensemble_search.json:238 (ref sklearn/model_selection/_search.py:1726)
- default: `estimator`: null -> (required) (core/schema/ensemble_search.json:249); `param_distributions`: null -> (required) (core/schema/ensemble_search.json:270); `error_score`: null -> np.nan (core/schema/ensemble_search.json:367);
- missing m: `predict_log_proba` `score_samples` `inverse_transform`
- missing a: `refit_time_` `n_features_in_`
- fit: ours takes `groups` (sklearn fit: X y **params)

### RepeatedKFold — `sklearn.model_selection`; ours core/schema/split.json:505 (ref sklearn/model_selection/_split.py:1683)
- no difference found

### RepeatedStratifiedKFold — `sklearn.model_selection`; ours core/schema/split.json:538 (ref sklearn/model_selection/_split.py:1749)
- no difference found

### ShuffleSplit — `sklearn.model_selection`; ours core/schema/split.json:399 (ref sklearn/model_selection/_split.py:1982)
- no difference found

### StratifiedGroupKFold — `sklearn.model_selection`; ours core/schema/split.json:121 (ref sklearn/model_selection/_split.py:892)
- kw-only: `shuffle` (kw/pos) `random_state` (kw/pos)

### StratifiedKFold — `sklearn.model_selection`; ours core/schema/split.json:46 (ref sklearn/model_selection/_split.py:687)
- no difference found

### StratifiedShuffleSplit — `sklearn.model_selection`; ours core/schema/split.json:468 (ref sklearn/model_selection/_split.py:2233)
- no difference found

### TimeSeriesSplit — `sklearn.model_selection`; ours core/schema/split.json:158 (ref sklearn/model_selection/_split.py:1116)
- no difference found

### OneVsRestClassifier — `sklearn.multiclass`; ours core/schema/ensemble_vote.json:291 (ref sklearn/multiclass.py:202)
- default: `estimator`: null -> (required) (core/schema/ensemble_vote.json:314);
- missing m: `decision_function` `partial_fit`
- missing a: `n_classes_` `label_binarizer_` `multilabel_`

### MultiOutputClassifier — `sklearn.multioutput`; ours core/schema/ensemble_vote.json:442 (ref sklearn/multioutput.py:442)
- default: `estimator`: null -> (required) (core/schema/ensemble_vote.json:463);
- missing m: `partial_fit`
- extra a: `n_classes_per_output_`
- fit: ours takes `y` (sklearn fit: X Y sample_weight **fit_params)
- fit: sklearn fit takes `Y` that ours does not

### MultiOutputRegressor — `sklearn.multioutput`; ours core/schema/ensemble_vote.json:398 (ref sklearn/multioutput.py:339)
- default: `estimator`: null -> (required) (core/schema/ensemble_vote.json:418);
- missing m: `partial_fit`

### BernoulliNB — `sklearn.naive_bayes`; ours core/schema/naive_bayes.json:141 (ref sklearn/naive_bayes.py:1094)
- extra a: `_w` `_bias` `numeric_mode_`

### CategoricalNB — `sklearn.naive_bayes`; ours core/schema/naive_bayes.json:297 (ref sklearn/naive_bayes.py:1264)
- extra a: `numeric_mode_`

### ComplementNB — `sklearn.naive_bayes`; ours core/schema/naive_bayes.json:222 (ref sklearn/naive_bayes.py:939)
- missing a: `feature_all_`
- extra a: `numeric_mode_`

### GaussianNB — `sklearn.naive_bayes`; ours core/schema/naive_bayes.json:8 (ref sklearn/naive_bayes.py:163)
- extra a: `_const` `numeric_mode_`

### MultinomialNB — `sklearn.naive_bayes`; ours core/schema/naive_bayes.json:72 (ref sklearn/naive_bayes.py:811)
- extra a: `numeric_mode_`

### KNeighborsClassifier — `sklearn.neighbors`; ours core/schema/neighbors.json:210 (ref sklearn/neighbors/_classification.py:44)
- missing p: `metric_params`
- extra p: `query_tile` (core/schema/neighbors.json:323)
- default: `metric`: "euclidean" -> "minkowski" (core/schema/neighbors.json:241); `algorithm`: "brute" -> "auto" (core/schema/neighbors.json:222);
- missing m: `kneighbors_graph`
- extra m: `radius_neighbors` `radius_neighbors_graph`
- missing a: `effective_metric_` `effective_metric_params_`
- extra a: `_fit_X` `_y` `used_query_tile_` `n_candidate_distances_` `n_classes_per_output_`

### KNeighborsRegressor — `sklearn.neighbors`; ours core/schema/neighbors.json:411 (ref sklearn/neighbors/_regression.py:21)
- missing p: `metric_params`
- extra p: `query_tile` (core/schema/neighbors.json:523)
- default: `metric`: "euclidean" -> "minkowski" (core/schema/neighbors.json:441); `algorithm`: "brute" -> "auto" (core/schema/neighbors.json:422);
- missing m: `kneighbors_graph`
- extra m: `radius_neighbors` `radius_neighbors_graph`
- missing a: `effective_metric_` `effective_metric_params_`
- extra a: `_fit_X` `_y` `used_query_tile_` `n_candidate_distances_` `outputs_2d_`

### KernelDensity — `sklearn.neighbors`; ours core/schema/density.json:8 (ref sklearn/neighbors/_kde.py:42)
- missing a: `tree_` `bandwidth_`
- extra a: `n_samples_fit_` `_fit_X` `_sample_weight`

### LocalOutlierFactor — `sklearn.neighbors`; ours core/schema/xneighbors.json:85 (ref sklearn/neighbors/_lof.py:19)
- missing m: `kneighbors` `kneighbors_graph`
- missing a: `effective_metric_` `effective_metric_params_`
- extra a: `_fit_X` `_distances_fit_X_` `_lrd`

### NearestCentroid — `sklearn.neighbors`; ours core/schema/xneighbors.json:8 (ref sklearn/neighbors/_nearest_centroid.py:26)
- no difference found

### NearestNeighbors — `sklearn.neighbors`; ours core/schema/neighbors.json:8 (ref sklearn/neighbors/_unsupervised.py:10)
- missing p: `metric_params`
- extra p: `query_tile` (core/schema/neighbors.json:101)
- default: `metric`: "euclidean" -> "minkowski" (core/schema/neighbors.json:37); `algorithm`: "brute" -> "auto" (core/schema/neighbors.json:19);
- kw-only: `n_neighbors` (pos/kw)
- missing m: `kneighbors_graph`
- missing a: `effective_metric_` `effective_metric_params_`
- extra a: `_fit_X` `used_query_tile_` `n_candidate_distances_`

### RadiusNeighborsClassifier — `sklearn.neighbors`; ours core/schema/neighbors.json:751 (ref sklearn/neighbors/_classification.py:459)
- extra a: `_fit_X` `_y` `n_classes_per_output_`

### RadiusNeighborsRegressor — `sklearn.neighbors`; ours core/schema/neighbors.json:961 (ref sklearn/neighbors/_regression.py:275)
- extra a: `_fit_X` `_y` `outputs_2d_`

### MLPClassifier — `sklearn.neural_network`; ours core/schema/mlp.json:446 (ref sklearn/neural_network/_multilayer_perceptron.py:879)
- missing m: `predict_log_proba`
- missing a: `validation_scores_` `best_validation_score_`
- extra a: `fit_loop_`
- fit: sklearn fit takes `sample_weight` that ours does not

### MLPRegressor — `sklearn.neural_network`; ours core/schema/mlp.json:8 (ref sklearn/neural_network/_multilayer_perceptron.py:1386)
- missing p: `loss`
- missing a: `validation_scores_` `best_validation_score_`
- extra a: `fit_loop_`
- fit: sklearn fit takes `sample_weight` that ours does not

### FeatureUnion — `sklearn.pipeline`; ours core/schema/compose.json:9 (ref sklearn/pipeline.py:1610)
- default: `transformer_list`: null -> (required) (core/schema/compose.json:18);

### Pipeline — `sklearn.pipeline`; ours core/schema/pipeline.json:9 (ref sklearn/pipeline.py:93)
- default: `steps`: null -> (required) (core/schema/pipeline.json:19);

### Binarizer — `sklearn.preprocessing`; ours core/schema/prep.json:127 (ref sklearn/preprocessing/_data.py:2295)
- extra a: `numeric_mode_`

### KBinsDiscretizer — `sklearn.preprocessing`; ours core/schema/prep.json:482 (ref sklearn/preprocessing/_discretization.py:24)
- extra a: `numeric_mode_`

### LabelBinarizer — `sklearn.preprocessing`; ours core/schema/prep.json:1320 (ref sklearn/preprocessing/_label.py:184)
- missing a: `sparse_input_`
- extra a: `numeric_mode_`

### LabelEncoder — `sklearn.preprocessing`; ours core/schema/prep.json:1290 (ref sklearn/preprocessing/_label.py:40)
- extra a: `numeric_mode_`
- (scikit-learn defines no __init__ in its class chain: parameterless)

### MaxAbsScaler — `sklearn.preprocessing`; ours core/schema/prep.json:82 (ref sklearn/preprocessing/_data.py:1190)
- missing p: `clip`
- missing m: `partial_fit` `inverse_transform`
- extra a: `numeric_mode_`

### MinMaxScaler — `sklearn.preprocessing`; ours core/schema/scaler.json:242 (ref sklearn/preprocessing/_data.py:305)
- extra a: `clip_` `feature_range_` `numeric_mode_`

### MultiLabelBinarizer — `sklearn.preprocessing`; ours core/schema/prep.json:1373 (ref sklearn/preprocessing/_label.py:802)
- extra a: `numeric_mode_`
- fit: ours takes `X` (sklearn fit: y)

### Normalizer — `sklearn.preprocessing`; ours core/schema/prep.json:168 (ref sklearn/preprocessing/_data.py:2092)
- extra a: `numeric_mode_`

### OneHotEncoder — `sklearn.preprocessing`; ours core/schema/prep.json:778 (ref sklearn/preprocessing/_encoders.py:474)
- default: `dtype`: null -> np.float64 (core/schema/prep.json:845);
- missing a: `infrequent_categories_`
- extra a: `numeric_mode_` `infrequent_groups_` `infrequent_flags_`

### OrdinalEncoder — `sklearn.preprocessing`; ours core/schema/prep.json:674 (ref sklearn/preprocessing/_encoders.py:1263)
- default: `dtype`: null -> np.float64 (core/schema/prep.json:756);
- missing a: `infrequent_categories_`
- extra a: `numeric_mode_` `infrequent_groups_` `infrequent_flags_`

### PolynomialFeatures — `sklearn.preprocessing`; ours core/schema/prep.json:210 (ref sklearn/preprocessing/_polynomial.py:92)
- extra a: `numeric_mode_`

### PowerTransformer — `sklearn.preprocessing`; ours core/schema/prep.json:350 (ref sklearn/preprocessing/_data.py:3264)
- extra a: `numeric_mode_` `scaler_mean_` `scaler_scale_` `anchor_` `anchor_kind_`

### QuantileTransformer — `sklearn.preprocessing`; ours core/schema/prep.json:274 (ref sklearn/preprocessing/_data.py:2670)
- extra a: `numeric_mode_` `quantiles_by_column_`

### RobustScaler — `sklearn.preprocessing`; ours core/schema/prep.json:8 (ref sklearn/preprocessing/_data.py:1552)
- missing m: `inverse_transform`
- extra a: `numeric_mode_`

### SplineTransformer — `sklearn.preprocessing`; ours core/schema/prep.json:579 (ref sklearn/preprocessing/_polynomial.py:586)
- extra a: `numeric_mode_`

### StandardScaler — `sklearn.preprocessing`; ours core/schema/scaler.json:8 (ref sklearn/preprocessing/_data.py:742)
- extra a: `numeric_mode_`

### TargetEncoder — `sklearn.preprocessing`; ours core/schema/prep.json:876 (ref sklearn/preprocessing/_target_encoder.py:34)
- default: `shuffle`: true -> "deprecated" (core/schema/prep.json:932); `random_state`: null -> "deprecated" (core/schema/prep.json:938);
- extra a: `numeric_mode_`

### GaussianRandomProjection — `sklearn.random_projection`; ours core/schema/xdecomp.json:178 (ref sklearn/random_projection.py:471)
- no difference found

### SparseRandomProjection — `sklearn.random_projection`; ours core/schema/xdecomp.json:232 (ref sklearn/random_projection.py:616)
- no difference found

### LabelPropagation — `sklearn.semi_supervised`; ours core/schema/xneighbors.json:597 (ref sklearn/semi_supervised/_label_propagation.py:346)
- extra a: `fit_loop_`

### LabelSpreading — `sklearn.semi_supervised`; ours core/schema/xneighbors.json:664 (ref sklearn/semi_supervised/_label_propagation.py:500)
- extra a: `fit_loop_`

### SVC — `sklearn.svm`; ours core/schema/kernel_svm.json:8 (ref sklearn/svm/_classes.py:623)
- missing p: `shrinking`
- extra p: `nochange_steps` (core/schema/kernel_svm.json:120) `output_type` (core/schema/kernel_svm.json:135)
- default: `gamma`: "auto" -> "scale" (core/schema/kernel_svm.json:38); `cache_size`: 1024.0 -> 200 (core/schema/kernel_svm.json:101); `probability`: false -> "deprecated" (core/schema/kernel_svm.json:142);
- missing a: `class_weight_` `fit_status_` `shape_fit_`
- extra a: `_gamma`

### SVR — `sklearn.svm`; ours core/schema/kernel_svm.json:213 (ref sklearn/svm/_classes.py:1190)
- missing p: `shrinking`
- extra p: `nochange_steps` (core/schema/kernel_svm.json:328) `output_type` (core/schema/kernel_svm.json:343)
- default: `gamma`: "auto" -> "scale" (core/schema/kernel_svm.json:243); `cache_size`: 1024.0 -> 200 (core/schema/kernel_svm.json:309);
- missing a: `fit_status_` `shape_fit_`
- extra a: `_gamma`

### LinearSVC — `sklearn.svm`; ours core/schema/linear_svm.json:8 (ref sklearn/svm/_classes.py:44)
- missing p: `dual` `intercept_scaling` `random_state`
- extra p: `penalized_intercept` (core/schema/linear_svm.json:46) `linesearch_max_iter` (core/schema/linear_svm.json:66) `lbfgs_memory` (core/schema/linear_svm.json:73)
- extra a: `objective_` `retcode_` `input_copied_`

### LinearSVR — `sklearn.svm`; ours core/schema/linear_svm.json:127 (ref sklearn/svm/_classes.py:367)
- missing p: `intercept_scaling` `dual`
- extra p: `penalty` (core/schema/linear_svm.json:145) `penalized_intercept` (core/schema/linear_svm.json:166) `linesearch_max_iter` (core/schema/linear_svm.json:186) `lbfgs_memory` (core/schema/linear_svm.json:193)
- extra a: `objective_` `retcode_` `input_copied_`

### OneClassSVM — `sklearn.svm`; ours core/schema/xneighbors.json:198 (ref sklearn/svm/_classes.py:1573)
- missing a: `coef_` `n_support_` `shape_fit_`
- extra a: `_gamma`

### DecisionTreeClassifier — `sklearn.tree`; ours core/schema/tree.json:8 (ref sklearn/tree/_classes.py:699)
- extra p: `n_bins` (core/schema/tree.json:344) `inference_engine` (core/schema/tree.json:100)
- missing m: `predict_log_proba` `decision_path`
- extra m: `staged_predict`
- missing a: `max_features_` `n_outputs_` `tree_`
- extra a: `_offsets` `_colid` `_quesval` `_left_child` `_leaves` `_n_node_samples` `n_classes_per_output_` `fit_loop_` `inference_engine_` `oob_score_` `oob_decision_function_`
- fit: sklearn fit takes `check_input` that ours does not

### DecisionTreeRegressor — `sklearn.tree`; ours core/schema/tree.json:536 (ref sklearn/tree/_classes.py:1097)
- extra p: `n_bins` (core/schema/tree.json:850) `inference_engine` (core/schema/tree.json:626)
- missing m: `decision_path`
- extra m: `staged_predict`
- missing a: `max_features_` `n_outputs_` `tree_`
- extra a: `_offsets` `_colid` `_quesval` `_left_child` `_leaves` `_n_node_samples` `fit_loop_` `inference_engine_` `oob_score_` `oob_prediction_`
- fit: sklearn fit takes `check_input` that ours does not

## C. What we have that scikit-learn does not

### C.1 The namespace a scikit-learn user sees

- Every estimator is importable from the top level (`mojolearn.KMeans`); 135 of the 443 entries (107 without the `.from_*`/`.load` constructor entries) are **only** at top level,
  among them names a scikit-learn user expects inside a module: `OAS`, `EmpiricalCovariance`, `LedoitWolf`,
  `ShrunkCovariance` (expected in `covariance`), `Sum`, `Product` (expected in `gaussian_process.kernels`). The function
  `cross_val_score` is at top level (and in `parallel_model_selection`) but not in `model_selection`; `f_classif`,
  `chi2`, `f_regression`, `r_regression`, `mutual_info_classif`, `mutual_info_regression` (expected in
  `feature_selection`), `randomized_svd` and `sparse_encode` (expected in `decomposition`; `randomized_svd` also in
  `utils.extmath`), `johnson_lindenstrauss_min_dim` (expected in `random_projection`) are top level only.
- Wrong module by scikit-learn's map: `make_scorer`, `get_scorer`, `get_scorer_names` in `model_selection` (scikit-learn:
  `metrics`); `trustworthiness` in `metrics` (scikit-learn: `manifold`); `resample` in `mojolearn.resample` is a
  different function from `sklearn.utils.resample`; `RBF`, `Matern`, `ConstantKernel`, `WhiteKernel` in
  `gaussian_process` (scikit-learn: `gaussian_process.kernels`, which we do not have).
- Extra submodules that also export scikit-learn names: `density` (DBSCAN, KernelDensity), `hdbscan`, `randomforest`,
  `extratrees`, `umap`, `kernel_methods` (KernelRidge, Nystroem, RBFSampler). They add a second path to the same class
  (no second implementation).
- A private-looking name is public: `_IterableCV` is exported at top level (`core/schema/split.json`, role splitter).
- Top-level functions that duplicate a module function (same body, two names; AGENTS.md "No duplicates" asks each to
  carry its reason or be merged): `compute_propensity_score`, `trim_propensity`, `overlap_diagnostics`, `uplift_curve`,
  `qini_curve`, `perfect_uplift_curve`, `perfect_qini_curve`, `uplift_auc_score`, `qini_auc_score` (top level and
  `causal`); `matmul`, `numeric_mode` (top level and `linalg`); `cross_val_score` (top level and
  `parallel_model_selection`); `bootstrap`, `permutation_test`, `monte_carlo_integrate` (`resample` and
  `parallel_classical`); `expm`, `expm_multiply` (`linalg` and `pharmacometrics`); `to_bf16`, `from_bf16`, `matmul_bf16`
  (`linalg` and `linalg_fast`). Estimator-level overlaps with scikit-learn-named classes: `RadiusNeighbors`
  (`neighbors`) does what `NearestNeighbors.radius_neighbors` does; `GradientBoosting` (`ensemble`) is the general form of
  `GradientBoostingClassifier`/`Regressor`.

### C.2 Forms, family by family (judgment from the methods and docs in the API file)

- **scikit-learn form (constructor settings, `fit(X, y)`, `predict`/`transform`)**: `UMAP` (umap-learn), `QNRegressor`
  (cuML), `DARTClassifier`/`DARTRegressor`, `CNNClassifier`, `LSTM*`/`GRU*`/`RNN*` Classifier/Regressor (fit also takes
  `lengths`, `h_0`, `c_0`, `validation_data`: settings and state in `fit`), `SVGP`, `Harmony`, `SelfOrganizingMap`,
  `FlowSOM`, `AlternatingLeastSquares` (implicit), `PhenoGraph`, `Louvain`, `Leiden`, `PageRank`, `PAGA`, `DiffusionMap`,
  `Log1pTransformer`, `ArcsinhTransformer`, `TotalCountNormalizer`, `ClippedStandardScaler`, `RegressOut`,
  `HighlyVariableGenes`, `Scrublet`, `ComBat` (Scanpy operations given an estimator form), `CSP`/`SPoC`/`Xdawn` (MNE /
  pyRiemann, which are scikit-learn-form already), `Pelt` (ruptures), `WaveletPacket`, the IVF/CAGRA indexes (cuVS:
  `fit` then `search`), `IsolationForest`-like `RandomSurvivalForest` (scikit-survival, scikit-learn form).
- **Another library's form, kept on purpose**: forecasters `ARIMA`, `AutoARIMA`, `ETS`, `Theta` family, `Croston*`,
  `GARCH`, `VAR`, `STL`, `ExponentialSmoothing`, `ProphetForecaster`, `UnobservedComponents` (statsmodels /
  statsforecast: `fit(y, exog)`, `forecast(steps)`); `MixedLM`, `GEE`, `MixedGLM` (statsmodels: data in the constructor,
  options in `fit`); `KaplanMeierFitter`, `CoxPHFitter`, `CoxTimeVaryingFitter`, AFT fitters, `AalenJohansenFitter`,
  `FineGrayFitter`, `CauseSpecificCoxFitter` (lifelines: `fit(durations, event_observed)`, `predict_*` curves);
  `SLearner`/`TLearner`/`XLearner`/`DRLearner`/`IPWEstimator` (EconML: `fit(Y, T, X=...)`, `effect`, `ate`);
  `SplitConformal*`, `CrossConformalRegressor`, `ConformalizedQuantileRegressor` (MAPIE 1.x: `fit`, `conformalize`,
  `predict_interval`); `GaussianHMM`, `CategoricalHMM` (hmmlearn: `fit(X, lengths)`, `decode`); `MCMC`, `NUTS`, `HMC`,
  `RandomWalkMetropolis` and the model specifications (NumPyro); kriging (PyKrige); `NonlinearMixedEffects` (NONMEM /
  NM-TRAN); `KalmanFilter` family and `ParticleFilter`/state-space specs (filterpy / particles); copulas (statsmodels);
  `TreeExplainer`/`KernelExplainer`/`PermutationExplainer` (SHAP); `RealSHT` family (torch-harmonics); `Sobol`, `Halton`
  (`scipy.stats.qmc`).
- **PyTorch form**: layers (`Conv1d/2d/3d`, `ConvTranspose2d/3d`, pools, `BatchNorm1d/2d`, `Dropout2d`, `LayerNorm`,
  `Embedding`, `Upsample`, `GCNConv`, `SAGEConv`, `MoEBlock`, `AFNO2D`, `BasicBlock`), optimizers (`SGD`, `Adam`, `AdamW`,
  `RMSprop`, `Adagrad`, `Adamax`, `NAdam`, `Lion`, `LAMB`, `Adafactor`, `GradScaler`, `ParamGroup`), schedules (`StepLR`,
  `ExponentialLR`, `OneCycleLR`, `ConstantLR`, `Warmup*LR`), `Sequential`, `UNet`, sessions and programs (`Session`,
  `Program`, `ImportedProgram`, `GraphIR`, `DistributedProgram`, `PartitionedProgram`), Mamba/Transformer blocks,
  language models and Hugging Face loaders (`CausalLM`, `Tokenizer.from_pretrained`, `HFConfig`, safetensors files), BPE
  tokenizers (tiktoken / Hugging Face tokenizers). Several layers (`Conv2d`, `MaxPool2d`, `BatchNorm2d`, ...) ALSO have
  `fit`/`transform` (a scikit-learn wrapper on a PyTorch module) — neither reference has that pair on a layer.
- **Not an estimator in either convention**: `Coordinator`, `Worker`, `BatchFeed`, `LearningRateTable` (cross-vendor
  training), `ParallelForestPredictor`, `ParallelQueries`, `ReferenceShardedNeighbors`, `DistributedIVFIndex`,
  `RandomStream`, `PermutationMethod`, `MonteCarloMethod` (SciPy's `scipy.stats` method objects), `Cholesky` (`linalg`,
  with `fit`), the `.from_*`/`.load` class constructors (listed as estimator entries).
- Function modules with no scikit-learn counterpart follow NumPy/SciPy names and signatures (`fft`, `linalg`, `signal`,
  `optimize`, `image` = `scipy.ndimage`), statsmodels/SciPy tests (top-level `ttest_*`, `mannwhitneyu`, `kpss_test`,
  `multipletests`), lifelines/scikit-survival (`survival`, `logrank_test`, `concordance_index*`), Scanpy/Squidpy
  (`rank_genes_groups`, `spatial_*`, `nhood_enrichment`), PyWavelets (`dwt`, `wavedec`), RDKit (`chem`), MONAI
  (`medimg`), pymap3d/astropy (`astro`), QuantLib-style finance (`mcrisk`, `portfolio`).

### C.3 Our estimators with no scikit-learn class of that name

263 entries (family, name, submodules it is exported from besides top level, role, has `fit`, first methods, doc).

| family | name | modules | role | fit | methods (first 7) | doc |
|---|---|---|---|---|---|---|
| BAYES | `MCMC` | bayes | transformer | yes | fit get_samples get_extra_fields summary | Run a sampler: warmup, then the kept draws of every chain (NumPyro's MCMC). |
| BAYES | `MultivariateNormalModel` | bayes | spec | no |  | A multivariate normal target: x ~ MultivariateNormal(loc, covariance_matrix) (a specification: pass it as a sa |
| BAYES | `LinearRegressionModel` | bayes | spec | no |  | Bayesian linear regression with a normal likelihood (a specification). |
| BAYES | `LogisticRegressionModel` | bayes | spec | no |  | Bayesian logistic regression (a specification). |
| BAYES | `HierarchicalNormalModel` | bayes | spec | no |  | The hierarchical normal model of the eight-schools example, in its non-centred form (a specification). |
| BAYES | `UserModel` | bayes | spec | no |  | A target density you write yourself, as a captured mojolearn.ops program (a specification). |
| BAYES | `RandomWalkMetropolis` | bayes | spec | no |  | Random-walk Metropolis (a specification: pass it as MCMC's sampler). |
| BAYES | `HMC` | bayes | spec | no |  | Hamiltonian Monte Carlo with a fixed number of leapfrog steps per iteration (a specification). |
| BAYES | `NUTS` | bayes | spec | no |  | The No-U-Turn sampler with multinomial sampling of the trajectory (a specification). |
| BAYES | `UserObjective` | optimize | spec | no |  | An objective you write yourself, as a captured mojolearn.ops program, for optimize.minimize (a specification). |
| BIOMED | `CoxTimeVaryingFitter` | top level only | regressor | yes | fit predict_partial_hazard predict_log_partial_hazard | Cox proportional hazards regression with time-varying covariates on (start, stop] intervals (lifelines' CoxTim |
| BIOMED | `ComBat` | top level only | transformer | yes | fit fit_transform transform | ComBat harmonization of multisite feature matrices: removes site (batch) location and scale effects while keep |
| CAUSAL | `LogisticRegressionPropensityModel` | causal | regressor | yes | fit predict fit_predict | Propensity model: the probability of treatment given covariates, from a logistic regression whose predicted pr |
| CAUSAL | `IPWEstimator` | causal | regressor | yes | fit estimate_ate conf_int | Inverse probability weighting estimate of an average treatment effect (ATE or ATT), with its influence-functio |
| CAUSAL | `DRLearner` | causal | regressor | yes | fit effect ate ate_interval att_interval | Doubly robust (AIPW) learner with cross-fitting for a binary treatment; its final CATE model is the least-squa |
| CAUSAL | `NearestNeighborMatch` | causal | spec | no | match estimate_att att_interval | Nearest-neighbour matching of treated rows to control rows on one score, with a caliper in standard deviations |
| CAUSAL | `SLearner` | causal | regressor | yes | fit effect ate predict | S-learner: one outcome model with the treatment as a feature; the effect is f(x, 1) - f(x, 0) (econml's SLearn |
| CAUSAL | `TLearner` | causal | regressor | yes | fit effect ate predict | T-learner: one outcome model per arm; the effect is mu1(x) - mu0(x) (econml's TLearner). |
| CAUSAL | `XLearner` | causal | regressor | yes | fit effect ate predict | X-learner of Kunzel, Sekhon, Bickel and Yu (2019): T-learner outcome models, imputed effects fitted per arm, b |
| CHOLESKY | `Cholesky` | linalg | transformer | yes | fit solve profile_jitter | Cholesky factorization ``A + jitter * I = L @ L.T`` of a symmetric positive-definite matrix, then solves. |
| CNN | `CNNClassifier` | top level only | classifier | yes | fit predict predict_proba | A small convolutional image classifier with the scikit-learn interface. |
| CONFORMAL | `SplitConformalRegressor` | conformal | regressor | yes | fit conformalize predict_interval predict | Prediction intervals from a regressor and a held-out conformalization set (MAPIE's class). |
| CONFORMAL | `SplitConformalClassifier` | conformal | classifier | yes | fit conformalize predict_set predict | Prediction sets from a classifier and a held-out conformalization set (MAPIE's class). |
| CONFORMAL | `CrossConformalRegressor` | conformal | regressor | no | fit_conformalize predict_interval predict | Cross-conformal prediction intervals (CV+, jackknife+, minmax, base) over a regressor (MAPIE's class). |
| CONFORMAL | `ConformalizedQuantileRegressor` | conformal | regressor | yes | fit conformalize predict_interval predict | Conformalized quantile regression (CQR) over quantile regressors (MAPIE's class). |
| COPULA | `GaussianCopula` | mcrisk | spec | no | rvs logpdf pdf fit_corr_param | The Gaussian copula, after statsmodels.distributions.copula.api.GaussianCopula. |
| COPULA | `StudentTCopula` | mcrisk | spec | no | rvs logpdf pdf fit_corr_param | The Student t copula, after statsmodels.distributions.copula.api.StudentTCopula. |
| COPULA | `ClaytonCopula` | mcrisk | spec | no | rvs logpdf pdf cdf fit_corr_param | The Clayton copula, C(u) = (sum u_i^-theta - k_dim + 1)^(-1/theta), after statsmodels' ClaytonCopula for theta |
| COPULA | `GumbelCopula` | mcrisk | spec | no | rvs logpdf pdf cdf fit_corr_param | The Gumbel copula, C(u) = exp(-(sum (-log u_i)^theta)^(1/theta)), after statsmodels' GumbelCopula (theta >= 1) |
| COPULA | `FrankCopula` | mcrisk | spec | no | rvs logpdf pdf cdf fit_corr_param | The Frank copula, after statsmodels' FrankCopula (any nonzero theta; positive for sampling). |
| CROSS_VENDOR | `BatchFeed` | cross_vendor | spec | yes | fit call | Own int32 batches arranged as (steps, shards, batch, length + 1); calling the feed returns an owned batch for  |
| CROSS_VENDOR | `LearningRateTable` | cross_vendor | spec | no | call | Own positive float32 learning rates indexed by absolute training step. |
| CROSS_VENDOR | `Coordinator` | cross_vendor | spec | no | run drain_events | Accepts `workers` connections, then drives `steps` lockstep steps; run() returns one row per step: the step nu |
| CROSS_VENDOR | `ParallelByteLanguageModelTrainer` | parallel_training | spec | no | train_step train_step_from state_dict export_raw set_lr export_gradients shard_gradient | Byte LM training over several GPUs, or in less GPU memory than one model: every schedule runs the same identic |
| CROSS_VENDOR | `ParallelByteLanguageModelTrainer.from_checkpoint` | top level only | spec | no |  | Restore from a checkpoint file written by checkpoint() onto devices with schedule; any schedule replays any ch |
| CROSS_VENDOR | `Worker` | cross_vendor | spec | no | run drain_events | One device's part of every step: connects to a Coordinator, computes its shards' gradients on its trainer and  |
| DART | `DARTRegressor` | top level only | regressor | yes | fit predict score | Gradient boosting with DART dropout, squared-error loss. |
| DART | `DARTClassifier` | top level only | classifier | yes | fit predict predict_proba decision_function score | Gradient boosting with DART dropout, classification. |
| EXPLAIN | `TreeExplainer` | top level only | transformer | no | shap_values shap_interaction_values close | Exact SHAP values for mojolearn tree models. |
| EXPLAIN | `KernelExplainer` | top level only | transformer | no | shap_values | Model-agnostic Kernel SHAP values. |
| EXPLAIN | `PermutationExplainer` | top level only | transformer | no | shap_values | Model-agnostic Permutation SHAP values. |
| EXPLAIN | `ImportedTreeModel` | top level only | regressor | no | predict | A tree ensemble imported from an XGBoost JSON, CatBoost JSON or LightGBM text model. |
| EXTRA_TREES | `ExtraTreesClassifier.from_arrays` | top level only | classifier | no |  | Make a fitted ExtraTreesClassifier from its model arrays in the flat forest layout (the arrays its _offsets, _ |
| EXTRA_TREES | `ExtraTreesRegressor.from_arrays` | top level only | regressor | no |  | Make a fitted ExtraTreesRegressor from its model arrays in the flat forest layout (the arrays its _offsets, _c |
| FFT | `RealSHT` | fft | spec | no | __call__ | Forward scalar spherical harmonic transform of real fields, as torch-harmonics' RealSHT. |
| FFT | `InverseRealSHT` | fft | spec | no | __call__ | Inverse scalar spherical harmonic transform to real fields, as torch-harmonics' InverseRealSHT. |
| FFT | `RealVectorSHT` | fft | spec | no | __call__ | Forward vector spherical harmonic transform of real tangent fields, as torch-harmonics' RealVectorSHT. |
| FFT | `InverseRealVectorSHT` | fft | spec | no | __call__ | Inverse vector spherical harmonic transform to real tangent fields, as torch-harmonics' InverseRealVectorSHT. |
| FORECAST | `ARIMA` | top level only | forecaster | yes | fit forecast predict | Batched ARIMA and seasonal ARIMA fitted by maximum likelihood. |
| FORECAST_SEQ | `AutoTheta` | top level only | forecaster | yes | fit predict forecast | Automatic theta model selection. |
| FORECAST_SEQ | `Theta` | top level only | forecaster | yes | fit predict forecast | The standard theta model (STM). |
| FORECAST_SEQ | `OptimizedTheta` | top level only | forecaster | yes | fit predict forecast | The optimized theta model (OTM). |
| FORECAST_SEQ | `DynamicTheta` | top level only | forecaster | yes | fit predict forecast | The dynamic standard theta model (DSTM). |
| FORECAST_SEQ | `DynamicOptimizedTheta` | top level only | forecaster | yes | fit predict forecast | The dynamic optimized theta model (DOTM). |
| FORECAST_SEQ | `ETS` | top level only | forecaster | yes | fit predict forecast | Exponential smoothing (ETS) with a fixed model. |
| FORECAST_SEQ | `DampedETS` | top level only | forecaster | yes | fit predict forecast | Holt's damped additive trend model, ETS(A,Ad,N). |
| FORECAST_X | `CrostonClassic` | top level only | forecaster | yes | fit predict forecast | Croston's method for intermittent demand. |
| FORECAST_X | `CrostonOptimized` | top level only | forecaster | yes | fit predict forecast | Croston's method with optimized smoothing parameters. |
| FORECAST_X | `CrostonSBA` | top level only | forecaster | yes | fit predict forecast | Syntetos-Boylan approximation (SBA) of Croston's method. |
| FORECAST_X | `GARCH` | top level only | forecaster | yes | fit forecast simulate | GARCH(p, o, q) conditional volatility model with normal or Student's t errors. |
| FORECAST_X | `VAR` | top level only | forecaster | yes | fit forecast | Vector autoregression estimated by OLS. |
| FORECAST_X | `STL` | top level only | forecaster | yes | fit | Season-Trend decomposition using Loess. |
| FORECAST_X | `ExponentialSmoothing` | top level only | forecaster | yes | fit predict forecast score get_level get_trend get_season | Holt-Winters exponential smoothing for a batch of seasonal series. |
| FORECAST_X | `AutoARIMA` | top level only | forecaster | yes | search fit predict forecast | Automatic ARIMA order selection for a batch of series. |
| FORECAST_X | `ProphetForecaster` | top level only | forecaster | yes | fit predict add_seasonality | Prophet-style additive or multiplicative forecaster with linear growth. |
| FOREST | `RandomForestClassifier.from_arrays` | top level only | classifier | no |  | Make a fitted RandomForestClassifier from its model arrays in the flat forest layout (the arrays its _offsets, |
| FOREST | `RandomForestRegressor.from_arrays` | top level only | regressor | no |  | Make a fitted RandomForestRegressor from its model arrays in the flat forest layout (the arrays its _offsets,  |
| GBDT | `GradientBoosting` | ensemble | regressor | yes | fit predict predict_proba predict_classes get_tree_leaf_counts get_leaf_values | Gradient-boosted decision trees with CatBoost's GPU defaults. |
| GBDT | `OrderedRMSE` | ensemble | regressor | yes | fit predict predict_proba predict_classes get_tree_leaf_counts get_leaf_values | Ordered-boosting RMSE regressor with an explicit row permutation. |
| GBDT | `ExperimentalTwoLevelFeatureFreq` | ensemble | regressor | yes | fit predict predict_proba predict_classes get_tree_leaf_counts get_leaf_values | One-tree, depth-two RMSE model over a combination of categorical source columns. |
| GBDT | `GradientBoosting.from_text` | top level only | regressor | no |  | Make a fitted GradientBoosting from a saved model's text and fields (its model_, n_features_in_, approx_dim_,  |
| GEOSTAT | `VariogramModel` | geostat | regressor | yes | fit variogram covariance | A variogram model, its least-squares fit to an empirical variogram and its evaluation. |
| GEOSTAT | `SimpleKriging` | geostat | regressor | yes | fit execute | Simple kriging in two dimensions: kriging with a known mean, with PyKrige's OrdinaryKriging interface. |
| GEOSTAT | `OrdinaryKriging` | geostat | regressor | yes | fit execute | Ordinary kriging in two dimensions, as PyKrige's OrdinaryKriging. |
| GEOSTAT | `UniversalKriging` | geostat | regressor | yes | fit execute | Universal kriging in two dimensions, as PyKrige's UniversalKriging: ordinary kriging with drift terms. |
| GEOSTAT | `OrdinaryKriging3D` | geostat | regressor | yes | fit execute | Ordinary kriging in three dimensions, as PyKrige's OrdinaryKriging3D. |
| GP | `TanimotoKernel` | gaussian_process | spec | no |  | Tanimoto (Jaccard) kernel for molecular fingerprints, scaled by variance. |
| GP | `MinMaxKernel` | gaussian_process | spec | no |  | MinMax kernel for count fingerprints, scaled by variance. |
| GRAPH | `PageRank` | top level only | transformer | yes | fit | PageRank scores of a directed graph by power iteration. |
| GRAPH | `Louvain` | top level only | clusterer | yes | fit fit_predict | Louvain community detection on an undirected weighted graph. |
| GRAPH | `Leiden` | top level only | clusterer | yes | fit fit_predict | Leiden community detection on an undirected weighted graph. |
| GRAPH | `PAGA` | top level only | transformer | yes | fit | Partition-based graph abstraction of a neighbor graph and its groups. |
| GRAPH | `PhenoGraph` | top level only | clusterer | yes | fit fit_predict | PhenoGraph clustering of single-cell or cytometry data. |
| LM_BYTE | `ByteLanguageModelConfig` | language_model | spec | no | to_dict parameter_registry | Dimensions of the decoder language model: batch, sequence, layers, vocabulary. |
| LM_BYTE | `LanguageModelConfig` | language_model | spec | no | to_dict parameter_registry | Dimensions of the decoder language model (the same class as ByteLanguageModelConfig). |
| LM_BYTE | `SmallByteLanguageModelTrainer` | language_model | transformer | no | loss_bits parameters_sha256 train_step train_steps evaluate logits next_bytes | FP32 decoder language model trainer (AdamW, mean cross-entropy). |
| LM_BYTE | `LanguageModelTrainer` | language_model | transformer | no | loss_bits parameters_sha256 train_step train_steps evaluate logits next_bytes | FP32 decoder language model trainer (the same class as SmallByteLanguageModelTrainer). |
| LM_BYTE | `SmallByteLanguageModelTrainer.from_checkpoint` | top level only | transformer | no |  | Restore a trainer from a JSON checkpoint written by export_checkpoint. |
| LM_BYTE | `SmallByteLanguageModelTrainer.from_checkpoint_binary` | top level only | transformer | no |  | Restore a trainer from export_checkpoint_binary's file (verified whole before anything is allocated). |
| LM_BYTE | `SmallByteLanguageModelTrainer.from_checkpoint_bytes` | top level only | transformer | no |  | Restore a trainer from the bytes of a JSON checkpoint. |
| LM_BYTE | `SmallByteLanguageModelTrainer.for_inference` | top level only | transformer | no |  | Make a SmallByteLanguageModelTrainer that runs a trained model and holds no optimizer state: logits, next_byte |
| LM_BYTE | `SmallByteLanguageModelTrainer.for_inference_from_checkpoint` | top level only | transformer | no |  | Load the parameters of a JSON checkpoint written by export_checkpoint, with the trainer's own integrity checks |
| LM_CAUSAL | `CausalLM` | models,models.causal_lm | spec | no | forward step allocate_state reset_state generate stream generate_text | A causal language model (transformer, Mamba-1 or Mamba-2 layers) built from a ModelPlan and its weights, or lo |
| LM_CAUSAL | `CausalLM.load` | top level only | spec | no |  | Load a CausalLM from a checkpoint directory (config.json plus model.safetensors, or model.safetensors.index.js |
| LM_CAUSAL | `ParallelCausalLM` | models,models.parallel_causal_lm | spec | no | forward step allocate_state reset_state generate stream generate_text | Explicit layer ownership: a CausalLM whose layers are each owned by a device (one index per layer; repeated in |
| LM_CAUSAL | `ParallelCausalLM.load` | top level only | spec | no |  | Load a checkpoint directory with one device index per layer. |
| LM_CAUSAL | `CausalLMState` | models,models.causal_lm | spec | no | load_layers layer_state set_layer_state | The decode state of a CausalLM: one block state per layer, the batch size, the capacity and the positions cons |
| LM_CAUSAL | `GenerationStream` | models,models.causal_lm | spec | no | read info state_dict | A bounded, resumable continuation of a CausalLM: read(max_tokens), info(), state_dict(). Made by CausalLM.stre |
| LM_CAUSAL | `Checkpoint` | models,models.safetensors | spec | no | names info contains read close | A safetensors checkpoint: a single file, or a directory with model.safetensors.index.json and its shards. Shar |
| LM_CAUSAL | `Checkpoint.open` | top level only | spec | no |  | Open a checkpoint: a .safetensors file, or a directory holding model.safetensors, or model.safetensors.index.j |
| LM_CAUSAL | `SafetensorsFile` | models,models.safetensors | spec | no | names info contains read close | One .safetensors file: names(), info(name), read(name); its header is read and checked when it is opened. |
| LM_CAUSAL | `Tokenizer` | models,models.tokenizer | spec | no | encode encode_bytes decode decode_bytes pretokenize encode_batch decode_batch | A tokenizer read from a Hugging Face tokenizer.json: its normalizer, added tokens, pre-tokenizer, model (BPE,  |
| LM_CAUSAL | `Tokenizer.from_pretrained` | top level only | spec | no |  | Load a tokenizer from a directory holding tokenizer.json (and optionally tokenizer_config.json), or from token |
| LM_CAUSAL | `HFConfig` | models,models.config | spec | no | get getitem contains keys to_dict | A Hugging Face config.json as a read-only mapping: model_type, get, keys, to_dict, the path it came from. |
| LM_CAUSAL | `HFConfig.from_json` | top level only | spec | no |  | Read an HFConfig from config.json, or from the directory holding it. |
| LM_CAUSAL | `ModelPlan` | models,models.config | spec | no | layer_weights checkpoint_names | What CausalLM assembles from: the model kind, sizes, block options and the checkpoint tensor names of every la |
| LM_CAUSAL | `TensorInfo` | models.safetensors | spec | no |  | One safetensors header entry: name, dtype, shape, begin / end (offsets into the data section), file, nbytes an |
| LM_TOKENIZER | `BpeTokenizer` | tokenizer | spec | no | encode_bytes encode encode_batch decode_bytes decode decode_bytes_batch decode_batch | Byte-level BPE tokenizer over your vocabulary (a token-to-id map and a merge list, as in an encoder.json and v |
| LM_TOKENIZER | `GPT2Tokenizer` | tokenizer | spec | no | encode_bytes encode encode_batch decode_bytes decode decode_bytes_batch decode_batch | The deprecated former name of BpeTokenizer (the same class); reading it warns DeprecationWarning. |
| LM_TOKENIZER | `BpeTokenizer.from_ranks_file` | top level only | spec | no |  | Load a rank file: one rank<TAB>hex_of_token_bytes line per rank, ascending from 0, with all 256 single bytes p |
| LM_TOKENIZER | `BpeTokenizer.from_files` | top level only | spec | no |  | Load the two files of a byte-level BPE vocabulary: encoder.json (token spelling to id) and vocab.bpe (the merg |
| LM_TOKENIZER | `BpeTokenizer.from_token_bytes` | top level only | spec | no |  | Build a tokenizer from a list of token byte strings; a token's rank (and id) is its index. |
| LM_TOKENIZER | `BpeVocabularyTrainer` | tokenizer | spec | no | train | Train a byte-level BPE vocabulary deterministically: the same corpus and settings give the same vocabulary byt |
| LM_TOKENIZER | `TrainedBpeVocabulary` | tokenizer | spec | no | render_ranks render_tokenizer_json write_ranks write_tokenizer_json tokenizer | A vocabulary trained by BpeVocabularyTrainer.train. |
| LM_TOKENIZER | `TokenizedCorpus` | lm_corpus | spec | no | tokenizer batches | A prepared corpus: cached token ids and the vocabulary they use. |
| LM_TOKENIZER | `TokenBatches` | lm_corpus | spec | no | ids prefetch describe data_schedule | Training batches from a tokenized corpus: step k, row b reads the length + 1 ids starting at lo + (k * batch * |
| LOGISTIC | `QNRegressor` | linear_model | regressor | yes | fit predict score | Linear regression on the squared or absolute loss, solved by a quasi-Newton method. |
| MANIFOLD | `UMAP` | manifold,umap | transformer | yes | fit fit_transform transform get_feature_names_out | Uniform Manifold Approximation and Projection (UMAP) embedding. |
| MIXEDMODELS | `GEE` | mixedmodels | regressor | yes | fit conf_int cov_params predict | Generalized estimating equations for clustered and repeated-measures data (statsmodels' GEE with design matric |
| MIXEDMODELS | `MixedLM` | mixedmodels | regressor | yes | fit conf_int cov_params predict | Linear mixed model for grouped data: random intercepts and slopes per group (statsmodels' MixedLM with design  |
| MIXEDMODELS | `MixedGLM` | mixedmodels | regressor | yes | fit conf_int cov_params predict | Generalized linear mixed model for binary and count data, fitted by the Laplace approximation. |
| MIXEDMODELS | `Gaussian` | mixedmodels,mixedmodels.families | spec | no |  | The Gaussian family with the identity link (a specification: pass it as GEE's family). |
| MIXEDMODELS | `Binomial` | mixedmodels,mixedmodels.families | spec | no |  | The binomial family with the logit link (a specification). |
| MIXEDMODELS | `Poisson` | mixedmodels,mixedmodels.families | spec | no |  | The Poisson family with the log link (a specification). |
| MIXEDMODELS | `Independence` | mixedmodels,mixedmodels.cov_struct | spec | no |  | Independence working correlation: the observations of a group are treated as uncorrelated (a specification: pa |
| MIXEDMODELS | `Exchangeable` | mixedmodels,mixedmodels.cov_struct | spec | no |  | Exchangeable working correlation: every pair of observations in a group has the same correlation (a specificat |
| MIXEDMODELS | `Autoregressive` | mixedmodels,mixedmodels.cov_struct | spec | no |  | First-order autoregressive working correlation (a specification). |
| NEIGHBORS | `IVFPQIndex` | top level only | transformer | yes | fit search | Approximate nearest-neighbor index with inverted lists and product-quantized rows (IVF-PQ). |
| NEIGHBORS | `IVFSQIndex` | top level only | transformer | yes | fit search | Approximate nearest-neighbor index with inverted lists and scalar-quantized rows (IVF-SQ). |
| NEIGHBORS | `IVFRaBitQIndex` | top level only | transformer | yes | fit search | Approximate nearest-neighbor index with inverted lists and one-bit RaBitQ codes (IVF-RaBitQ). |
| NEIGHBORS | `CagraIndex` | top level only | transformer | yes | fit search | Approximate nearest-neighbor index over a k-nearest-neighbor graph (CAGRA). |
| NEIGHBORS | `RadiusNeighbors` | neighbors | transformer | yes | fit radius_neighbors | Find every fitted point within a radius of each query. |
| NEIGHBORS | `IVFIndex` | top level only | transformer | yes | fit search extend | Approximate nearest-neighbor index with inverted lists (IVF-Flat). |
| NLME | `NonlinearMixedEffects` | pharmacometrics | regressor | yes | fit predict simulate to_nmtran | Population nonlinear mixed-effects model fitted by maximum likelihood (NONMEM-style estimation). |
| NLME | `NonlinearMixedEffects.from_nmtran` | top level only | regressor | no |  | Build the estimator from a NONMEM control stream: the model, the estimation method and every initial estimate  |
| NN_BLOCK | `Mamba1Block` | mamba | spec | no | forward step backward state_dict parameters named_parameters load_state_dict | One Mamba-1 block: RMSNorm, selective-scan mixer and residual, on (B, L, d_model) float32 with an explicit sta |
| NN_BLOCK | `Mamba2Block` | mamba | spec | no | forward step backward state_dict parameters named_parameters load_state_dict | One Mamba-2 (SSD) block: RMSNorm, mixer and residual, on (B, L, d_model) float32 with an explicit state. |
| NN_BLOCK | `Mamba3Block` | mamba | spec | no | forward step backward state_dict parameters named_parameters load_state_dict | One Mamba-3 (SISO) block: RMSNorm, mixer and residual, on (B, L, d_model) float32 with an explicit state. |
| NN_BLOCK | `TransformerBlock` | transformer | spec | no | forward step backward state_dict parameters named_parameters load_state_dict | One Llama-shaped transformer decoder block, float32, with an explicit KV cache. |
| NN_BLOCK | `Mamba1DecodeSession` | mamba | spec | no | step decode sync_state load_state close | Token-by-token decoding on one Mamba1Block and one Mamba1State. |
| NN_BLOCK | `Mamba2DecodeSession` | mamba | spec | no | step decode sync_state load_state close | Token-by-token decoding on one Mamba2Block and one Mamba2State. |
| NN_BLOCK | `Mamba3DecodeSession` | mamba | spec | no | step decode sync_state load_state close | Token-by-token decoding on one Mamba3Block and one Mamba3State. |
| NN_BLOCK | `TransformerDecodeSession` | transformer | spec | no | step decode forward sync_state load_state close discard | Decode session on one TransformerBlock and one TransformerState. |
| NN_BLOCK | `Mamba1State` | mamba | spec | no |  | Recurrent state of a Mamba1Block (conv window and SSM state), owned by the caller. |
| NN_BLOCK | `Mamba2State` | mamba | spec | no |  | Recurrent state of a Mamba2Block, owned by the caller. |
| NN_BLOCK | `Mamba3State` | mamba | spec | no | set_input_states | Recurrent state of a Mamba3Block, owned by the caller. |
| NN_BLOCK | `TransformerState` | transformer | spec | no | keys values | KV cache of a TransformerBlock, owned by the caller. |
| NN_GENERATOR | `Generator` | training | spec | no | uniform normal kaiming_uniform xavier_uniform kaiming_normal xavier_normal dropout | Seeded random stream for neural-network initialization and dropout: every value is a function of (seed, stream |
| NN_LAYER | `Conv2d` | top level only | transformer | yes | forward backward transform fit set_weights state_dict parameters | 2-D convolution layer, as PyTorch's nn.Conv2d. |
| NN_LAYER | `Conv1d` | top level only | transformer | yes | forward backward transform fit set_weights state_dict parameters | 1-D convolution layer, as PyTorch's nn.Conv1d. |
| NN_LAYER | `MaxPool2d` | top level only | transformer | yes | forward backward forward_tensor backward_tensor transform fit set_indices | 2-D max pooling layer, as PyTorch's nn.MaxPool2d. |
| NN_LAYER | `AvgPool2d` | top level only | transformer | yes | forward backward forward_tensor backward_tensor transform fit | 2-D average pooling layer, as PyTorch's nn.AvgPool2d. |
| NN_LAYER | `MaxPool1d` | top level only | transformer | yes | forward backward forward_tensor backward_tensor transform fit set_indices | 1-D max pooling layer, as PyTorch's nn.MaxPool1d. |
| NN_LAYER | `AvgPool1d` | top level only | transformer | yes | forward backward forward_tensor backward_tensor transform fit | 1-D average pooling layer, as PyTorch's nn.AvgPool1d. |
| NN_LAYER | `BatchNorm2d` | top level only | transformer | no | train eval forward backward forward_tensor backward_tensor transform | Batch normalization layer, as PyTorch's nn.BatchNorm2d. |
| NN_LAYER | `BatchNorm1d` | top level only | transformer | no | train eval forward backward forward_tensor backward_tensor transform | Batch normalization layer, as PyTorch's nn.BatchNorm1d. |
| NN_LAYER | `Dropout2d` | top level only | transformer | no | train eval forward backward forward_tensor backward_tensor transform | Channel dropout layer, as PyTorch's nn.Dropout2d. |
| NN_LAYER | `AdaptiveAvgPool2d` | top level only | transformer | yes | forward backward forward_tensor backward_tensor transform fit | Adaptive average pooling layer, as PyTorch's nn.AdaptiveAvgPool2d. |
| NN_LAYER | `AdaptiveMaxPool2d` | top level only | transformer | yes | forward backward forward_tensor backward_tensor transform fit set_indices | Adaptive max pooling layer, as PyTorch's nn.AdaptiveMaxPool2d. |
| NN_LAYER | `BasicBlock` | top level only | transformer | no | train eval forward backward forward_tensor backward_tensor parameters | ResNet basic block, as torchvision's models.resnet.BasicBlock. |
| NN_LAYER | `GCNConv` | top level only | transformer | no | forward backward state_dict parameters named_parameters load_state_dict set_cached | Graph convolution layer, as PyTorch Geometric's GCNConv: out = D^-1/2 (A + I) D^-1/2 X W^T + b. |
| NN_LAYER | `SAGEConv` | top level only | transformer | no | forward backward state_dict parameters named_parameters load_state_dict set_cached | GraphSAGE layer, as PyTorch Geometric's SAGEConv: out = lin_l(aggr_j x_j) + lin_r(x_i). |
| NN_LAYER | `MoEBlock` | top level only | transformer | no | forward backward load_state_dict set_weights to_device forward_tensor backward_tensor | Sparse mixture-of-experts feed-forward block, as Mixtral's MixtralSparseMoeBlock. |
| NN_LAYER | `Embedding` | embedding | transformer | no | forward backward set_weights to_device | Embedding table with a reproducible gather and dense gradient, as torch.nn.Embedding. |
| NN_LAYER | `Embedding.from_pretrained` | top level only | transformer | no |  | Build an Embedding from an existing (V, d) table, as torch's Embedding.from_pretrained. |
| NN_LAYER | `Conv3d` | top level only | spec | no |  | A 3-D convolution layer for Sequential.add, as PyTorch's nn.Conv3d. |
| NN_LAYER | `ConvTranspose2d` | top level only | spec | no |  | A transposed 2-D convolution layer for Sequential.add, as PyTorch's nn.ConvTranspose2d. |
| NN_LAYER | `ConvTranspose3d` | top level only | spec | no |  | A transposed 3-D convolution layer for Sequential.add, as PyTorch's nn.ConvTranspose3d. |
| NN_LAYER | `Upsample` | top level only | spec | no |  | An upsampling layer for Sequential.add, as PyTorch's nn.Upsample. |
| NN_LAYER | `AFNO2D` | top level only | spec | no |  | FourCastNet's adaptive Fourier neural operator block for Sequential.add. |
| NN_LAYER | `LayerNorm` | top level only | transformer | no | forward call backward to_device forward_tensor backward_tensor | Layer normalization layer, as torch.nn.LayerNorm. |
| NN_OPTIM | `SGD` | training | spec | no | bind_params step step_accumulated zero_grad state_dict load_state_dict params_resident_available | Stochastic gradient descent, as torch.optim.SGD, over float32 arrays updated in place; momentum, dampening, Ne |
| NN_OPTIM | `Adam` | training | spec | no | bind_params step step_accumulated zero_grad state_dict load_state_dict params_resident_available | Adam, as torch.optim.Adam, over float32 arrays updated in place; coupled weight decay; bias corrections in flo |
| NN_OPTIM | `AdamW` | training | spec | no | bind_params step step_accumulated zero_grad state_dict load_state_dict params_resident_available | AdamW, as torch.optim.AdamW: Adam with decoupled weight decay (default 0.01, torch's). Computation is float32: |
| NN_OPTIM | `RMSprop` | top level only | spec | no | bind_params step state_dict load_state_dict set_lr set_lr_schedule set_t | RMSprop, as torch.optim.RMSprop, over float32 arrays updated in place. Computation is float32: the parameters  |
| NN_OPTIM | `Adagrad` | top level only | spec | no | bind_params step state_dict load_state_dict set_lr set_lr_schedule set_t | Adagrad, as torch.optim.Adagrad, over float32 arrays updated in place. Computation is float32: the parameters  |
| NN_OPTIM | `Lion` | top level only | spec | no | bind_params step state_dict load_state_dict set_lr set_lr_schedule set_t | Lion (Chen et al., 2023), the lion-pytorch update, over float32 arrays updated in place. Computation is float3 |
| NN_OPTIM | `Adafactor` | top level only | spec | no | bind_params step set_lr set_lr_schedule set_t set_state state_dict | Adafactor, as torch.optim.Adafactor: a relative step, a factored second moment for matrices, the update clippe |
| NN_OPTIM | `LAMB` | top level only | spec | no | bind_params step state_dict load_state_dict set_lr set_lr_schedule set_t | LAMB (You et al. 2019), as timm's Lamb, over float32 arrays updated in place. Computation is float32: the para |
| NN_OPTIM | `Adamax` | top level only | spec | no | bind_params step state_dict load_state_dict set_lr set_lr_schedule set_t | Adamax, as torch.optim.Adamax, over float32 arrays updated in place. Computation is float32: the parameters ar |
| NN_OPTIM | `NAdam` | top level only | spec | no | bind_params step state_dict load_state_dict set_lr set_lr_schedule set_t | NAdam, as torch.optim.NAdam, over float32 arrays updated in place. Computation is float32: the parameters are  |
| NN_OPTIM | `GradScaler` | nn | spec | no | scale unscale_ step update get_scale get_growth_factor get_backoff_factor | Loss scaling for mixed-precision training, as torch.amp.GradScaler: scale the loss before the backward, unscal |
| NN_OPTIM | `ParamGroup` | nn | spec | no |  | One parameter group's settings, as a torch.optim param_groups dict: which parameters ('params': arrays for an  |
| NN_SCHEDULE | `StepLR` | top level only | spec | no | lr_at lr_values bits_at lrs | The learning rate base_lr * gamma ** ((t - 1) // step_size) of one-based step t, as torch.optim.lr_scheduler.S |
| NN_SCHEDULE | `ExponentialLR` | top level only | spec | no | lr_at lr_values bits_at lrs | The learning rate base_lr * gamma ** (t - 1) of one-based step t, as torch.optim.lr_scheduler.ExponentialLR, a |
| NN_SCHEDULE | `OneCycleLR` | top level only | spec | no | lr_at lr_values bits_at lrs | The one-cycle learning rate of one-based step t, as torch.optim.lr_scheduler.OneCycleLR, as the float32 neares |
| NN_SCHEDULE | `ConstantLR` | training | spec | no | lr_at lr_values bits_at config | peak_lr after a linear warmup from 0 over warmup_steps one-based steps, as the float32 nearest the exact value |
| NN_SCHEDULE | `WarmupLinearLR` | training | spec | no | lr_at lr_values bits_at config | A linear warmup to peak_lr over warmup_steps, then a linear decay to min_lr at total_steps (None: no decay), a |
| NN_SCHEDULE | `WarmupCosineLR` | training | spec | no | lr_at lr_values bits_at config | A linear warmup to peak_lr over warmup_steps, then a cosine decay to min_lr at total_steps (None: no decay), a |
| NN_SCHEDULE | `ConstantLR.from_config` | top level only | spec | no |  | The schedule config() describes: the class its 'kind' names ('constant', 'linear' or 'cosine'), as Python's st |
| NN_SCHEDULE | `WarmupLinearLR.from_config` | top level only | spec | no |  | The schedule config() describes (the class its 'kind' names). |
| NN_SCHEDULE | `WarmupCosineLR.from_config` | top level only | spec | no |  | The schedule config() describes (the class its 'kind' names). |
| NN_SCVI | `SCVI` | top level only | transformer | yes | fit fit_transform get_latent_representation get_normalized_expression posterior_predictive_sample get_elbo get_reconstruction_error | scVI: a variational autoencoder for single-cell RNA counts, as scvi.model.SCVI. |
| NN_SCVI | `SCVI.load` | top level only | transformer | no |  | Load a model written by SCVI.save, as scvi-tools' SCVI.load. |
| NN_SEQUENTIAL | `Sequential` | top level only | regressor | no | linear relu sigmoid tanh softmax log_softmax layer_norm | A feed-forward model built layer by layer: add layers with the layer methods, choose the loss and optimizer wi |
| NN_SEQUENTIAL | `Sequential.from_checkpoint` | top level only | regressor | no |  | Load a model saved with save_checkpoint or export. |
| NN_SEQUENTIAL | `Sequential.load` | top level only | regressor | no |  | Load a model saved with export (or save_checkpoint); the same as from_checkpoint. |
| NN_SEQUENTIAL | `UNet` | top level only | regressor | no |  | Build a U-Net segmentation model (Ronneberger, Fischer and Brox, 2015) as a Sequential. |
| NN_SEQUENTIAL | `LanguageModel` | top level only | regressor | no |  | Build a decoder language model as a compiled Sequential. |
| NN_SESSION | `Session` | ops | spec | no | close reset free gradient_report execution_profile_begin execution_profile_end profile_reset | Device tensors and the native operations that combine them: every operation takes tensor ids and returns the i |
| NN_SESSION | `Program` | ops | spec | no | run inspect profile run_if run_dynamic vjp_if vjp_while | A captured graph of a Session's operations: run it on new inputs in one call with the same output bits as the  |
| NN_SESSION | `ImportedProgram` | top level only | spec | no | run run_torch save free io inspect profile | A Program read from another framework's model (mojolearn.import_model): run it on named or positional inputs. |
| NN_SESSION | `GraphIR` | top level only | spec | no | data_bytes | The graph of a model file read by mojolearn.importers.onnx.read: its opset, inputs, outputs, nodes and initial |
| NN_SESSION | `DistributedProgram` | top level only | spec | yes | fit run state join leave residency save | Train a captured graph with fixed logical microbatches: parameters are copied into independent native workers  |
| NN_SESSION | `PartitionedProgram` | top level only | spec | yes | fit run state residency save close profile | A captured graph partitioned across native workers by stages and tensor shards, trained with fixed microbatche |
| NN_SESSION | `BatchSource` | ops | spec | no | state_dict load_state_dict next_records | Batches streamed from a directory of batch shards, for Program.fit(source=): the batch size, order and padding |
| PARALLEL | `ParallelForestPredictor` | parallel_ensemble | spec | no | predict predict_proba | Predict with a fitted forest whose trees are held across several GPUs. The forest is copied when the predictor |
| PARALLEL | `ParallelQueries` | parallel_neighbors | spec | no | query | Answer neighbor and density queries of one fitted neighbors or KernelDensity estimator with the query rows spr |
| PARALLEL | `ReferenceShardedNeighbors` | parallel_neighbors_reference | spec | no | kneighbors predict predict_proba | Exact k-nearest-neighbor search, predictions and probabilities of a fitted brute-force k-NN estimator whose fi |
| PARALLEL | `DistributedIVFIndex` | parallel_ivf | spec | no | search | Search a fitted IVF index split over the GPUs: DistributedIVFIndex.from_index(index, devices=(0, 1)) gives eve |
| PARALLEL | `DistributedIVFIndex.from_index` | top level only | spec | no |  | Make a DistributedIVFIndex from a fitted IVFIndex: its coarse quantizer and probes are kept, so the answers ar |
| PREP | `Log1pTransformer` | top level only | transformer | yes | fit transform fit_transform get_feature_names_out | Apply ``log(1 + x)`` to every value. |
| PREP | `ArcsinhTransformer` | top level only | transformer | yes | fit transform fit_transform inverse_transform get_feature_names_out | Apply ``asinh(x / cofactor)`` to every value, the standard cytometry transform. |
| PREP | `TotalCountNormalizer` | top level only | transformer | yes | fit transform fit_transform get_feature_names_out | Scale each row so that its total equals ``target_sum``. |
| PREP | `ClippedStandardScaler` | top level only | transformer | yes | fit transform fit_transform get_feature_names_out | Standardize each column with its sample standard deviation and clip large values. |
| PREP | `RegressOut` | top level only | transformer | yes | fit transform fit_transform get_feature_names_out | Remove the part of every column explained by covariates. |
| PREP | `HighlyVariableGenes` | top level only | transformer | yes | fit transform fit_transform get_feature_names_out | Keep the most variable genes of a single-cell count matrix. |
| PREP | `Scrublet` | top level only | transformer | yes | fit fit_predict | Detect doublets (two cells captured as one) in a single-cell count matrix. |
| RANDSTREAM | `RandomStream` | randstreams | spec | no | random uniform normal standard_normal exponential standard_exponential gamma | A seeded counter-based random stream with NumPy Generator methods. |
| RANDSTREAM | `Sobol` | randstreams | spec | no | random random_base2 reset fast_forward | Sobol' low-discrepancy points in [0, 1)^d, as scipy.stats.qmc.Sobol. |
| RANDSTREAM | `Halton` | randstreams | spec | no | random reset fast_forward | Halton low-discrepancy points in [0, 1)^d, as scipy.stats.qmc.Halton. |
| SEQMC | `CategoricalHMM` | seqmc | transformer | yes | fit score score_samples predict_proba predict decode | Hidden Markov model with categorical (discrete) emissions. |
| SEQMC | `GaussianHMM` | seqmc | transformer | yes | fit score score_samples predict_proba predict decode | Hidden Markov model with Gaussian emissions (diagonal or spherical covariances). |
| SEQMC | `ParticleFilter` | seqmc | spec | no | filter | Bootstrap or auxiliary particle filter on a built-in state-space model. |
| SEQMC | `LinearGauss` | seqmc | spec | no |  | The univariate linear Gaussian state-space model, as particles.state_space_models.LinearGauss. |
| SEQMC | `MVLinearGauss` | seqmc | spec | no |  | The multivariate linear Gaussian state-space model, as particles.state_space_models.MVLinearGauss. |
| SEQMC | `StochVol` | seqmc | spec | no |  | The stochastic volatility model, as particles.state_space_models.StochVol. |
| SEQMC | `BearingsOnly` | seqmc | spec | no |  | Bearings-only tracking of a target moving at nearly constant velocity in the plane. |
| SEQMC | `UserStateSpace` | seqmc | spec | no |  | A state-space model whose transition and observation are your own captured programs. |
| SEQUENCE | `LSTMRegressor` | top level only | regressor | yes | fit partial_fit predict score hidden_sequence step state_dict | LSTM sequence regressor: recurrent layers under a linear head. |
| SEQUENCE | `LSTMClassifier` | top level only | classifier | yes | fit partial_fit predict predict_proba score hidden_sequence step | LSTM sequence classifier: recurrent layers under a linear head. |
| SEQUENCE | `GRURegressor` | top level only | regressor | yes | fit partial_fit predict score hidden_sequence step state_dict | GRU sequence regressor: recurrent layers under a linear head. |
| SEQUENCE | `GRUClassifier` | top level only | classifier | yes | fit partial_fit predict predict_proba score hidden_sequence step | GRU sequence classifier: recurrent layers under a linear head. |
| SEQUENCE | `RNNRegressor` | top level only | regressor | yes | fit partial_fit predict score hidden_sequence step state_dict | Elman RNN sequence regressor: recurrent layers under a linear head. |
| SEQUENCE | `RNNClassifier` | top level only | classifier | yes | fit partial_fit predict predict_proba score hidden_sequence step | Elman RNN sequence classifier: recurrent layers under a linear head. |
| SIGNAL | `Pelt` | signal | transformer | yes | fit predict fit_predict | Change-point detection by PELT (Killick et al. 2012), as ruptures.Pelt. |
| SIGNAL | `WaveletPacket` | signal | transformer | yes | fit get_level __getitem__ reconstruct __setitem__ | Wavelet packet decomposition tree, as pywt.WaveletPacket. |
| SIGNAL_SPATIAL | `CSP` | top level only | transformer | yes | fit transform fit_transform inverse_transform | Common spatial patterns: spatial filters (combinations of EEG / MEG channels) whose signals' power best separa |
| SIGNAL_SPATIAL | `SPoC` | top level only | transformer | yes | fit transform fit_transform inverse_transform | Source power comodulation: spatial filters whose signals' power co-varies most with a continuous target. |
| SIGNAL_SPATIAL | `Xdawn` | top level only | transformer | yes | fit transform fit_transform | xDAWN spatial filters (Rivet et al. 2009), as pyriemann.spatialfilters.Xdawn: for each class, the filters that |
| SPECTRAL | `DiffusionMap` | manifold | transformer | yes | fit fit_transform pseudotime | Diffusion map embedding of a weighted neighbor graph. |
| SPLIT | `_IterableCV` | top level only | splitter | no | split get_n_splits | Cross-validator over precomputed (train, test) index pairs, as check_cv wraps a list or tuple of pairs. |
| SPLIT | `PermutationMethod` | top level only | spec | no |  | Configuration of a permutation version of a hypothesis test. |
| SPLIT | `MonteCarloMethod` | top level only | spec | no |  | Configuration of a Monte Carlo version of a hypothesis test. |
| STATESPACE | `KalmanFilter` | statespace | spec | no | filter smooth loglikelihood filter_information | Kalman filter and Rauch-Tung-Striebel smoother for a linear-Gaussian state-space model. |
| STATESPACE | `ExtendedKalmanFilter` | statespace | spec | no | filter loglikelihood | Extended Kalman filter for the built-in tracking models. |
| STATESPACE | `UnscentedKalmanFilter` | statespace | spec | no | filter loglikelihood | Unscented Kalman filter for the built-in tracking models. |
| STATESPACE | `UnobservedComponents` | statespace | forecaster | yes | fit predict forecast | Structural time-series model: level, trend and seasonal components, fitted by maximum likelihood. |
| SURVIVAL | `KaplanMeierFitter` | top level only | transformer | yes | fit fit_right_censoring predict survival_function_at_times cumulative_density_at_times percentile at_risk_counts | Kaplan-Meier estimate of a survival function, with Greenwood's variance and a pointwise band (lifelines' Kapla |
| SURVIVAL | `CoxPHFitter` | top level only | regressor | yes | fit predict_partial_hazard predict_log_partial_hazard predict_cumulative_hazard predict_survival_function predict_median predict_percentile | Cox proportional hazards regression (lifelines' CoxPHFitter): Newton-Raphson on the standardized covariates, B |
| SURVX | `AalenJohansenFitter` | survx | transformer | yes | fit cumulative_density_at_times | Aalen-Johansen estimate of the cumulative incidence of one cause among competing risks (lifelines' AalenJohans |
| SURVX | `FineGrayFitter` | survx | regressor | yes | fit predict_cumulative_incidence | Fine-Gray proportional subdistribution hazards regression for one cause among competing risks. |
| SURVX | `CauseSpecificCoxFitter` | survx | regressor | yes | fit predict_cumulative_incidence | Cause-specific Cox proportional hazards models for competing risks: one Cox model per cause. |
| SURVX | `WeibullAFTFitter` | survx | regressor | yes | fit predict_survival_function predict_cumulative_hazard predict_percentile predict_median predict_expectation | Weibull accelerated failure time regression. |
| SURVX | `ExponentialAFTFitter` | survx | regressor | yes | fit predict_survival_function predict_cumulative_hazard predict_percentile predict_median predict_expectation | Exponential accelerated failure time regression (the Weibull model with its shape fixed at 1). |
| SURVX | `LogNormalAFTFitter` | survx | regressor | yes | fit predict_survival_function predict_cumulative_hazard predict_percentile predict_median predict_expectation | Log-normal accelerated failure time regression. |
| SURVX | `LogLogisticAFTFitter` | survx | regressor | yes | fit predict_survival_function predict_cumulative_hazard predict_percentile predict_median predict_expectation | Log-logistic accelerated failure time regression. |
| SURVX | `RandomSurvivalForest` | survx | regressor | yes | fit predict predict_cumulative_hazard_function predict_survival_function | A random survival forest: survival trees grown with the log-rank splitting rule (scikit-survival's RandomSurvi |
| XCLUSTER | `Harmony` | top level only | transformer | yes | fit fit_transform | Harmony batch integration of a cell embedding. |
| XCLUSTER | `SelfOrganizingMap` | top level only | clusterer | yes | fit fit_predict predict | Self-organizing map (Kohonen map) as trained by FlowSOM. |
| XCLUSTER | `FlowSOM` | top level only | clusterer | yes | fit fit_predict predict | FlowSOM clustering of cytometry data: a self-organizing map, then consensus metaclustering. |
| XDECOMP | `AlternatingLeastSquares` | top level only | transformer | yes | fit recommend similar_items | Implicit-feedback matrix factorization by alternating least squares. |
| XNEIGHBORS | `SVGP` | top level only | regressor | yes | fit predict predict_f predict_y score | Sparse variational Gaussian process regression with inducing points. |

### C.4 Our functions with no scikit-learn function of that name, by module

464 function entries. A function in `<top level>` is `mojolearn.<name>`.

| module | count | names |
|---|---|---|
| `<top level>` | 116 | `refine` `knn_graph` `neighbors_graph` `compute_propensity_score` `trim_propensity` `overlap_diagnostics` `uplift_curve` `qini_curve` `perfect_uplift_curve` `perfect_qini_curve` `uplift_auc_score` `qini_auc_score` `check` `recipe` `verify_check_model` `lu_factor` `lu_solve` `solve` `lstsq` `vario_estimate` `standard_bins` `connected_components` `shared_neighbors_graph` `tanimoto_similarity` `minmax_similarity` `fingerprint_distances` `fingerprint_kneighbors` `fingerprint_radius_neighbors_graph` `spatial_neighbors` `spatial_autocorr` `ripley` `nhood_enrichment` `co_occurrence` `matmul` `parameter_registry` `parameter_registry` `verify_model` `import_model` `clip_grad_norm_` `cross_entropy` `layer_norm_forward` `layer_norm_backward` `rankdata` `rank_genes_groups` `verify_recipe` `numeric_mode` `vendor` `gpu_arch` `gpu_arch_how` `runtime_report` `numeric_profile` `set_numeric_profile` `numeric_profiles` `numeric_profile_measured` `digest` `set_numeric_mode` `activity_begin` `activity_end` `check_verdict` `mode_policy_mask` `cite` `resident_open` `resident_close` `resident_stats` `array_reduce` `array_astype` `woe_binning` `woe_transform` `select_features_by_iv` `scorecard_points` `scorecard_score` `population_stability_index` `characteristic_stability_index` `ks_2samp` `scorecard_ks` `logistic_inference` `logistic_conf_int` `mannwhitneyu` `ranksums` `wilcoxon` `ttest_ind` `ttest_rel` `ttest_1samp` `false_discovery_control` `multipletests` `ttest_confidence_interval` `logrank_test` `multivariate_logrank_test` `concordance_index` `concordance_index_censored` `concordance_index_ipcw` `cumulative_dynamic_auc` `brier_score` `integrated_brier_score` `kpss_test` `select_d` `verify_lanes` `verify_tamper_test` `verify_cross_check` `verify_compare` `verify_commitment` `verify_challenge` `verify_report` `verify_env` `verify_check_fixture` `verify_install_reference` `verify_identity` `verify_generation` `verify_causal_lm` `verify_graph` `verify_distributed_program` `verify_partitioned_program` `conformance_export` `conformance_validate` `conformance_diff` `verify_show_paths` |
| `adapters.h5ad` | 1 | `read_h5ad` |
| `adapters.medimage` | 7 | `read_image` `read_mask` `one_hot` `read_pairs` `write_nifti` `write_dicom` `write_mask` |
| `adapters.single_cell` | 5 | `single_cell_plan` `name_positions` `category_codes` `intersect_names` `long_frame` |
| `astro` | 28 | `quaternion_multiply` `quaternion_rotate` `quaternion_slerp` `quaternion_to_matrix` `matrix_to_quaternion` `quaternion_to_euler` `euler_to_quaternion` `geodetic2ecef` `ecef2geodetic` `ecef2enu` `ecef2ned` `geodetic2enu` `geodetic2ned` `enu2ecef` `ned2ecef` `enu2geodetic` `ned2geodetic` `eci_to_ecef` `ecef_to_eci` `earth_rotation_angle` `haversine_distance` `vincenty_inverse` `vincenty_direct` `kepler_to_state` `state_to_kepler` `kepler_propagate` `propagate_orbits` `ballistic_trajectory` |
| `bayes` | 4 | `rhat` `ess` `mcse` `summary` |
| `causal` | 9 | `compute_propensity_score` `trim_propensity` `overlap_diagnostics` `uplift_curve` `qini_curve` `perfect_uplift_curve` `perfect_qini_curve` `uplift_auc_score` `qini_auc_score` |
| `chem` | 6 | `read_smiles` `morgan_fingerprint` `path_fingerprint` `molecular_descriptors` `butina_clustering` `maxmin_pick` |
| `conformal` | 10 | `split_conformal_interval` `split_conformal_set` `regression_coverage_score` `regression_mean_width_score` `classification_coverage_score` `classification_mean_width_score` `conformal_folds` `cross_conformal_interval` `conformalized_quantile_interval` `adaptive_conformal_interval` |
| `cross_vendor` | 4 | `ordered_fold` `fold_pair` `state_hash` `trainer_state_hash` |
| `ecg` | 6 | `pan_tompkins_detect` `correct_peaks` `compare_annotations` `calc_rr` `calc_mean_hr` `hrv_time_domain` |
| `ensemble` | 1 | `catboost_auto_learning_rate` |
| `exporters.onnx` | 1 | `write` |
| `fft` | 18 | `fft` `ifft` `rfft` `irfft` `hfft` `ihfft` `fftn` `ifftn` `rfftn` `irfftn` `fft2` `ifft2` `rfft2` `irfft2` `fftfreq` `rfftfreq` `fftshift` `ifftshift` |
| `image` | 7 | `resize` `rescale` `zoom` `map_coordinates` `spline_filter` `spline_filter1d` `resample_to_spacing` |
| `importers.onnx` | 1 | `read` |
| `importers` | 1 | `supported_ops` |
| `linalg_fast` | 4 | `has_bf16` `to_bf16` `from_bf16` `matmul_bf16` |
| `linalg` | 19 | `matmul` `numeric_mode` `profile` `require_identical` `to_bf16` `from_bf16` `quantize_int8` `dequantize_int8` `matmul_bf16` `matmul_int8` `quantize_int15` `dequantize_int15` `matmul_int15` `qr` `eigh` `svdvals` `svd` `expm` `expm_multiply` |
| `lm_corpus` | 3 | `prepare` `require_vocabulary` `tokenizer_for` |
| `lowbit` | 10 | `pack` `unpack` `materialize` `format_of` `is_packed` `pack_one` `materialize_one` `widen_bf16` `BF16Weight` `Int8Weight` |
| `manifold` | 1 | `diffusion_pseudotime` |
| `mcrisk` | 20 | `black_scholes` `black_scholes_merton` `delta` `gamma` `vega` `theta` `rho` `implied_volatility` `simulate_gbm` `simulate_ou` `simulate_heston` `mc_european` `mc_asian` `mc_barrier` `mc_american` `var_es` `value_at_risk` `expected_shortfall` `monte_carlo_var` `stress_test` |
| `medimg` | 21 | `compute_dice` `compute_iou` `get_confusion_matrix` `compute_confusion_matrix_metric` `compute_volume_similarity` `compute_hausdorff_distance` `compute_average_surface_distance` `label` `region_sizes` `get_largest_connected_component_mask` `binary_fill_holes` `binary_erosion` `binary_dilation` `binary_opening` `binary_closing` `register_rigid` `register_affine` `demons_registration` `affine_transform` `warp` `compose_displacement_fields` |
| `metrics` | 4 | `regression_report` `ranking_report` `entropy` `kl_divergence` |
| `model_selection` | 3 | `split_descriptor` `default_folds` `scorer_call` |
| `models.safetensors` | 1 | `widen_f16` |
| `models.tokenizer` | 2 | `pattern_name` `pretokenize` |
| `models` | 3 | `plan_for` `catalog` `verify_catalog_entry` |
| `neuralops` | 16 | `gcn_conv` `gcn_conv_backward` `sage_conv` `sage_conv_backward` `gat_conv` `gat_conv_backward` `gin_conv` `gin_conv_backward` `mpnn` `mpnn_backward` `spectral_conv1d` `spectral_conv1d_backward` `spectral_conv2d` `spectral_conv2d_backward` `deeponet` `deeponet_backward` |
| `ops` | 2 | `gradcheck` `seal` |
| `optimize` | 3 | `solve_qp` `linprog` `minimize` |
| `parallel_classical` | 23 | `fit_logistic` `fit_exponential_smoothing` `fit_gram_estimator` `fit_arima` `fit_kmeans` `fit_coordinate_descent` `fit_svm` `predict_svm` `fit_gaussian_process` `predict_gaussian_process` `fit_dbscan` `fit_gaussian_mixture` `predict_gaussian_mixture` `bootstrap` `permutation_test` `monte_carlo_integrate` `fit_hdbscan` `fit_cholesky` `solve_cholesky` `fit_kernel_method` `apply_kernel_method` `transform_rbf_sampler` `device_plan_log` |
| `parallel_ensemble` | 6 | `fit_boosting` `fit_forest` `fit_isolation_forest` `score_isolation_forest` `fit_ordered_rmse` `fit_feature_freq` |
| `parallel_forecasting` | 4 | `predict_arima` `forecast_arima` `predict_exponential_smoothing` `forecast_exponential_smoothing` |
| `parallel_gaussian_process` | 2 | `fit_gaussian_process_classifier` `predict_gaussian_process_classifier` |
| `parallel_graph` | 2 | `fit_graph` `transform_umap` |
| `parallel_preprocessing` | 2 | `fit_scaler` `transform_scaler` |
| `parallel_training` | 1 | `ordered_sum_gradients` |
| `pde` | 7 | `heat` `advection` `wave` `shallow_water` `spectral_poisson` `spectral_heat` `spectral_burgers` |
| `pharmacometrics` | 6 | `simulate` `vpc` `npde` `expm` `expm_multiply` `read_nmtran` |
| `pharmadev` | 4 | `nca` `bioequivalence` `drm` `pbpk_simulate` |
| `portfolio` | 8 | `min_variance` `mean_variance` `max_sharpe` `risk_parity` `min_cvar` `cvar_efficient_return` `cvar_efficient_risk` `cvar_efficient_frontier` |
| `resample` | 4 | `bootstrap` `permutation_test` `monte_carlo_integrate` `resample_indices` |
| `signal` | 37 | `lfilter` `sosfilt` `filtfilt` `sosfiltfilt` `upfirdn` `resample_poly` `get_window` `firwin` `butter` `cheby1` `cheby2` `lfilter_zi` `sosfilt_zi` `welch` `periodogram` `stft` `istft` `spectrogram` `csd` `dwt` `idwt` `wavedec` `waverec` `cwt` `cusum` `online_changepoint_detection` `csd_array_multitaper` `coherence_multitaper` `tfr_array_multitaper` `multitaper_jackknife` `covariances` `dpss` `lombscargle` `lombscargle_model` `lombscargle_false_alarm_probability` `psd_array_multitaper` `multitaper_ftest` |
| `survival` | 7 | `to_long_format` `add_covariate_to_timeline` `schoenfeld_residuals` `proportional_hazard_test` `survival_along_path` `concordance_index_time_varying` `cox_elastic_net_path` |
| `training` | 14 | `linear_forward` `linear_backward` `rms_norm_forward` `rms_norm_backward` `embedding_forward` `embedding_backward` `accumulation_is_aligned` `accumulate_grads` `chunked_lm_head_loss` `mlp_inference_sessions` `residual_dropout` `residual_dropout_backward` `numeric_mode_used` `vendor_used` |

## Coverage

Every module the brief lists was compared (the 34 modules, `calibration`, `frozen`, the top level of `sklearn` and the `utils` helpers); every one of the 443 estimator and 559 function entries of `src/capi/mojolearn_api.json` was classified into A (have), B (scikit-learn name, compared) or C (no counterpart). Nothing was run: the comparison was read with grep, awk, sed and jq. Known limits of the reading: scikit-learn methods are taken from the class and its scikit-learn ancestors by name (a method behind `available_if` counts as present); attributes are taken from the class docstring's Attributes section.
