# Mojolearn against scikit-learn 1.9.1: the state on 2026-12-29

Current text only. The first inventory (lane w511, 2026-12-20: every module's names in part A, every estimator's
differences in part B) and its later marks are in git, `git show 37878d8620:docs/plans/SKLEARN_ALIGNMENT_2026-12-20.md`.
Notes in the code that cite "item n", "A.2" or "B <class>" cite that text; the items keep their numbers below.

What this state rests on: the signatures, methods, attributes and defaults of every class and function that has
scikit-learn's name were compared by a program with the installed scikit-learn (lane w1104, probe Q1), and every
difference was judged by reading: `PROBED_ALIGNMENT_2026-12-29.tsv`, the rows whose family begins with `sklearn` or is
`all`. The fixes written after the probe have not been compiled or run, and the probe has not been run again on them.

## Final counts

Differences the program counted, scikit-learn's own rows (a difference of one parameter of one class is one):

| verdict | count | what |
|---|---|---|
| FIXED | 140 | names, orders, defaults, methods and attributes brought to scikit-learn's |
| REFUSED in words | 2 | `fit(monitor=)` of the two GradientBoosting classes: a Python function |
| OPEN | 0 | |
| BY DESIGN | 173 | the reasons below |
| ARTEFACT | 5 | the program's reading, no difference in Python |

The rows of family `all` (extra keywords such as `device` and `numeric_mode`, extra methods and attributes, fixed seeds,
`feature_names_in_`) and the two rows shared with other libraries (55 settings of our solvers, 190 parameters accepted
and changing no answer) are counted over every reference together and are not divided here.

### Served with a condition, stated in each docstring

- `LinearRegression.rank_`, `singular_`: after every fit, made at the first read from the R of the fit's TSQR, or from the
  Gram matrix of a fit with at most as many rows as features or more than 511 features. `rank_` counts the values above
  `tol` (scikit-learn's `cond=tol`) or float32's rounding, the larger. `coef_` is solved with a cut of its own.
- `HDBSCAN.dbscan_clustering`: of a clusterer fitted with `gen_min_span_tree=True`; clusters are numbered by first row.
  scikit-learn orders them by the row that its union-find leaves as each cluster's root, which follows from the order its
  Prim walk met rows at tied mutual reachability distances: a tree alone does not say it, and its documentation promises
  no order. The clusters are the same.
- `estimators_samples_`: refused in words for a forest whose bootstrap was drawn by weights, which the fit does not keep.
- `GaussianProcessClassifier.base_estimator_`: two classes; past two, the models are in `estimators_`.
- LDA's `random_state_`: a `RandomStream` of the fit's seed, not a NumPy generator.

### BY DESIGN, by reason

- **The same answer on every run**: `random_state=None` is a fixed seed; the splitters alone vary.
- **Exact or faster on every device**: the default `solver` of `GammaRegressor`, `PoissonRegressor`, `TweedieRegressor`,
  `QuantileRegressor`; `precompute`, `whiten_solver`, `svd_method`, `algorithm` of `TruncatedSVD` (timings owed:
  `OPEN_WORK_0.9.2.md`).
- **float32**: `GaussianProcessRegressor(alpha=2**-20)`: 1e-10 is lost on a float32 diagonal.
- **A deprecation sentinel in scikit-learn**: the default here is the value it stands for.
- **A method word runs the algorithm it names or is refused in words** (`sag` and others; `newton-cg` and `newton-cholesky`
  run Newton's method in LogisticRegression and LogisticRegressionCV since lane w1289).
- **Python objects of scikit-learn's own**: `build_analyzer`, the kernels' `hyperparameter_*`, `Birch.root_`.
- **Memory only**: `cache_size` of the kernel SVMs. **One type**: `dtype=None` of the two encoders.
- **Accepted and changing no answer**: `verbose`, `n_jobs`, `copy`, `cache_size`, each documented so.

## A. Names

Every name of a computation in scikit-learn 1.9.1's public modules that the first inventory marked missing has a schema
entry now, read against the inventory's list name by name: the function forms of the estimators, the preprocessing
functions, `HistGradientBoosting*`, the text and image extraction, the multi-class and multi-output wrappers, the threshold
classifiers, the pairwise distances, the inspection functions, `sklearn.utils`' numerical functions (lane w818), the
svmlight files, `clone`, `get_config`, `set_config`. Written; what has run is in `OPEN_WORK_0.9.2.md`.

Not served, by design (each with its reason in `~/mojolearn-evidence/w818/names.tsv`): the drawing objects (`*Display`,
`plot_tree`; the functions that compute their numbers are served), Python base classes, tags and callbacks, input checks
for writing Python estimators, and scikit-learn's bundled and downloaded data.

## B. The ten differences of the first inventory

1. GradientBoosting's parameters: scikit-learn's names, order and defaults come first; CatBoost's, XGBoost's and LightGBM's
   follow as keywords. `fit(X, y, sample_weight, monitor)` has scikit-learn's order; `monitor` is refused in words.
2. Names live where scikit-learn has them (`covariance`, `gaussian_process.kernels`, `model_selection`, `feature_selection`,
   `decomposition`, `random_projection`, `metrics`, `manifold`).
3. `LinearRegression` and `Ridge` take scikit-learn's parameters; `rank_` and `singular_` are served.
4. `LogisticRegression` and its CV class: no difference left.
5. Neighbours: scikit-learn's defaults, the graph methods and functions, `KDTree`, `BallTree`.
6. SVMs: `gamma='scale'`; `NuSVC`, `NuSVR`, `l1_min_c` served. By design: `cache_size`.
7. Seeds: fixed when absent, stated in each docstring.
8. `partial_fit` where scikit-learn has it.
9. Methods across families: `predict_log_proba`, `decision_path`, `staged_*`, `inverse_transform`, `score_samples`,
   `error_norm` with scikit-learn's argument names.
10. Whole areas: served (part A). `OneHotEncoder` and `RandomTreesEmbedding` answer CSR by default (`sparse_output=True`)
    and `ElasticNet.path`, `Lasso.path` and their CV classes' are `enet_path` and `lasso_path`.
