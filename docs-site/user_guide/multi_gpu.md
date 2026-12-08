# Multiple GPUs

A machine with several GPUs can share one fit or one batch of predictions across them. You name the GPUs with
`devices=`, a list of GPU indices; the estimator, its parameters and its results are the ones you would get on
one GPU.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. The multi-GPU fits divide
the work but keep a fixed order for every sum that decides a result: `fit_kmeans`, `fit_logistic` and
`fit_boosting`, for example, return the model a one-GPU fit returns, and the parallel `cross_val_score` the
scores of `cross_val_score` on one GPU.

## Fit across GPUs

The `parallel_*` modules take an estimator you have constructed, fit it in place across the GPUs you name, and
return it:

```python
import numpy as np
import mojolearn
from mojolearn import parallel_classical, parallel_ensemble

rng = np.random.default_rng(0)
X = rng.random((1_000_000, 32), dtype=np.float32)
y = (X[:, 0] + X[:, 1] > 1.0).astype(np.float32)

km = parallel_classical.fit_kmeans(mojolearn.KMeans(n_clusters=8, random_state=0), X, devices=[0, 1])
gbm = parallel_ensemble.fit_boosting(mojolearn.GradientBoostingClassifier(n_estimators=200), X, y,
                                     devices=[0, 1, 2, 3])
```

| Module | What it spreads across GPUs |
|---|---|
| `parallel_classical` | logistic regression, Gram-matrix estimators, k-means, coordinate descent, SVMs, Gaussian processes, DBSCAN, Gaussian mixtures, ARIMA and exponential smoothing, random Fourier features, and bootstrap, permutation and Monte Carlo resampling |
| `parallel_ensemble` | gradient boosting (including ordered boosting and feature-frequency fits), random forests, isolation forests (fit and score) |
| `parallel_forecasting` | ARIMA and exponential-smoothing prediction and forecasts over many series |
| `parallel_gaussian_process` | Gaussian process classification, fit and predict |
| `parallel_graph` | graph fits and UMAP transforms |
| `parallel_model_selection` | `cross_val_score`, the folds' fits spread across GPUs |
| `parallel_preprocessing` | scaler fit and transform |

## Predict and search across GPUs

Four holders keep a fitted model on several GPUs and answer queries with the rows spread across them:

| Holder | What it serves |
|---|---|
| `ParallelForestPredictor` | predictions of a fitted random forest or extra-trees model, its trees held across GPUs |
| `ParallelQueries` | neighbor and density queries of a fitted neighbors or `KernelDensity` estimator |
| `ReferenceShardedNeighbors` | nearest-neighbor search with the reference rows split across GPUs |
| `DistributedIVFIndex` | IVF search with the index split across GPUs |

```python
forest = mojolearn.RandomForestClassifier(n_estimators=500, inference_engine="parallel_groves",
                                          random_state=0).fit(X, y)
predictor = parallel_ensemble.ParallelForestPredictor(forest, devices=[0, 1])
labels = predictor.predict(X)
```

## Rules

- `devices` lists distinct GPU indices. A request for several GPUs runs on those GPUs or raises an error; it
  never runs on one GPU instead.
- The multi-GPU drivers need a GPU installation and raise an error that says so on a CPU-only one; ARIMA,
  exponential smoothing and random Fourier features also run on the CPU.
- In `fast` mode, the same calls accept the options that only `identical` refuses, and the result may differ
  from a one-GPU fit. A few multi-GPU paths have no `fast` kernel and say so (see
  [Numeric modes](numeric_modes.md#refusals)).
- Captured programs split across devices with `Session.distribute` and `Session.partition`; see
  [Compose your own models](custom_models.md).

## From other languages

Every language package has the same modules as functions with the same names (`fit_kmeans`, `fit_boosting`, ...)
and the same holders as classes. A package loads the library of one GPU column (see
[Language packages](language_packages.md)), and `devices` names GPUs of that column.
